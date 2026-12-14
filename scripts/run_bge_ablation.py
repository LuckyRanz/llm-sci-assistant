"""Fetch or evaluate the two pinned BAAI models with SciGraph's original 64-query benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def verify_files(folder, spec):
    for item in spec["files"]:
        path = folder / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Missing or incomplete model asset: {path}")
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"Model asset differs from the published revision: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "run"))
    parser.add_argument("--models", required=True, type=Path, help="Parent directory of bge-m3 and bge-reranker-v2-m3")
    parser.add_argument("--out", type=Path, default=ROOT / "results/rag_ablation_bge.json")
    args = parser.parse_args()
    specs = json.loads((ROOT / "configs/bge_checkpoints.json").read_text(encoding="utf-8"))
    folders = {}
    for role, spec in specs.items():
        folder = args.models.resolve() / spec["repo"].split("/")[-1]
        if args.action == "download":
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=spec["repo"], revision=spec["revision"], local_dir=folder,
                              allow_patterns=[f["path"] for f in spec["files"]])
        verify_files(folder, spec)
        folders[role] = folder
        print(f"Verified {spec['repo']} @ {spec['revision']}", flush=True)
    if args.action == "download":
        return

    # The loader sees exactly the checked files, even if a local cache contains alternate weights.
    output = args.out.resolve()
    baseline_path = ROOT / "results/rag_ablation_metrics.json"
    if output == baseline_path.resolve():
        parser.error("Choose a result file separate from the existing retrieval baseline")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.models, prefix=".scigraph-bge-") as model_view, \
         TemporaryDirectory(dir=output.parent, prefix=".scigraph-scores-") as results:
        for role, spec in specs.items():
            view = Path(model_view).resolve() / Path(spec["repo"]).name
            for item in spec["files"]:
                target = view / item["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                source = (folders[role] / item["path"]).resolve()
                try:
                    target.symlink_to(source)
                except OSError:
                    os.link(source, target)
            folders[role] = view
        env = dict(os.environ, SCI_EMBED_MODEL=str(folders["embedding"]), SCI_RERANK_MODEL=str(folders["reranker"]),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        scores = Path(results) / "scores.json"
        subprocess.run([sys.executable, str(ROOT / "scripts/eval_rag_ablation.py"), "--require-local-neural",
                        "--out_file", str(scores)], cwd=ROOT, env=env, check=True)
        report = json.loads(scores.read_text(encoding="utf-8"))
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        for key in ("query_sha256", "corpus_sha256", "scoring_version"):
            if report[key] != baseline[key]:
                raise ValueError(f"BGE run differs from the reference benchmark in {key}")
        modes = ["bm25", "dense", "hybrid_rrf", "hybrid_rerank"]
        if [row["mode"] for row in report["ablation"]] != modes:
            raise ValueError("Incomplete set of retrieval modes")
        expected = {q["id"] for q in json.loads((ROOT / "data/rag_eval_benchmark.json").read_text(encoding="utf-8"))}
        for row in report["ablation"]:
            rankings = row["rankings"]
            if len(rankings) != len(expected) or {r["query_id"] for r in rankings} != expected:
                raise ValueError(f"Incomplete rankings in {row['mode']}")
            for key, backend in row["backends"].items():
                for role, verified_folder in folders.items():
                    backend = backend.replace(str(verified_folder), specs[role]["repo"] + "@" + specs[role]["revision"])
                row["backends"][key] = backend
        import torch
        report["runtime"]["available_cuda_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        report["runtime"]["torch_cuda_build"] = torch.version.cuda
        report["runtime"]["verified_model_assets"] = specs
        scores.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        scores.replace(output)
    print(f"Verified retrieval report: {output}")


if __name__ == "__main__":
    main()
