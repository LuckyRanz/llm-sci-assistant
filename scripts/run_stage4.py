"""Run the SciGraph four-arm experiment from the project root on one CUDA GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from multitask_protocol import ROOT, load_json, save_json, signature, weight_digest

PHASES = ("sft","merge","dpo","grpo","evaluate","agentbench")


def python(*args):
    subprocess.run([sys.executable,*map(str,args)], cwd=ROOT,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path, help="Original local Qwen2.5-7B-Instruct HF checkpoint")
    parser.add_argument("--run-dir",type=Path,default=ROOT/"runs/stage4")
    parser.add_argument("--through",choices=PHASES,default="agentbench",help="Stop after this phase")
    parser.add_argument("--grpo-backend",choices=("unsloth","transformers"),default="unsloth")
    opts=parser.parse_args()
    from filelock import FileLock
    import torch
    import yaml
    if not torch.cuda.is_available():
        parser.error("CUDA is not available in this Python environment")
    base=opts.base.resolve()
    config=load_json(base/"config.json")
    if (config.get("model_type"),config.get("hidden_size"),config.get("num_hidden_layers")) != ("qwen2",3584,28):
        parser.error("--base must be the unmodified Qwen2.5-7B-Instruct HF checkpoint")
    root=opts.run_dir.resolve()
    root.mkdir(parents=True,exist_ok=True)
    # Each branch has an independent adapter and optimizer. The reference for both is merged SFT.
    dirs={k:root/k for k in ("sft","merged_sft","dpo","grpo")}
    configs=root/"configs"
    configs.mkdir(exist_ok=True)
    with FileLock(str(root/"pipeline.lock"), timeout=0):
        python(ROOT/"scripts/prepare_stage4.py")
        python(ROOT/"scripts/check_stage4_tokens.py","--tokenizer",base,"--output",root/"token_lengths.json")
        data=ROOT/"data/stage4"
        manifest=load_json(data/"manifest.json")
        cfg_names={k:"stage4_"+k+".yaml" for k in ("sft","merge","dpo")}
        source_names=("multitask_protocol.py","multitask_scoring.py","train_grpo_7b.py","prepare_stage4.py","run_stage4.py")
        import importlib.metadata as md
        versions={n:md.version(n) for n in ("torch","llamafactory","transformers","trl","peft","datasets","accelerate","bitsandbytes")}
        if opts.grpo_backend=="unsloth":
            versions.update({n:md.version(n) for n in ("unsloth","unsloth_zoo")})
        identity={"base_sha256":weight_digest(base),"manifest":manifest,
                  "training_views":{k:signature(load_json(data/f"sft_{k}.json")) for k in ("train","val")},
                  "factory_configs":{k:signature((ROOT/"configs"/v).read_text(encoding="utf-8")) for k,v in cfg_names.items()},
                  "training_code":signature([(ROOT/"scripts"/f).read_text(encoding="utf-8") for f in source_names]),
                  "grpo_backend":opts.grpo_backend,"versions":versions}
        record=root/"experiment.json"
        if record.exists() and load_json(record)!=identity:
            raise ValueError("Experiment inputs have changed. Choose a fresh run directory.")
        save_json(record,identity)
        for phase in PHASES[:PHASES.index(opts.through)+1]:
            if phase=="agentbench":
                live={}
                for arm in ("base","sft","dpo","grpo"):
                    directory=root/"eval"/arm
                    args=["--report",directory/"report.json","--model",base if arm=="base" else dirs["merged_sft"]]
                    if arm in ("dpo","grpo"):
                        args+=["--adapter",dirs[arm]]
                    python(ROOT/"scripts/serve_stage4_agentbench.py",*args)
                    result=load_json(directory/"agentbench.json")
                    if not result["summary"]["complete"] or result["summary"]["num_turns"] != 40:
                        raise ValueError("Incomplete AgentBench results for "+arm)
                    live[arm]=result["summary"]
                save_json(root/"eval/agentbench_comparison.json",live)
                continue
            if phase=="evaluate":
                for arm in ("base","sft","dpo","grpo"):
                    args=["run","--arm",arm,"--model",base if arm=="base" else dirs["merged_sft"],
                          "--tokenizer",base,"--device","cuda","--out",root/"eval"]
                    if arm in ("dpo","grpo"):
                        args+=["--adapter",dirs[arm]]
                    python(ROOT/"scripts/eval_multitask_7b.py",*args)
                python(ROOT/"scripts/eval_multitask_7b.py","compare","--out",root/"eval")
                continue
            target=dirs["merged_sft" if phase=="merge" else phase]
            stamp=root/(phase+".complete.json")
            if stamp.exists():
                recorded=load_json(stamp)
                if weight_digest(target, adapter=phase!="merge")!=recorded["weights"]:
                    raise ValueError("Saved weights differ for "+phase)
                print(f"{phase}: verified existing result",flush=True)
                continue
            target_exists=target.exists() and any(target.iterdir())
            if phase=="grpo":
                cmd=["--model",dirs["merged_sft"],"--tokenizer",base,"--output",target,"--backend",opts.grpo_backend]
                if target_exists:
                    cmd.append("--resume")
                python(ROOT/"scripts/train_grpo_7b.py",*cmd)
            else:
                cfg=yaml.safe_load((ROOT/"configs"/cfg_names[phase]).read_text(encoding="utf-8"))
                cfg["model_name_or_path"]=str(dirs["merged_sft"] if phase=="dpo" else base)
                if phase=="merge":
                    cfg.update(adapter_name_or_path=str(dirs["sft"]),export_dir=str(target))
                    if target_exists:
                        raise ValueError("Incomplete merge at "+str(target)+"; preserve or move it before retrying")
                else:
                    bf16=torch.cuda.is_bf16_supported()
                    cfg.update(dataset_dir=str(data),output_dir=str(target),bf16=bf16,fp16=not bf16)
                    if target_exists:
                        from transformers.trainer_utils import get_last_checkpoint
                        best=get_last_checkpoint(str(target))
                        if not best:
                            raise ValueError("Training directory has no resumable checkpoint: "+str(target))
                        cfg["resume_from_checkpoint"]=best
                path=configs/cfg_names[phase]
                path.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf-8")
                python("-c","from llamafactory.cli import main; main()","export" if phase=="merge" else "train",path)
            meta={"phase":phase,"weights":weight_digest(target,adapter=phase!="merge")}
            if phase in ("grpo","dpo"):
                meta["parent"]=load_json(root/"merge.complete.json")["weights"]
            else:
                meta["base"]=identity["base_sha256"]
            save_json(stamp,meta)
            print(f"{phase}: completed",flush=True)


if __name__=="__main__":
    main()
