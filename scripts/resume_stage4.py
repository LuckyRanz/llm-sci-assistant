"""Resume the migrated experiment with a memory-bounded sigmoid DPO on one GPU."""
import hashlib
import inspect
import json
from importlib import metadata
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, mkdtemp
from textwrap import dedent


UPSTREAM_TRAINER = "f0a103ea8358a6de61a95b7e7e17ececb3dc610dd2cc0b586495463d45aac2cc"
ROWS_PER_TILE = 32
PROJECT = Path(__file__).resolve().parents[1]


def supervised_logps(logits, labels, label_pad_token_id=-100, ld_alpha=None):
    """Sum the full-vocabulary log probabilities of the supervised next tokens."""
    import torch
    from torch.utils.checkpoint import checkpoint

    if ld_alpha is not None or logits.shape[:-1] != labels.shape:
        raise ValueError("Expected ordinary DPO with matching labels and logits.")
    targets = labels[:, 1:]
    mask = targets != label_pad_token_id
    batch, position = mask.nonzero(as_tuple=True)
    counts = mask.sum(-1)
    if not position.numel():
        return logits[:, :0, 0].sum(-1), counts

    # Gather once so backward scatters to the parent logits only once.
    rows = logits[batch, position]
    tokens = targets[batch, position]

    def gather_logps(scores, ids):
        return scores.log_softmax(-1).gather(-1, ids[:, None]).squeeze(-1)

    pieces = []
    for start in range(0, tokens.numel(), ROWS_PER_TILE):
        section = slice(start, start + ROWS_PER_TILE)
        if torch.is_grad_enabled() and rows.requires_grad:
            part = checkpoint(gather_logps, rows[section], tokens[section],
                              use_reentrant=False, preserve_rng_state=False)
        else:
            part = gather_logps(rows[section], tokens[section])
        pieces.append(part)
    scores = logits.new_zeros(targets.shape).masked_scatter(mask, torch.cat(pieces))
    return scores.sum(-1), counts


def reference_first(method_source):
    """Move just the reference call in the pinned upstream metrics method."""
    policy = "    model_output = self.concatenated_forward(model, batch)\n"
    reference = "    reference_chosen_logps, reference_rejected_logps = self.compute_reference_log_probs(model, batch)\n"
    source = dedent(method_source)
    if source.count(policy) != 1 or source.count(reference) != 1:
        raise ValueError("Unrecognized LLaMA-Factory DPO implementation.")
    return source.replace(reference, "").replace(policy, reference + policy)


def enable_dpo():
    from llamafactory.train.dpo import trainer

    path = Path(trainer.__file__)
    if metadata.version("llamafactory") != "0.9.4" or hashlib.sha256(path.read_bytes()).hexdigest() != UPSTREAM_TRAINER:
        raise ValueError("Expected the unmodified LLaMA-Factory 0.9.4 training module.")
    cls = trainer.CustomDPOTrainer
    local = {}
    updated = reference_first(inspect.getsource(cls.get_batch_loss_metrics))
    exec(compile(updated, str(path) + " [SciGraph DPO]", "exec"), vars(trainer), local)
    cls.get_batch_loss_metrics = local["get_batch_loss_metrics"]
    # These assignments live only in this DPO child process.
    trainer.get_batch_logps = supervised_logps


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
    Path(f.name).replace(path)


def run_dpo(config_path):
    import torch
    import yaml
    from transformers import TrainerCallback
    from llamafactory.train.tuner import run_exp

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if (cfg["stage"], cfg["pref_loss"], cfg["lora_dropout"], cfg.get("ld_alpha")) != ("dpo", "sigmoid", 0, None):
        raise ValueError("The memory-bounded path requires the frozen SciGraph sigmoid DPO configuration.")
    root = Path(cfg["output_dir"]).parent
    saved = read(root / "experiment.json")
    receipt = root / "dpo_execution.json"
    identity = {
        "algorithm": "reference_first_supervised_logps",
        "llamafactory": metadata.version("llamafactory"),
        "torch": metadata.version("torch"),
        "upstream_trainer_sha256": UPSTREAM_TRAINER,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tile_rows": ROWS_PER_TILE,
        "parent_weights": read(root / "merge.complete.json")["weights"],
        "pairs_sha256": saved["manifest"]["dpo_pairs_sha256"],
    }
    enable_dpo()
    record = read(receipt) if receipt.exists() else {"implementation": identity, "attempts": []}
    if record["implementation"] != identity:
        raise ValueError("The existing DPO execution record has a different implementation or data.")
    attempt = {"resume_from_checkpoint": cfg.get("resume_from_checkpoint"), "first_finished_step": None}
    record["attempts"].append(attempt)
    write(receipt, record)

    class Progress(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if attempt["first_finished_step"] is None:
                attempt["first_finished_step"] = state.global_step
                attempt["peak_allocated_bytes_at_first_step"] = torch.cuda.max_memory_allocated()
                write(receipt, record)
                print(f"DPO optimizer step {state.global_step}/{state.max_steps} completed", flush=True)

        def on_train_end(self, args, state, control, **kwargs):
            attempt["last_finished_step"] = state.global_step
            attempt["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            write(receipt, record)

    print("DPO: reference first, full-vocabulary answer scores, 32 supervised tokens per tile", flush=True)
    run_exp(cfg, callbacks=[Progress()])


def prepare(root):
    from filelock import FileLock
    from transformers.trainer_utils import get_last_checkpoint
    import torch

    with FileLock(str(root / "pipeline.lock"), timeout=0):
        saved = read(root / "experiment.json")
        pins = {**saved["versions"], "scikit-learn": "1.7.2"}
        for name, expected in pins.items():
            actual = metadata.version(name)
            if actual != expected:
                raise ValueError(f"{name}: migrated run needs {expected}, installed {actual}")
        print("CUDA:", torch.cuda.get_device_name(0), torch.ones(1, device="cuda").item(), flush=True)
        for phase in ("sft", "merge"):
            if read(root / f"{phase}.complete.json")["base"] != saved["base_sha256"]:
                raise ValueError(f"Unexpected {phase} checkpoint parent.")
        target = root / "dpo"
        if (root / "dpo.complete.json").exists() or not target.is_dir() or not any(target.iterdir()):
            return
        if get_last_checkpoint(str(target)):
            return
        backup = Path(mkdtemp(prefix="dpo-attempt-", dir=root)) / "dpo"
        target.rename(backup)
        print(f"Preserved the previous attempt without a checkpoint in {backup}", flush=True)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--dpo-train":
        run_dpo(Path(sys.argv[2]))
        return
    import argparse
    import run_stage4

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=PROJECT / "runs/stage4")
    parser.add_argument("--through", choices=run_stage4.PHASES, default="agentbench")
    args = parser.parse_args()
    prepare(args.run_dir.resolve())
    original = run_stage4.python

    def run(*command):
        if (len(command) == 4 and command[:3] == ("-c", "from llamafactory.cli import main; main()", "train")
                and Path(command[3]).name == "stage4_dpo.yaml"):
            return original(Path(__file__).resolve(), "--dpo-train", command[3])
        return original(*command)

    run_stage4.python = run
    run_stage4.main()


if __name__ == "__main__":
    main()
