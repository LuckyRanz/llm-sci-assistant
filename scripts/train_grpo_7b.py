"""Train a new LoRA policy from the same merged SFT checkpoint as the DPO branch."""
import argparse
import json
from pathlib import Path

from multitask_protocol import ROOT, load_json, render, save_json, signature, weight_digest
from multitask_scoring import fractional_reward


def verifiable_reward(completions, judgment, **kwargs):
    if len(completions) != len(judgment):
        raise ValueError("Completion and judgment batches differ in length")
    return [fractional_reward(text, json.loads(target)) for text, target in zip(completions, judgment)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path, help="Merged multi-task SFT checkpoint")
    p.add_argument("--tokenizer", required=True, type=Path, help="Original Qwen2.5-7B-Instruct tokenizer")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--output", type=Path, default=ROOT / "saves/stage4/grpo")
    p.add_argument("--backend", choices=["unsloth","transformers"], default="unsloth")
    p.add_argument("--max-prompt", type=int, default=2048)
    p.add_argument("--max-new", type=int, default=768)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--limit", type=int, help="Explicit subset for an integration smoke run")
    p.add_argument("--cpu-smoke", action="store_true", help="Tiny-checkpoint integration test, full-precision CPU")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.cpu_smoke and (args.backend != "transformers" or not args.limit or args.max_steps < 1):
        p.error("--cpu-smoke requires --backend transformers, --limit and positive --max-steps")
    if args.group_size < 2 or min(args.max_prompt, args.max_new) < 1:
        p.error("Invalid group size or token budget")
    if args.backend == "unsloth":
        from unsloth import FastLanguageModel
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from peft import LoraConfig, get_peft_model
    from trl import GRPOConfig, GRPOTrainer

    if not args.cpu_smoke and not torch.cuda.is_available():
        p.error("The full training run requires a CUDA device")
    args.model = args.model.resolve()
    args.output = args.output.resolve()
    if (args.model / "adapter_config.json").is_file():
        p.error("--model must be the merged SFT model")
    rows = [json.loads(line) for line in (args.data / "grpo_rlvr_prompts.jsonl").read_text(encoding="utf-8").splitlines()]
    manifest = load_json(args.data / "stage4/manifest.json")
    if signature(rows) != manifest["ordered_rl_data_sha256"]:
        raise ValueError("Prepared DPO data and GRPO source do not match")
    if args.limit:
        if not 1 <= args.limit <= len(rows):
            p.error("Invalid subset size")
        rows = rows[:args.limit]
    tok = AutoTokenizer.from_pretrained(args.tokenizer, padding_side="left", local_files_only=True)
    tok.model_input_names = ["input_ids", "attention_mask"]
    records = []
    for row in rows:
        schemas = json.loads(row["tools"]) if row["tools"] else []
        prompt = render(tok, row["prompt"], schemas)
        if len(tok.encode(prompt, add_special_tokens=False)) > args.max_prompt:
            raise ValueError("A GRPO prompt exceeds --max-prompt; increase the token budget")
        target = {k: v for k, v in row.items() if k not in ("prompt", "source_ids")}
        records.append({"prompt":prompt, "judgment":json.dumps(target, ensure_ascii=False)})
    set_seed(42)
    use_bf16 = not args.cpu_smoke and torch.cuda.is_bf16_supported()
    dtype = torch.float32 if args.cpu_smoke else torch.bfloat16 if use_bf16 else torch.float16
    target_modules = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
    spec = {"parent_sha256":weight_digest(args.model), "data_sha256":signature(records),
            "backend":args.backend, "group_size":args.group_size, "max_prompt":args.max_prompt,
            "max_new":args.max_new, "max_steps":args.max_steps, "cpu_smoke":args.cpu_smoke,
            "samples":len(records), "seed":42, "protocol":"next-native-call-or-exact-triple-set-v1"}
    checkpoint = None
    if args.resume:
        if load_json(args.output / "stage4_run.json") != spec:
            raise ValueError("Resume settings differ")
        checkpoint = get_last_checkpoint(str(args.output))
        if not checkpoint:
            raise ValueError("No resumable trainer checkpoint")
    elif args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Run directory exists. Use --resume or a new output: {args.output}")
    if args.backend == "unsloth":
        model, _ = FastLanguageModel.from_pretrained(model_name=str(args.model), max_seq_length=args.max_prompt + args.max_new,
                                                    dtype=dtype, load_in_4bit=True, fast_inference=False)
        model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32, lora_dropout=0,
                    target_modules=target_modules, bias="none", use_gradient_checkpointing="unsloth", random_state=42)
    else:
        opts = {"torch_dtype":dtype, "local_files_only":True}
        if not args.cpu_smoke:
            from transformers import BitsAndBytesConfig
            from peft import prepare_model_for_kbit_training
            opts.update(device_map={"":torch.cuda.current_device()}, quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype))
        model = AutoModelForCausalLM.from_pretrained(args.model, **opts)
        if not args.cpu_smoke:
            model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32,
                                                lora_dropout=0, target_modules=target_modules))
    cfg = GRPOConfig(output_dir=str(args.output), seed=42, learning_rate=5e-6, beta=0.04,
             num_train_epochs=1, max_steps=args.max_steps, num_generations=args.group_size,
             per_device_train_batch_size=args.group_size, gradient_accumulation_steps=1,
             generation_batch_size=args.group_size, max_prompt_length=args.max_prompt,
             max_completion_length=args.max_new, temperature=0.8, bf16=use_bf16,
             fp16=not use_bf16 and not args.cpu_smoke, use_cpu=args.cpu_smoke,
             gradient_checkpointing=not args.cpu_smoke, use_vllm=False,
             remove_unused_columns=False, logging_steps=1, save_steps=50, save_total_limit=2, report_to="none")
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok, reward_funcs=verifiable_reward,
                          train_dataset=Dataset.from_list(records))
    save_json(args.output / "stage4_run.json", spec)
    trained = trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(args.output))
    trainer.save_metrics("train", trained.metrics)
    save_json(args.output / "stage4_complete.json", {**spec, "global_step":trainer.state.global_step})


if __name__ == "__main__":
    main()
