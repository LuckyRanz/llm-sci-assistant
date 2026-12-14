"""Compare actual LLaMA-Factory DPO examples with the prompts and scorer used by GRPO."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from multitask_protocol import ROOT, load_json, render, save_json, signature
from train_grpo_7b import verifiable_reward


def split_example(row, branch):
    ids = row[branch + '_input_ids']
    labels = row[branch + '_labels']
    if len(ids) != len(labels):
        raise ValueError('Input and label lengths differ')
    start = next((i for i, label in enumerate(labels) if label != -100), len(ids))
    if not 0 < start < len(ids) or labels[start:] != ids[start:]:
        raise ValueError('Invalid prompt mask or empty target in ' + branch)
    return ids[:start], labels[start:]


def audit(opts, scratch):
    cache = scratch / 'd'
    cache.mkdir(exist_ok=True)
    os.environ.update(HF_HOME=str(scratch), HF_DATASETS_CACHE=str(cache),
                      HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    import yaml
    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments, ModelArguments
    from transformers import AutoTokenizer, Seq2SeqTrainingArguments

    data = opts.data.resolve()
    cfg = yaml.safe_load((ROOT / 'configs/stage4_dpo.yaml').read_text(encoding='utf-8'))
    data_args = DataArguments(dataset=cfg['dataset'], dataset_dir=str(data / 'stage4'), template=cfg['template'],
                              cutoff_len=cfg['cutoff_len'], preprocessing_batch_size=32)
    dpo_path = (opts.dpo_tokenizer or opts.tokenizer).resolve()
    model_args = ModelArguments(model_name_or_path=str(dpo_path), cache_dir=str(cache))
    train_args = Seq2SeqTrainingArguments(output_dir=str(scratch / 'trainer'), use_cpu=True, do_train=True,
                                          report_to='none', disable_tqdm=True, seed=cfg['seed'])
    dpo_tok = AutoTokenizer.from_pretrained(dpo_path, local_files_only=True)
    grpo_tok = AutoTokenizer.from_pretrained(opts.tokenizer.resolve(), padding_side='left', local_files_only=True)
    template = get_template_and_fix_tokenizer(dpo_tok, data_args)
    # LLaMA-Factory's DPO workflow requests the pairwise processor via stage='rm'.
    prepared = get_dataset(template, model_args, data_args, train_args, stage='rm', tokenizer=dpo_tok)['train_dataset']
    rl_rows = [json.loads(line) for line in (data / 'grpo_rlvr_prompts.jsonl').read_text(encoding='utf-8').splitlines()]
    pairs = load_json(data / 'stage4/preferences.json')
    manifest = load_json(data / 'stage4/manifest.json')
    if signature(pairs) != manifest['dpo_pairs_sha256'] or signature(rl_rows) != manifest['ordered_rl_data_sha256']:
        raise ValueError('Preference or reward data differ from the experiment manifest')
    if len(prepared) != len(pairs) or len(pairs) != len(rl_rows):
        raise ValueError(f'DPO loader returned {len(prepared)} examples for {len(pairs)} pairs and {len(rl_rows)} GRPO prompts')

    counts = {}
    examples = {}
    for index, (encoded, pair, rl) in enumerate(zip(prepared, pairs, rl_rows)):
        if (rl['prompt'], rl['tools']) != (pair['messages'], pair['tools']):
            raise ValueError('DPO and GRPO source order differs at example ' + str(index))
        chosen_prompt, chosen = split_example(encoded, 'chosen')
        rejected_prompt, rejected = split_example(encoded, 'rejected')
        if chosen_prompt != rejected_prompt:
            raise ValueError('DPO chosen and rejected inputs have different prompts')
        prompt = render(grpo_tok, rl['prompt'], json.loads(rl['tools'] or '[]'))
        grpo_ids = grpo_tok.encode(prompt, add_special_tokens=False)
        judgment = json.dumps({k: v for k, v in rl.items() if k not in ('prompt', 'source_ids')}, ensure_ascii=False)
        chosen_text, rejected_text = dpo_tok.batch_decode([chosen, rejected], skip_special_tokens=True)
        pos, neg = verifiable_reward([chosen_text, rejected_text], [judgment, judgment])
        kind = rl['task_type']
        group = counts.setdefault(kind, Counter())
        group['pairs'] += 1
        group['same_prompt_token_ids'] += int(chosen_prompt == grpo_ids)
        group['distinct_target_token_ids'] += int(chosen != rejected)
        group['chosen_full_reward'] += int(pos == 1.0)
        group['chosen_strictly_preferred'] += int(pos > neg)
        group['max_dpo_sequence_tokens'] = max(group['max_dpo_sequence_tokens'], len(chosen_prompt) + max(len(chosen), len(rejected)))
        group['max_grpo_prompt_tokens'] = max(group['max_grpo_prompt_tokens'], len(grpo_ids))
        if chosen_prompt != grpo_ids and kind not in examples:
            dpo_text = dpo_tok.decode(chosen_prompt, skip_special_tokens=False)
            offset = next((i for i, (a, b) in enumerate(zip(dpo_text, prompt)) if a != b), min(len(dpo_text), len(prompt)))
            examples[kind] = {'index': index, 'first_different_character': offset,
                              'dpo_excerpt': dpo_text[max(0, offset - 20):offset + 70],
                              'grpo_excerpt': prompt[max(0, offset - 20):offset + 70]}

    checks = ('same_prompt_token_ids', 'distinct_target_token_ids', 'chosen_full_reward', 'chosen_strictly_preferred')
    return {'passed': all(g[k] == g['pairs'] for g in counts.values() for k in checks),
            'dpo_loaded_rows': len(prepared), 'grpo_source_rows': len(rl_rows), 'by_task': counts,
            'dpo_cutoff': data_args.cutoff_len, 'prompt_mismatch_examples': examples,
            'dpo_pairs_sha256': manifest['dpo_pairs_sha256'], 'ordered_rl_data_sha256': manifest['ordered_rl_data_sha256'],
            'dpo_tokenizer_source': 'separately supplied' if opts.dpo_tokenizer else 'original Qwen tokenizer with LLaMA-Factory qwen template',
            'tokenizer_files_sha256': {k: {name: hashlib.sha256((path / name).read_bytes()).hexdigest()
                                           for name in ('tokenizer.json', 'tokenizer_config.json')}
                                       for k, path in [('dpo', dpo_path), ('grpo', opts.tokenizer)]},
            'versions': {k: version(k) for k in ('llamafactory', 'transformers', 'tokenizers', 'datasets', 'trl')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer', type=Path, required=True, help='Original local Qwen tokenizer directory')
    parser.add_argument('--dpo-tokenizer', type=Path, help='Optionally use the tokenizer saved with the merged SFT model')
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scratch-parent', type=Path, help='Existing short path for temporary data, useful on Windows')
    opts = parser.parse_args()
    # datasets encodes its cache path a second time in a lock filename on Windows.
    with TemporaryDirectory(prefix='sg', dir=opts.scratch_parent) as scratch:
        report = audit(opts, Path(scratch))
        save_json(opts.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
