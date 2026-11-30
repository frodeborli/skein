# SPDX-License-Identifier: MIT OR Apache-2.0
"""ExLlamaV3 batched decode, the protocol of skein_batch.php and vllm_batch.py: B sequences of their own 128-token prompt (the 27B baseline's
prompt and tokens, rotated by 7 per sequence), 128 new tokens each, greedy, all enqueued at once. Decode tok/s: (the tokens of the 128-token
round - those of the 1-token round) / (its time - the 1-token round's time), after a warm-up at this batch size (its CUDA graphs and kernel
tuning are per shape). The prompts stay in its cache between the rounds, so end-to-end is not comparable and is not reported.
Run: [EXL3_REPLAY_ROLLBACK=1 EXL3_FAST_ACCEPT=1 ...] ~/exl3-env/bin/python exl3_batch.py <B> -m <exl3 model dir> [-mtp -ndt 6] [-cq 8]
(the EXL3_* variables are read when exllamav3 is imported: set them in the environment; replay rollback is needed with -mtp)"""
import argparse, json, os, sys, time
b = int(sys.argv.pop(1))
import torch
from exllamav3 import model_init, Generator, Job, GreedySampler

parser = argparse.ArgumentParser()
model_init.add_args(parser, add_draft_model_args=True, default_cache_size=max(4096, 1024 * b), default_autosplit_max_batch_size=b)
args = parser.parse_args()
model, config, cache, tokenizer, draft_model, draft_config, draft_cache = model_init.init(args)
gen = Generator(model=model, cache=cache, tokenizer=tokenizer, draft_model=draft_model, draft_cache=draft_cache,
                num_draft_tokens=getattr(args, 'num_draft_tokens', None), max_batch_size=b)
here = os.path.dirname(os.path.abspath(__file__))
base = json.load(open(os.path.join(here, '../../../docs/baselines/qwen27b-3090.tokens.json')))
ids = tokenizer.encode(base['prompt']).flatten().tolist() + base['tokens']
prompts = [torch.tensor([(ids[k * 7 % len(ids):] + ids)[:128]], dtype=torch.long) for k in range(b)]

def run(n):
    for k, p in enumerate(prompts):
        gen.enqueue(Job(input_ids=p, max_new_tokens=n, sampler=GreedySampler(), identifier=k))
    t, tokens, acc, rej, peak = time.time(), 0, 0, 0, 0
    while gen.num_remaining_jobs():
        peak = max(peak, len(gen.active_jobs))
        for r in gen.iterate():
            if r.get('eos'):
                tokens += r.get('new_tokens', 0); acc += r.get('accepted_draft_tokens', 0); rej += r.get('rejected_draft_tokens', 0)
    return time.time() - t, tokens, acc, rej, peak

run(48)   # (warm-up at this batch size)
t1, n1 = min(run(1)[:2] for _ in range(2))
t, n, acc, rej, peak = run(128)
mtp = getattr(args, 'num_draft_tokens', None) if draft_model is not None or acc + rej else 0
print(json.dumps({'B': b, 'contender': 'exl3' + (f'-mtp{mtp}' if mtp else ''), 'decode_tok_s': round((n - n1) / (t - t1), 1), 'per_sequence_tok_s': round((n - n1) / (t - t1) / b, 1),
                  'tokens': n, 'active_at_once': peak, **({'acceptance': round(acc / max(1, acc + rej), 3)} if acc + rej else {})}), flush=True)
