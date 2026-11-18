# SPDX-License-Identifier: MIT OR Apache-2.0
"""vLLM on the 27B AWQ (compressed-tensors int4, group 32): load (cold/warm), TTFT, prefill tok/s at 512 and 4,096 tokens, single-stream greedy decode
at 128 and 1,024 tokens, batched decode at 4 and 8, the 64 greedy tokens of the gate prompt with the gap of the two best logprobs; optionally MTP.
Run in ~/vllm-bench/.venv: VLLM_USE_FLASHINFER_SAMPLER=0 python vllm_bench.py <model dir> [--mtp K] [--cold]"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GATE, long_prompt_ids, evict, emit
ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('--mtp', type=int, default=0); ap.add_argument('--cold', action='store_true')
a = ap.parse_args()
from vllm import LLM, SamplingParams, TokensPrompt

def main():
  if a.cold: evict(a.model)
  t0 = time.time()
  kw = dict(model=a.model, max_model_len=1536 if a.mtp else 5248, max_num_seqs=1 if a.mtp else 8, gpu_memory_utilization=0.97 if a.mtp else 0.95, enable_prefix_caching=False, language_model_only=True)   # (text only, as Skein: the vision tower not loaded)
  if a.mtp: kw['speculative_config'] = {'method': 'mtp', 'num_speculative_tokens': a.mtp}
  llm = LLM(**kw)
  load = time.time() - t0
  tok = llm.get_tokenizer()
  gate = tok.encode(GATE, add_special_tokens=False)
  def gen(prompts, n, logprobs=None):
      sp = SamplingParams(temperature=0, max_tokens=n, ignore_eos=True, logprobs=logprobs)
      t = time.time(); out = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp, use_tqdm=False); return time.time() - t, out
  gen([gate], 8)   # (warm-up: graphs captured, kernels loaded)
  r = {'contender': 'vllm' + (f'-mtp{a.mtp}' if a.mtp else ''), 'cold': a.cold, 'load_s': round(load, 1)}
  t1, _ = gen([gate], 1); r['ttft_s'] = round(t1, 3)
  for n in [128, 1024]:   # (MTP: a 1,536-token context, one sequence: what fits)
      tn, out = gen([gate], n); r[f'decode_{n}_tok_s'] = round((n - 1) / (tn - t1), 2)
  for n in ([512] if a.mtp else [512, 4096]):
      p = long_prompt_ids(lambda s: tok.encode(s, add_special_tokens=False), n)
      gen([p], 1); tp, _ = gen([p], 1); r[f'prefill_{n}_tok_s'] = round(n / tp, 1)
  if not a.mtp:
      for b in [4, 8]:
          gen([gate] * b, 8)   # (warm-up at this batch size: its CUDA graph and kernels)
          tb, out = gen([gate] * b, 128); r[f'batch_{b}_tok_s'] = round(b * 128 / tb, 1)
  _, out = gen([gate], 64, logprobs=2)
  o = out[0].outputs[0]
  r['tokens'] = list(o.token_ids)
  r['gaps'] = [round(sorted([v.logprob for v in lp.values()], reverse=True)[0] - sorted([v.logprob for v in lp.values()], reverse=True)[1], 4) if len(lp) > 1 else None for lp in o.logprobs]
  emit(r)


if __name__ == '__main__':
    main()
