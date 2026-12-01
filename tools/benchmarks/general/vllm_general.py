# SPDX-License-Identifier: MIT OR Apache-2.0
"""vLLM on any model, the protocol of skein.php, offline through LLM.generate (CUDA graphs on, no prefix caching), greedy:
  python vllm_general.py <model dir> <prompts.json> bench <B list>   per B: B sequences of their own 128-token prompt, 128 new tokens each, after a warm-up at that B:
        decode tok/s = B * 127 / (the time of 128 tokens - the time of 1 token); then prefill tok/s of the 512- and 4,096-token prompts (one token each, the second of two runs)
  python vllm_general.py <model dir> <prompts.json> greedy [new tokens, 128]   the greedy tokens of the eight greedy prompts with the gap and the value of the two best raw logits
Run in ~/vllm-env: VLLM_USE_FLASHINFER_SAMPLER=0 (GPU_UTIL: gpu_memory_utilization, default 0.9; MAX_SEQS: max_num_seqs, default 32, greedy 8)"""
import json, os, sys, time
from vllm import LLM, SamplingParams, TokensPrompt

def main():   # (a function under the __main__ guard: vLLM may start its engine with spawn, which imports this file again)
    model, pf, mode = sys.argv[1:4]
    P = json.load(open(pf))
    greedy = mode == 'greedy'
    llm = LLM(model=model, max_model_len=4352, max_num_seqs=int(os.environ.get('MAX_SEQS', 8 if greedy else 32)), gpu_memory_utilization=float(os.environ.get('GPU_UTIL', '0.9')), enable_prefix_caching=False,
              **({'logprobs_mode': 'raw_logits'} if greedy else {}), **({'language_model_only': True} if os.environ.get('TEXT_ONLY') else {}))   # (TEXT_ONLY=1: a multimodal checkpoint's text model)
    def gen(ps, n, logprobs=None):
        sp = SamplingParams(temperature=0, max_tokens=n, ignore_eos=True, logprobs=logprobs)
        t = time.time(); out = llm.generate([TokensPrompt(prompt_token_ids=p) for p in ps], sp, use_tqdm=False); return time.time() - t, out
    if greedy:
        n = int(sys.argv[4]) if len(sys.argv) > 4 else 128
        for k, p in enumerate(P['greedy']):
            _, out = gen([p], n, logprobs=2)
            o = out[0].outputs[0]
            top = [sorted([v.logprob for v in lp.values()], reverse=True) for lp in o.logprobs]
            print(json.dumps({'prompt': k, 'tokens': list(o.token_ids), 'gaps': [round(t[0] - t[1], 5) for t in top], 'tops': [round(t[0], 4) for t in top]}), flush=True)
        sys.exit(0)
    NEW = int(os.environ.get('NEW', '128'))   # (NEW=n: n new tokens, for a profile's difference of two counts)
    PREFILL = [int(x) for x in os.environ.get('PREFILL', '512,4096').split(',') if x]
    for b in [int(x) for x in sys.argv[4].split(',') if x]:
        ps = P['decode'][:b]
        gen(ps, 8)
        t1 = min(gen(ps, 1)[0] for _ in range(2)); t128 = gen(ps, NEW)[0]
        print(json.dumps({'contender': 'vllm', 'B': b, 'decode_tok_s': round(b * (NEW - 1) / (t128 - t1), 1), 'per_sequence_tok_s': round((NEW - 1) / (t128 - t1), 1)}), flush=True)
    for n in PREFILL:
        p = P[f'p{n}']
        for _ in range(int(os.environ.get('PREFILL_RUNS', '2')) - 1): gen([p], 1)   # (PREFILL_RUNS=n: n runs, for a profile's difference of two counts)
        t = gen([p], 1)[0]
        print(json.dumps({'contender': 'vllm', 'prefill': n, 'prompt_tok_s': round(n / t, 1), 'ttft_s': round(t, 4)}), flush=True)


if __name__ == '__main__':
    main()
