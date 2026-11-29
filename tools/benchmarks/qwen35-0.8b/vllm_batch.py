# SPDX-License-Identifier: MIT OR Apache-2.0
"""vLLM batched decode on Qwen3.5-0.8B (Float16), the protocol of skein_batch.php: B sequences of their own 128-token prompt (the 27B baseline's
prompt and tokens, rotated by 7 per sequence), 128 new tokens each, greedy, CUDA graphs on (vLLM's default), offline through LLM.generate.
Decode tok/s: B * 127 / (the time of 128 tokens - the time of 1 token). Run: VLLM_USE_FLASHINFER_SAMPLER=0 ~/vllm-env/bin/python vllm_batch.py <model dir> 1,2,4,8,16,32 (GPU_UTIL: gpu_memory_utilization, default 0.85;
the 27B AWQ checkpoint needs 0.95; MTP=k: with the model's MTP head, k drafts)"""
import json, os, sys, time
from vllm import LLM, SamplingParams, TokensPrompt
def main():
    model, bs = sys.argv[1], [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '1,2,4,8,16,32').split(',')]
    here = os.path.dirname(os.path.abspath(__file__))
    base = json.load(open(os.path.join(here, '../../../docs/baselines/qwen27b-3090.tokens.json')))
    mtp = int(os.environ.get('MTP', '0'))   # (MTP=k: speculative decoding with the model's MTP head, k drafts)
    llm = LLM(model=model, dtype='float16', max_model_len=512, max_num_seqs=max(bs), gpu_memory_utilization=float(os.environ.get('GPU_UTIL', '0.85')), enable_prefix_caching=False, language_model_only=True,
              **({'speculative_config': {'method': 'mtp', 'num_speculative_tokens': mtp}} if mtp else {}))
    tok = llm.get_tokenizer()
    vocab = llm.llm_engine.model_config.get_vocab_size()
    ids = [t % vocab for t in tok.encode(base['prompt'], add_special_tokens=False) + base['tokens']]
    prompts = [((ids[k * 7 % len(ids):] + ids)[:128]) for k in range(max(bs))]
    def gen(ps, n):
        sp = SamplingParams(temperature=0, max_tokens=n, ignore_eos=True)
        t = time.time(); llm.generate([TokensPrompt(prompt_token_ids=p) for p in ps], sp, use_tqdm=False); return time.time() - t
    for b in bs:
        ps = prompts[:b]
        gen(ps, 8)   # (warm-up at this batch size)
        t1 = min(gen(ps, 1) for _ in range(2)); t128 = gen(ps, 128)
        print(json.dumps({'B': b, 'contender': 'vllm' + (f'-mtp{mtp}' if mtp else ''), 'decode_tok_s': round(b * 127 / (t128 - t1), 1), 'end_to_end_tok_s': round(b * 128 / t128, 1), 'per_sequence_tok_s': round(127 / (t128 - t1), 1)}), flush=True)

if __name__ == '__main__':
    main()
