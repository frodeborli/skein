# SPDX-License-Identifier: MIT OR Apache-2.0
"""Hugging Face transformers generate() on Qwen3.5 / 3.8, the protocol of skein_batch.php and vllm_batch.py: B sequences of their own 128-token
prompt (the 27B baseline's prompt and tokens, rotated by 7 per sequence), 128 new tokens each, greedy, Float16. Decode tok/s: B * 127 / (the time
of 128 tokens - the time of 1 token). Modes: 'eager' (transformers' defaults: a dynamic cache, no compilation), 'compile' (a static cache,
the forward compiled by torch.compile, mode reduce-overhead: CUDA graphs) and 'compile-default' (the same, torch.compile's default mode: no CUDA graphs).
Run (its own venv, runs/r96/hf-venv): python hf_batch.py <model dir> <eager | compile> 1,8,16
A configuration that cannot run prints {"B": b, "error": "..."} (out of memory, an unsupported cache or quantisation kernel) and goes on."""
import json, os, sys, time, traceback
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    model_dir, mode = sys.argv[1], sys.argv[2]
    bs = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '1,8,16').split(',')]
    here = os.path.dirname(os.path.abspath(__file__))
    base = json.load(open(os.path.join(here, '../../../docs/baselines/qwen27b-3090.tokens.json')))
    tok = AutoTokenizer.from_pretrained(model_dir)
    t0 = time.time()
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float16, device_map='cuda')
    except Exception as e:   # (out of memory, an unsupported quantisation: every B fails the same way)
        for b in bs: report(b, mode, error=reason(e))
        return
    model.eval()
    load_s = time.time() - t0
    vocab = model.config.get_text_config().vocab_size
    ids = [t % vocab for t in tok.encode(base['prompt'], add_special_tokens=False) + base['tokens']]
    prompts = [((ids[k * 7 % len(ids):] + ids)[:128]) for k in range(max(bs))]
    if mode in ('compile', 'compile-default'):   # (compile-default: torch.compile's default mode, no CUDA graphs)
        model.generation_config.cache_implementation = 'static'
        model.forward = torch.compile(model.forward, mode='reduce-overhead' if mode == 'compile' else 'default', fullgraph=True)

    def gen(x, n):
        torch.cuda.synchronize(); t = time.time()
        with torch.inference_mode():
            out = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id or 0)
        torch.cuda.synchronize()
        return time.time() - t, out

    for b in bs:
        x = torch.tensor(prompts[:b], device='cuda')
        try:
            gen(x, 8)   # (warm-up at this batch size: compilation, CUDA graphs)
            gen(x, 128) if mode.startswith('compile') else None   # (a static cache's graphs for the whole length)
            t1 = min(gen(x, 1)[0] for _ in range(2))
            t128, out = gen(x, 128)
            report(b, mode, decode_tok_s=round(b * 127 / (t128 - t1), 1), end_to_end_tok_s=round(b * 128 / t128, 1),
                   per_sequence_tok_s=round(127 / (t128 - t1), 1), load_s=round(load_s, 1),
                   peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2), seq0=out[0, 128:144].tolist())
        except Exception as e:
            report(b, mode, error=reason(e))
        finally:
            torch.cuda.empty_cache()


def reason(e):
    if isinstance(e, torch.OutOfMemoryError): return 'out of memory: ' + str(e).split('.')[0]
    tb = traceback.format_exception_only(type(e), e)[-1].strip()
    return tb[:300]


def report(b, mode, **kv):
    print(json.dumps({'B': b, 'contender': 'transformers ' + mode, **kv}), flush=True)


if __name__ == '__main__':
    main()
