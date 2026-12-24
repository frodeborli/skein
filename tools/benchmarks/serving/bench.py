#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""bench.py <base url> <model name> <benchmark name>: the serving benchmark, the same for every server (llama.cpp's llama-server, ollama, SkeinApp):
OpenAI-compatible /v1/chat/completions, streaming, standard library only. One JSON line per figure on stdout: {"benchmark","metric","value","unit"}.
  single_p<N>_ttft_s, single_p<N>_decode_tok_s   one stream, a prompt of about N tokens (128, 2048, 8192), 128 new tokens
  conc<C>_total_tok_s, conc<C>_ttft_p95_s         C concurrent streams (4, 16, 32), prompts of about 128 tokens (each its own), 128 new tokens each:
                                                  generated tokens over the wall time of the whole batch; the 95th percentile of the time to first token
  prefix_first_ttft_s, prefix_reused_ttft_s       a system prompt of about 4096 tokens shared by 6 requests with different questions, one after the other:
                                                  the first request's time to first token, and the median of the other five (prompt-cache reuse)
Time to first token: from sending the request to the first streamed delta with content or reasoning. Decode tokens/s: (completion tokens - 1) over the time
from the first to the last delta. Token counts are the server's own (usage); a prompt's size is tuned to the usage's prompt_tokens (reported on stderr).
A pass of every stream count runs first as a warm-up and is reported as <metric>_first_pass; the measured median is of REPS (3) passes after it. Env: REPS (3), NEW (128), THINK=0 (chat_template_kwargs enable_thinking false: sent only when set), SKIP=<comma list of parts: single,conc,prefix>.
"""
import http.client, json, os, statistics, sys, threading, time, urllib.parse

url, model, bm = sys.argv[1], sys.argv[2], sys.argv[3]
u = urllib.parse.urlparse(url)
NEW = int(os.environ.get('NEW', 128)); REPS = int(os.environ.get('REPS', 3)); SKIP = os.environ.get('SKIP', '').split(',')
WORDS = ("the quick brown fox jumps over the lazy dog while seven small boats drift across a quiet harbour at dawn and nobody counts the gulls "
         "that circle above the old stone pier where fishermen mend nets and trade stories about storms they survived long ago ").split()

SALT = int(time.time()) % 1000003   # a run never repeats an earlier run's prompt: no prompt-cache hits across runs

def text(n_words, seed):   # n_words of filler, different for each seed so that no two prompts share a prefix
    return f"[{SALT}-{seed}] " + " ".join(WORDS[(i * 7 + seed) % len(WORDS)] for i in range(n_words))

def stream(messages, new=NEW):
    """-> dict(ttft, last, first_t, tokens, prompt_tokens, text): one streamed request"""
    body = {"model": model, "messages": messages, "max_tokens": new, "stream": True, "stream_options": {"include_usage": True}, "temperature": 0, "ignore_eos": True}
    if os.environ.get('THINK') == '0': body["chat_template_kwargs"] = {"enable_thinking": False}
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=1800)
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200: raise RuntimeError(f"{r.status} {r.read()[:300]!r}")
    first = last = None; n_chunks = 0; usage = {}
    for raw in r:
        line = raw.strip()
        if not line.startswith(b"data:"): continue
        d = line[5:].strip()
        if d == b"[DONE]": break
        j = json.loads(d)
        if j.get("usage"): usage = j["usage"]
        ch = j.get("choices") or []
        if ch:
            dl = ch[0].get("delta", {})
            if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                now = time.perf_counter()
                if first is None: first = now
                last = now; n_chunks += 1
    c.close()
    if first is None: raise RuntimeError("no tokens streamed")
    return {"ttft": first - t0, "dur": last - first, "end": time.perf_counter() - t0, "tokens": usage.get("completion_tokens") or n_chunks, "prompt_tokens": usage.get("prompt_tokens"), "t0": t0}

def prompt_of(tokens, seed, system=None):   # a user message of about `tokens` tokens (tuned once per size from usage)
    w = CAL.get(tokens)
    if w is None:
        w = tokens // 2
        for _ in range(3):
            n = stream([{"role": "user", "content": text(w, 0) + "\nContinue this text."}], 1)["prompt_tokens"] or tokens
            w = max(8, int(w * tokens / n))
        CAL[tokens] = w; print(f"# {tokens} tokens: {w} words, prompt_tokens {n}", file=sys.stderr)
    return [{"role": "user", "content": text(w, seed) + "\nContinue this text."}]
CAL = {}

def emit(metric, vals, unit):
    print(json.dumps({"benchmark": bm, "metric": metric, "value": round(statistics.median(vals), 4), "unit": unit, "values": [round(v, 4) for v in vals]}), flush=True)

def p95(v): v = sorted(v); return v[min(len(v) - 1, int(round(0.95 * (len(v) - 1) + 0.4999)))] if len(v) > 1 else v[0]

stream(prompt_of(128, 99), 8)   # warm-up
if 'single' not in SKIP:
    for n in (128, 2048, 8192):
        tt, dt = [], []
        for r in range(REPS):
            s = stream(prompt_of(n, 1000 + r))
            tt.append(s["ttft"]); dt.append((s["tokens"] - 1) / s["dur"] if s["dur"] > 0 else 0)
        emit(f"single_p{n}_ttft_s", tt, "s"); emit(f"single_p{n}_decode_tok_s", dt, "tok/s")
if 'conc' not in SKIP:
    def conc_pass(C, r):   # one pass of C concurrent streams -> (generated tokens/s over the wall time, p95 TTFT) or None
        res = [None] * C; errs = []
        def one(i):
            try: res[i] = stream(prompt_of(128, 2000 + r * 100 + i))
            except Exception as e: errs.append(e)
        th = [threading.Thread(target=one, args=(i,)) for i in range(C)]
        t0 = time.perf_counter()
        for t in th: t.start()
        for t in th: t.join()
        wall = time.perf_counter() - t0
        if errs: print(f"# conc{C}: {len(errs)} failed: {errs[0]}", file=sys.stderr)
        ok = [x for x in res if x]
        return (sum(x["tokens"] for x in ok) / wall, p95([x["ttft"] for x in ok])) if ok else None
    for C in (4, 16, 32):
        first = conc_pass(C, 90)   # a warm-up pass of its own (the server may compile or size batches on first use): reported apart, not in the median
        if first: emit(f"conc{C}_total_tok_s_first_pass", [first[0]], "tok/s"); emit(f"conc{C}_ttft_p95_s_first_pass", [first[1]], "s")
        tot, p = [], []
        for r in range(REPS):
            x = conc_pass(C, r)
            if x: tot.append(x[0]); p.append(x[1])
        if tot: emit(f"conc{C}_total_tok_s", tot, "tok/s"); emit(f"conc{C}_ttft_p95_s", p, "s")
if 'prefix' not in SKIP:
    first, reused = [], []
    for r in range(REPS):
        sys_msg = {"role": "system", "content": prompt_of(4096, 5000 + r)[0]["content"]}
        ts = []
        for q in range(6):
            s = stream([sys_msg, {"role": "user", "content": f"Question {q}: summarise the text above in one sentence."}], 16)
            ts.append(s["ttft"])
        first.append(ts[0]); reused.append(statistics.median(ts[1:]))
    emit("prefix_first_ttft_s", first, "s"); emit("prefix_reused_ttft_s", reused, "s")
