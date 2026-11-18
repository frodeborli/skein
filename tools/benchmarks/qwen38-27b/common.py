# SPDX-License-Identifier: MIT OR Apache-2.0
"""Shared by the contenders' benchmark scripts: the prompts (the 27B gate's chat prompt; prompts of exactly 512 and 4,096 tokens cut from Tiny
Shakespeare), page-cache eviction (a cold load), and the JSON result line."""
import json, os, sys

GATE = '<|im_start|>user\nExplain in three sentences why the sky is blue.<|im_end|>\n<|im_start|>assistant\n'
TEXT = os.environ.get('TINYSHAKESPEARE', os.path.expanduser('~/data/tinyshakespeare.txt'))   # (the file of karpathy/char-rnn)

def long_prompt_ids(tok_encode, n):
    ids = tok_encode(open(TEXT).read()[:200000])
    return ids[:n]

def evict(path):
    for d, _, fs in os.walk(path):
        for f in fs:
            fd = os.open(os.path.join(d, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)

def emit(d):
    print('RESULT ' + json.dumps(d), flush=True)
