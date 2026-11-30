# SPDX-License-Identifier: MIT OR Apache-2.0
"""The prompts of the general benchmarks as token ids, from the model's own Hugging Face tokenizer (so every contender reads the same ids):
python prompts.py <tokenizer dir> > prompts.json. decode: 32 prompts of 128 tokens (Tiny Shakespeare from 32 offsets, a BOS first where the
model has one); p512, p4096: one prompt of that length; greedy: greedy_agree.php's eight prompts."""
import json, os, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
text = open(os.path.expanduser('~/data/tinyshakespeare.txt')).read()
bos = tok('x', add_special_tokens=True)['input_ids'][:-len(tok('x', add_special_tokens=False)['input_ids'])]
ids = tok(text[:400000], add_special_tokens=False)['input_ids']
GREEDY = [
    "The history of the Hanseatic League begins in the twelfth century, when merchants from Lübeck",
    "<?php\n// A function that returns the n-th Fibonacci number, iteratively, with a docblock\nfunction fib(int $n): int\n{\n",
    "Det var en mørk og stormfull natt på Vestlandet. Fiskerne i den lille bygda hadde",
    "Theorem. Every bounded monotone sequence of real numbers converges.\n\nProof. Let",
    "{\"users\": [{\"id\": 1, \"name\": \"Ada\", \"roles\": [\"admin\"]}, {\"id\": 2, \"name\":",
    "Q: Why is the sky blue during the day but red at sunset?\nA:",
    "def quicksort(xs):\n    \"\"\"Sort a list with quicksort and return a new list.\"\"\"\n",
    "Recipe: classic French onion soup. Ingredients: six large yellow onions, butter,",
]
cut = lambda off, n: bos + ids[off:off + n - len(bos)]
print(json.dumps({'bos': bos, 'decode': [cut(1000 * k, 128) for k in range(32)], 'p512': cut(50000, 512), 'p4096': cut(60000, 4096),
                  'greedy': [tok(p, add_special_tokens=True)['input_ids'] for p in GREEDY]}))
