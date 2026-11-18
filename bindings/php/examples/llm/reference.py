# SPDX-License-Identifier: MIT OR Apache-2.0
# The reference for generate.php: Hugging Face transformers' greedy decoding of the same model (float32), as lists of token ids.
#   python3 reference.py /path/to/hf-model-dir 50 "prompt one" "prompt two" ...
# The model directory is the original SmolLM2-135M-Instruct (config.json, model.safetensors, tokenizer.json), not the ONNX export.
import json, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path, n, prompts = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
for p in prompts:
    ids = tok(p, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=n, do_sample=False, attention_mask=torch.ones_like(ids), pad_token_id=2)
    print(json.dumps(out[0][ids.shape[1]:].tolist()))
