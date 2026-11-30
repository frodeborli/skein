#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# llama_greedy.sh <llama-greedy binary> <model.gguf> <prompts.json> [new tokens, 128]: llama.cpp's greedy tokens (on the GPU: NGL=99) of the eight
# greedy prompts as compare.php reads them ({"prompt", "tokens", "gaps", "tops"} per line)
bin=$1 m=$2 pf=$3 n=${4:-128}
for k in $(seq 0 7); do
	ids=$(php -r '$p = json_decode(file_get_contents($argv[1]), true); echo implode(",", $p["greedy"][(int)$argv[2]]);' "$pf" $k)
	NGL=99 "$bin" "$m" "$n" "ids:$ids" 2>/dev/null | php -r '$j = json_decode(stream_get_contents(STDIN), true); echo json_encode(["prompt" => (int)$argv[1], "tokens" => array_column($j["ids"], 0), "gaps" => array_column($j["ids"], 3), "tops" => array_column($j["ids"], 2)]), "\n";' $k
done
