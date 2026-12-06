#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# matrix.sh <tag>: the training throughput rows (bench.sh each: one run under the GPU lock, card peak sampled). Output: m/<tag>-*.log, matrix-<tag>.out
R=/home-lvm/frode/skein/runs/widen/r5; cd $R; T=$1; S=$HOME/models/smollm2-135m; L=$HOME/models/llama-3.2-1b
{
# SmolLM2-135M full fine-tune, B=4 T=1024 (4096 tokens a step)
for p in "BFloat16 bf16" "Float16 fp16" "Float32 fp32"; do set -- $p
  for ck in off on; do
    ./bench.sh $T-smol-$2-$ck skein lm.php $S 4 1024 $1 $ck 10 full
    for mode in eager compile; do ./bench.sh $T-smol-$2-$ck-torch-$mode torch lm.py $S 4 1024 $2 $ck 10 full $mode; done
  done
done
# LoRA on Llama 3.2 1B, BF16 base, B=4 T=512
for ck in off on; do
  ./bench.sh $T-lora-$ck skein lm.php $L 4 512 BFloat16 $ck 10 lora
  for mode in eager compile; do ./bench.sh $T-lora-$ck-torch-$mode torch lm.py $L 4 512 bf16 $ck 10 lora $mode; done
done
# ResNet-50 and ViT-B/16, batch 32
for v in resnet50 vitb16; do
  ./bench.sh $T-$v skein vision.php $v 32 10
  for p in fp32 tf32 bf16; do for mode in eager compile; do ./bench.sh $T-$v-torch-$p-$mode torch vision.py $v 32 10 $p $mode; done; done
done
} 2>&1 | tee $R/matrix-$T.out
