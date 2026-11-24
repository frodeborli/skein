#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# tools/release/install-test/run.sh <cuda|vulkan> <work dir>: the install test of a release in a clean container on this machine (Docker with the
# NVIDIA runtime): a CUDA devel image (the CUDA toolkit, nothing else) or a plain Ubuntu with the Vulkan SDK packages (the NVIDIA driver's Vulkan
# through the runtime). The sources are this working tree (tracked and new files); ext-buffers comes from Packagist; PIE 1.6.0; the model
# QWEN35_DIR (Qwen3.5-0.8B). GPU_LOCK: a lock file the generation takes (flock). Writes the whole log to <work dir>/<kind>.log
set -e
kind=${1:?usage: run.sh <cuda|vulkan> <work dir>}
work=${2:?usage: run.sh <cuda|vulkan> <work dir>}
here=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$here" rev-parse --show-toplevel)
QWEN35_DIR=${QWEN35_DIR:-$HOME/models/qwen35-0.8b-bf16}
GPU_LOCK=${GPU_LOCK:-/home-lvm/frode/skein/runs/gpu.lock}
PIE_URL=https://github.com/php/pie/releases/download/1.6.0/pie.phar
PIE_SHA256=81041b276f4e23dfdfa6dc941e5745f9adec824a1bcf6141e226181ef43f519e
ctx=$work/$kind
# (the previous run's build files are root's, written in the container: removed by root in a container)
[ -d "$ctx" ] && docker run --rm -v "$work:/w" ubuntu:24.04 rm -rf "/w/$kind"
mkdir -p "$ctx/src/skein"
(cd "$root" && git ls-files -co --exclude-standard -z | tar --null -T - -cf -) | tar -x -C "$ctx/src/skein"
curl -fsSL -o "$ctx/pie.phar" "$PIE_URL"
[ "$( (sha256sum "$ctx/pie.phar" 2>/dev/null || shasum -a 256 "$ctx/pie.phar") | cut -d' ' -f1)" = "$PIE_SHA256" ] || { echo "pie.phar: wrong sha256"; exit 1; }
cp "$here/inside.sh" "$here/generate.php" "$ctx/"
case $kind in
cuda) image=nvidia/cuda:12.8.0-devel-ubuntu24.04; caps=compute,utility; dev=ggml-cuda:0; extra=; opts= ;;
vulkan) image=ubuntu:24.04; caps=graphics,compute,utility; dev=ggml-vulkan:0; extra="libvulkan-dev glslc libvulkan1 spirv-headers"; opts="--enable-skein-vulkan" ;;
*) echo "unknown kind $kind"; exit 1 ;;
esac
echo "== $kind: $image, skein $(git -C "$root" rev-parse --short HEAD)$( [ -n "$(git -C "$root" status --porcelain)" ] && echo ' (with uncommitted changes)')"
[ -n "${BASE_IMAGE:-}" ] && image=$BASE_IMAGE   # (an image with step 1's packages installed already: apt-get install is then a no-op)
# (Vulkan: the NVIDIA container toolkit brings the driver's libraries but not always its Vulkan ICD file: the host's, read-only)
icd=; [ "$kind" = vulkan ] && for f in /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json; do [ -f "$f" ] && icd="-v $f:/etc/vulkan/icd.d/nvidia_icd.json:ro" && break; done
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=$caps -e EXTRA_PACKAGES="$extra" -e PIE_OPTIONS="$opts" --memory=40g --memory-swap=40g \
	-v "$ctx:/work" -v "$GPU_LOCK:/work/gpu.lock" -v "$QWEN35_DIR:/model:ro" $icd "$image" sh /work/inside.sh "$dev" > "$work/$kind.log" 2>&1
echo "== $kind: exit $?"
