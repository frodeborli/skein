#!/bin/sh
# SPDX-License-Identifier: MIT OR Apache-2.0
# tools/pie/native.sh: the native part of the PHP extension's build from source (PIE: pie install skein/ext-skein; bindings/php/config.m4 runs
# it when no prebuilt libskein is given). Builds ggml (llama.cpp's, at the commit the ggml plugin is tested against, downloaded and checked
# unless SKEIN_GGML_SOURCE names a local llama.cpp tree), then libskein and its ggml plugin, into $OUT/lib:
#   libskein, libggml*, plugins/libskein-backend-ggml
# which the extension's `make install` copies to <extension_dir>/skein/ (the plugin directory libskein is built with: $SKEIN_PLUGIN_DIR).
#
# Environment (config.m4 sets it from its options):
#   ROOT                   the libskein source tree                OUT                 the build directory
#   SKEIN_PLUGIN_DIR       where the installed plugin will be      SKEIN_JOBS          parallel jobs (default: the processors)
#   SKEIN_CUDA, SKEIN_VULKAN, SKEIN_METAL: auto (default) | yes | no. auto builds a GPU backend when its toolkit is there; yes fails with what
#     to install when it is not; no leaves it out. auto fails only when a GPU is there and no GPU backend could be built for it.
#   SKEIN_SLANG            auto (default: Slang is bundled where the CUDA kernels are built) | yes | no. Slang (36 MB, pinned release, downloaded and checked
#                          by CMake: core/slang.cmake) goes to $OUT/lib/slang/, where libskein finds it beside itself
#   SKEIN_SLANG_DIR        a Slang release unpacked already (no download: a build machine without network)
#   SKEIN_CUDA_ARCHITECTURES  CMake's CUDA architectures (default: the GPUs of this machine, else 75;80;86;89;90, and 120 with CUDA 12.8+)
#   SKEIN_GGML_SOURCE      a llama.cpp tree at the pinned commit (no download)
set -e
GGML_COMMIT=29b52d398b294509746ec0a3f28948a3107c0213   # llama.cpp b12600 (ggml 1.0.0): plugins/ggml/NOTES.md
GGML_SHA256=baf317f31a6881ef02850691d1287cdfb04edd989261d8384deca7dd2b36956f   # GitHub's archive of it
: "${ROOT:?}" "${OUT:?}" "${SKEIN_PLUGIN_DIR:?}"
SLANG=${SKEIN_SLANG:-auto}
CUDA=${SKEIN_CUDA:-auto}; VULKAN=${SKEIN_VULKAN:-auto}; METAL=${SKEIN_METAL:-auto}
os=$(uname -s)
jobs=${SKEIN_JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}
say() { echo "skein: $*"; }
die() { echo "skein: error: $*" >&2; exit 1; }
if [ "$os" = Darwin ]; then pkg="brew install"; else pkg="apt install (Debian, Ubuntu; dnf, apk: the same packages)"; fi

# the build tools
command -v cmake >/dev/null 2>&1 || die "CMake 3.16 or later is needed to build libskein and ggml: $pkg cmake"
cv=$(cmake --version | sed -n 's/^cmake version \([0-9]*\)\.\([0-9]*\).*/\1 \2/p')
set -- $cv
[ "${1:-0}" -gt 3 ] || { [ "${1:-0}" -eq 3 ] && [ "${2:-0}" -ge 16 ]; } || die "CMake 3.16 or later is needed (this is $(cmake --version | head -1)): $pkg cmake"
cxx=${CXX:-c++}
command -v "$cxx" >/dev/null 2>&1 || command -v g++ >/dev/null 2>&1 || command -v clang++ >/dev/null 2>&1 ||
	die "a C++17 compiler is needed: $( [ "$os" = Darwin ] && echo 'xcode-select --install' || echo "$pkg g++ (build-essential)")"

# the GPU toolkits
gpu_nvidia=no
{ [ -e /proc/driver/nvidia/version ] || nvidia-smi -L >/dev/null 2>&1; } && gpu_nvidia=yes
nvcc=$(command -v nvcc 2>/dev/null || true)
for d in "${CUDA_HOME:-}" "${CUDA_PATH:-}" /usr/local/cuda /opt/cuda; do [ -z "$nvcc" ] && [ -n "$d" ] && [ -x "$d/bin/nvcc" ] && nvcc=$d/bin/nvcc; done
have_vulkan=no
vk_missing=
{ pkg-config --exists vulkan 2>/dev/null || [ -f /usr/include/vulkan/vulkan.h ] || [ -f /usr/local/include/vulkan/vulkan.h ] || [ -n "${VULKAN_SDK:-}" ]; } || vk_missing="the Vulkan headers and loader (libvulkan-dev)"
command -v glslc >/dev/null 2>&1 || vk_missing="${vk_missing:+$vk_missing, }the shader compiler glslc (glslc; or the LunarG Vulkan SDK)"
{ [ -f /usr/include/spirv/unified1/spirv.hpp ] || [ -f /usr/local/include/spirv/unified1/spirv.hpp ] || [ -f /opt/homebrew/include/spirv/unified1/spirv.hpp ] || [ -n "${VULKAN_SDK:-}" ]; } ||
	vk_missing="${vk_missing:+$vk_missing, }the SPIR-V headers (spirv-headers)"
[ -z "$vk_missing" ] && have_vulkan=yes

case $CUDA in
yes) [ -n "$nvcc" ] || die "CUDA was asked for (--enable-skein-cuda) and nvcc was not found (PATH, CUDA_HOME, /usr/local/cuda): install the CUDA toolkit 12 (https://developer.nvidia.com/cuda-downloads; Debian/Ubuntu: nvidia-cuda-toolkit, or NVIDIA's cuda-toolkit-12-x), or set CUDA_HOME" ;;
no) ;;
*) if [ -n "$nvcc" ]; then CUDA=yes; else CUDA=no; fi ;;
esac
case $VULKAN in
yes) [ "$have_vulkan" = yes ] || die "Vulkan was asked for (--enable-skein-vulkan) and $vk_missing is missing: $pkg libvulkan-dev glslc spirv-headers" ;;
no) ;;
*) VULKAN=$have_vulkan ;;
esac
case $METAL in
yes) [ "$os" = Darwin ] || die "Metal was asked for (--enable-skein-metal): Metal is macOS's" ;;
no) ;;
*) if [ "$os" = Darwin ]; then METAL=yes; else METAL=no; fi ;;
esac
if [ "$gpu_nvidia" = yes ] && [ "$CUDA" = no ] && [ "$VULKAN" = no ] && [ "${SKEIN_CUDA:-auto}" = auto ] && [ "${SKEIN_VULKAN:-auto}" = auto ]; then
	die "this machine has an NVIDIA GPU, and neither the CUDA toolkit (nvcc) nor the Vulkan SDK ($vk_missing) is installed, so only the CPU backend could be built. Install the CUDA toolkit 12 (https://developer.nvidia.com/cuda-downloads; Debian/Ubuntu: nvidia-cuda-toolkit), or $pkg libvulkan-dev glslc spirv-headers; or build for the CPU only: --disable-skein-cuda --disable-skein-vulkan"
fi
say "backends: CPU yes, CUDA $CUDA${nvcc:+ ($nvcc)}, Vulkan $VULKAN, Metal $METAL"

# CUDA architectures
arch=${SKEIN_CUDA_ARCHITECTURES:-}
if [ "$CUDA" = yes ] && [ -z "$arch" ]; then
	if nvidia-smi -L >/dev/null 2>&1; then arch=native
	else
		arch="75;80;86;89;90"
		cver=$("$nvcc" --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1\2/p')
		[ "${cver:-0}" -ge 128 ] && arch="$arch;120"
		say "no GPU visible while building: CUDA architectures $arch (--with-skein-cuda-architectures=... to choose)"
	fi
fi

# ggml's sources
src=${SKEIN_GGML_SOURCE:-}
if [ -z "$src" ]; then
	src=$OUT/llama.cpp-$GGML_COMMIT
	if [ ! -f "$src/ggml/CMakeLists.txt" ]; then
		tgz=$OUT/llama.cpp-$GGML_COMMIT.tar.gz
		url=https://github.com/ggml-org/llama.cpp/archive/$GGML_COMMIT.tar.gz
		mkdir -p "$OUT"
		say "downloading ggml (llama.cpp $GGML_COMMIT, 36 MB)"
		if command -v curl >/dev/null 2>&1; then curl -fsSL -o "$tgz" "$url" || die "could not download $url (no network: --with-skein-ggml-source=<a llama.cpp tree at $GGML_COMMIT>)"
		elif command -v wget >/dev/null 2>&1; then wget -q -O "$tgz" "$url" || die "could not download $url (no network: --with-skein-ggml-source=<a llama.cpp tree at $GGML_COMMIT>)"
		else die "curl or wget is needed to download ggml: $pkg curl (or --with-skein-ggml-source=<a llama.cpp tree at $GGML_COMMIT>)"; fi
		sum=$( (sha256sum "$tgz" 2>/dev/null || shasum -a 256 "$tgz") | cut -d' ' -f1)
		[ "$sum" = "$GGML_SHA256" ] || die "the download of $url has sha256 $sum, not $GGML_SHA256"
		rm -rf "$src.part" && mkdir -p "$src.part" && tar -xzf "$tgz" -C "$src.part" --strip-components=1 && rm -rf "$src" && mv "$src.part" "$src" && rm -f "$tgz"
	fi
fi
[ -f "$src/ggml/CMakeLists.txt" ] || die "no ggml in $src (a llama.cpp tree at $GGML_COMMIT)"

if [ "$os" = Darwin ]; then origin=@loader_path; else origin='$ORIGIN'; fi
lib=$OUT/lib
mkdir -p "$lib/plugins"

# ggml: shared libraries in one directory, each finding the others beside it (macOS: the Metal shaders embedded; no BLAS or Accelerate, so that
# ggml-cpu sums as on Linux). Configured from llama.cpp's root, as llama.cpp builds it (ggml/ alone is the standalone ggml repository's
# layout, and llama.cpp's copy lacks its ggml.pc.in), with llama.cpp's own parts off; only the target ggml (and its backends) is built.
say "building ggml (CUDA takes a while)"
cmake -S "$src" -B "$OUT/ggml" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
	-DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
	-DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF \
	-DGGML_CUDA=$( [ "$CUDA" = yes ] && echo ON || echo OFF) -DGGML_VULKAN=$( [ "$VULKAN" = yes ] && echo ON || echo OFF) \
	-DGGML_METAL=$( [ "$METAL" = yes ] && echo ON || echo OFF) ${arch:+"-DCMAKE_CUDA_ARCHITECTURES=$arch"} ${nvcc:+"-DCMAKE_CUDA_COMPILER=$nvcc"} \
	$( [ "$os" = Darwin ] && echo "-DGGML_METAL_EMBED_LIBRARY=ON -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF") \
	-DCMAKE_BUILD_RPATH="$origin" -DCMAKE_INSTALL_RPATH="$origin" \
	>"$OUT/ggml-configure.log" 2>&1 || { tail -40 "$OUT/ggml-configure.log"; die "configuring ggml failed (log: $OUT/ggml-configure.log)"; }
cmake --build "$OUT/ggml" -j "$jobs" --target ggml >"$OUT/ggml-build.log" 2>&1 || { tail -40 "$OUT/ggml-build.log"; die "building ggml failed (log: $OUT/ggml-build.log)"; }
for f in "$OUT"/ggml/bin/libggml*; do cp -P "$f" "$lib/"; done   # (llama.cpp's root puts every library in bin/)

# libskein and its ggml plugin
say "building libskein and its ggml plugin"
# (-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON: the plugin is copied from this build tree, so its run path is the installed one, $ORIGIN/.., not the build directories)
cmake -S "$ROOT" -B "$OUT/skein" -DCMAKE_BUILD_TYPE=Release -DSKEIN_PLUGIN_GGML=ON -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DSKEIN_PLUGIN_PJRT=OFF -DSKEIN_PLUGIN_IREE=OFF \
	-DSKEIN_PLUGIN_ONNXRUNTIME=OFF -DSKEIN_BUILD_TESTS=OFF -DGGML_LIB_DIR="$lib" -DGGML_INCLUDE_DIR="$src/ggml/include" \
	-DSKEIN_PLUGIN_DIR="$SKEIN_PLUGIN_DIR" -DSKEIN_GGML_RPATH="$origin/.." -DSKEIN_GGML_CUDA_KERNELS=$( [ "$CUDA" = yes ] && echo ON || echo OFF) \
	-DSKEIN_SLANG=$(echo "$SLANG" | tr a-z A-Z | sed 's/^YES$/ON/;s/^NO$/OFF/') ${SKEIN_SLANG_DIR:+"-DSKEIN_SLANG_DIR=$SKEIN_SLANG_DIR"} \
	${arch:+"-DCMAKE_CUDA_ARCHITECTURES=$arch"} ${nvcc:+"-DCMAKE_CUDA_COMPILER=$nvcc"} \
	>"$OUT/skein-configure.log" 2>&1 || { tail -40 "$OUT/skein-configure.log"; die "configuring libskein failed (log: $OUT/skein-configure.log)"; }
cmake --build "$OUT/skein" -j "$jobs" --target skein skein-backend-ggml >"$OUT/skein-build.log" 2>&1 ||
	{ tail -40 "$OUT/skein-build.log"; die "building libskein failed (log: $OUT/skein-build.log)"; }
for f in "$OUT"/skein/core/libskein*; do cp -P "$f" "$lib/"; done
cp "$OUT"/skein/plugins/ggml/libskein-backend-ggml* "$lib/plugins/"
rm -rf "$lib/slang"
[ -d "$OUT/skein/core/slang" ] && cp -RL "$OUT/skein/core/slang" "$lib/slang"   # (the build tree's links, as files)
say "built $lib: $(cd "$lib" && ls | tr '\n' ' ')"
