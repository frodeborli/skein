#!/bin/sh
# usage: tools/build-iree-runtime.sh <iree source dir> <work dir> <install dir>
# Builds the IREE *runtime* (no compiler, no LLVM) from a source checkout (tested with tag v3.13.0, the version of the iree-base-compiler
# wheel) and installs ONE merged static archive plus the headers the iree plugin needs:
#   <install>/lib/libiree_runtime_all.a, <install>/include/iree/..., <install>/include/iree/compiler/embedding_api.h
# The iree plugin links the archive in (symbols hidden), so a deployed plugin needs only the GPU driver libraries, which IREE loads with dlopen.
# Needs: cmake, make, gcc, git, python3 and the submodules below. CUDA toolkit headers are only used for cuda.h at build time.
set -e
src=$1 work=$2 inst=$3
[ -d "$src/runtime" ] || { echo "usage: $0 <iree source dir> <work dir> <install dir>" >&2; exit 2; }
(cd "$src" && git submodule update --init --depth 1 third_party/vulkan_headers third_party/flatcc third_party/hip-build-deps \
	third_party/hsa-runtime-headers third_party/benchmark third_party/googletest third_party/musl third_party/spirv_cross \
	third_party/webgpu-headers third_party/tracy)
# patches (tools/iree-patches/*.patch, applied once): CUDA skips a dispatch over an empty tensor (cuLaunchKernel rejects a grid of zero blocks and the stream is lost);
# Vulkan does not prefer the host visible window of a GPU for buffers that are not mapped (a 256 MB window without resizable BAR); Vulkan keeps a pool for that window as well (an allocation that asks for device local memory the host maps has no pool otherwise: driver 580)
for pf in "$(dirname "$0")"/iree-patches/*.patch; do
	(cd "$src" && if patch -p1 --dry-run --silent < "$pf" >/dev/null 2>&1; then patch -p1 < "$pf"; fi)
done
mkdir -p "$work" "$inst/lib"
touch "$work/libdevice.dummy.bc"   # the CUDA *compiler* wants libdevice; the runtime does not
cd "$work"
cmake -G "Unix Makefiles" "$src" -DCMAKE_BUILD_TYPE=Release -DIREE_BUILD_COMPILER=OFF -DIREE_BUILD_TESTS=OFF -DIREE_BUILD_SAMPLES=OFF \
	-DIREE_BUILD_PYTHON_BINDINGS=OFF -DIREE_HAL_DRIVER_CUDA=ON -DIREE_HAL_DRIVER_VULKAN=ON -DIREE_HAL_DRIVER_HIP=ON \
	-DIREE_HAL_DRIVER_LOCAL_SYNC=ON -DIREE_HAL_DRIVER_LOCAL_TASK=ON -DIREE_TARGET_BACKEND_CUDA=OFF -DIREE_TARGET_BACKEND_ROCM=OFF \
	-DIREE_CUDA_LIBDEVICE_PATH="$work/libdevice.dummy.bc" -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON >/dev/null
make -j"$(nproc)" iree-run-module iree_runtime_unified
# every archive of the link line of iree-run-module (it links all drivers), merged
{
	echo "create $inst/lib/libiree_runtime_all.a"
	tr ' ' '\n' < tools/CMakeFiles/iree-run-module.dir/link.txt | grep '\.a$' | sort -u | while read -r a; do echo "addlib $work/tools/$a"; done
	echo "addlib $work/runtime/src/iree/runtime/libiree_runtime_unified.a"
	echo "save"; echo "end"
} | ar -M
(cd "$src/runtime/src" && find iree \( -name '*.h' -o -name '*.inc' \) | tar cf - -T -) | (mkdir -p "$inst/include" && cd "$inst/include" && tar xf -)
(cd "$work/runtime/src" && find iree \( -name '*.h' -o -name '*.inc' \) 2>/dev/null | tar cf - -T - 2>/dev/null) | (cd "$inst/include" && tar xf -) || true
mkdir -p "$inst/include/iree/compiler"
cp "$src/compiler/bindings/c/iree/compiler/embedding_api.h" "$src/compiler/bindings/c/iree/compiler/loader.h" "$inst/include/iree/compiler/" 2>/dev/null || true
cp "$src/compiler/bindings/c/iree/compiler/"*.h "$inst/include/iree/compiler/"
echo "installed $inst"
