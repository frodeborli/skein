# Installing Skein for PHP

Skein for PHP is three packages:

| package | what | how |
|---|---|---|
| `frodeborli/ext-buffers` (0.2.0-beta2 or later) | the PHP extension `buffers`: `Buffers\Tensor`, `Buffers\DType`, devices | `pie install` |
| `skein/ext-skein` | the PHP extension `skein`: libskein and its ggml plugin (CUDA, Vulkan, Metal, CPU) | `pie install`, from source |
| `skein/std` | the PHP library: models, tokenizers, the Generator, training | `composer require` |

PHP 8.3 or later, on Linux (x86_64, arm64) or macOS on Apple Silicon. Windows is not supported.

## Linux

**1. Build tools, PHP and its headers, Composer.** Debian and Ubuntu (24.04 here; any release with PHP 8.3 or later):

```sh
apt-get install -y build-essential cmake curl unzip git pkg-config php8.3-cli php8.3-dev php8.3-mbstring php8.3-intl composer
```

**2. A GPU toolkit, if you have the GPU.** PIE builds ggml's backends for the toolkits it finds:

- **NVIDIA, CUDA**: the CUDA toolkit 12 (`nvcc`): NVIDIA's packages (`cuda-toolkit-12-8`), or a `nvidia/cuda:*-devel` container image.
  Without a GPU visible at build time, pass the architectures to build for: `--with-skein-cuda-architectures="86;89"`.
- **Any GPU, Vulkan**: `apt-get install -y libvulkan-dev glslc spirv-headers`, plus the GPU's Vulkan driver (NVIDIA's driver brings its own; Mesa:
  `mesa-vulkan-drivers`).
- **CPU only**: nothing more.

**3. PIE** ([php/pie](https://github.com/php/pie), 1.6.0 or later):

```sh
curl -fsSL -o /usr/local/bin/pie https://github.com/php/pie/releases/download/1.6.0/pie.phar && chmod +x /usr/local/bin/pie
```

**4. The extensions.** ext-buffers first: ext-skein requires it, and PIE does not install a required extension by itself.

```sh
pie install frodeborli/ext-buffers
pie install skein/ext-skein
php --ri skein
```

`pie install skein/ext-skein` downloads ggml (llama.cpp at the commit the plugin is tested with, 36 MB, checked by its sha256) and builds
it, libskein and the plugin. With CUDA most of the time is ggml's CUDA kernels, once per architecture: the whole CUDA install test below
(both extensions, one architecture, 56 threads) took 5.5 minutes; without a GPU visible, the default list of six architectures takes
longer. The libraries go to `<extension_dir>/skein/`, beside `skein.so`. Options (`pie install skein/ext-skein --enable-skein-vulkan ...`):

| option | |
|---|---|
| `--enable-skein-cuda`, `--enable-skein-vulkan`, `--enable-skein-metal` | the backend is required: the build fails, saying what to install, when its toolkit is missing |
| `--disable-skein-cuda`, `--disable-skein-vulkan`, `--disable-skein-metal` | leave it out |
| `--with-skein-cuda-architectures=LIST` | CMake's CUDA architectures (default: the GPUs of the machine) |
| `--with-skein-ggml-source=DIR` | ggml from a local llama.cpp tree at the pinned commit (no download) |
| `--disable-skein-slang` | do not bundle Slang (below) |
| `--with-skein-slang-dir=DIR` | Slang from a release you unpacked yourself (no download) |

**Slang (generated kernels).** With CUDA, the extension bundles [Slang](https://github.com/shader-slang/slang), the compiler that turns the
kernels Skein generates (fused element-wise and row-wise operations) into code for the GPU. The build downloads a pinned release (2026.23.1, 30 MB,
checked by its sha256: `core/slang.cmake`) and installs its compiler library, `libslang-compiler.so` (36 MB), with Slang's licences
(Apache-2.0 with the LLVM exception, and its third-party notices) in `<extension_dir>/skein/slang/`, where libskein looks first.
Nothing is downloaded when the extension runs. Compiling for the GPU also needs NVRTC at run time: `libnvrtc`, part of the CUDA toolkit
that the build needs anyway. Slang is bundled where the CUDA kernels are built (`--disable-skein-cuda` leaves it out with them);
`--disable-skein-slang` leaves it out otherwise. Without it, or where it does not load, the graph runs as it did before generated kernels
(ggml's own operations) and `Skein\Project::default()->explain()` says that generated kernels are off and why. A build machine without
network: download `slang-2026.23.1-linux-x86_64-glibc-2.27.tar.gz` (Linux on arm64: `...-linux-aarch64-glibc-2.28.tar.gz`) from the
[release](https://github.com/shader-slang/slang/releases/tag/v2026.23.1) elsewhere, unpack it, and install with
`--with-skein-slang-dir=<the unpacked directory>`. `SKEIN_SLANG_LIB=/path/libslang-compiler.so` makes a run use another Slang (a version
newer than the one built against may not load; the error says so). Slang's licence is in `slang/LICENSE`; Skein itself is MIT OR Apache-2.0.

**Generated kernels on Vulkan (opt in: `SKEIN_VULKAN_KERNELS=1`).** Where the ggml build has ggml-vulkan, the plugin can run the generated kernels on it (SPIR-V from the same
bundled Slang; nothing else to install). They are off by default: each kernel splits ggml-vulkan's graph (it has no hook to record a plugin's operation in its own
command buffer), which made a qwen3-0.6b decode of 4 sequences 475 -> 165 tokens/s, so fused groups there run as their operations unless the variable is set
(`explain()` says so). It reads ggml-vulkan's private structures, so it is built with the headers of the ggml-vulkan it runs on:
`vulkan/vulkan.hpp` and `spirv/unified1/spirv.hpp` (`SKEIN_VULKAN_INCLUDE_DIR`, or `VULKAN_SDK`) and `ggml-vulkan-shaders.hpp`, which ggml's build
generates (found in its build tree; `SKEIN_GGML_VULKAN_SHADERS_DIR`). Without them the plugin is built without these kernels
(`-DSKEIN_GGML_VULKAN_KERNELS=OFF` leaves them out) and the graph runs ggml's own operations. A device runs a kernel only if it reports what the
kernel needs (buffer device addresses, Float32 infinity and NaN preserved, subgroups of 32 with shuffles for the row reductions, the group's threads and
shared memory, push constants); `explain()` says why a kernel runs as its operations.

By default each backend is built when its toolkit is found. The build stops with an error, rather than silently building for the CPU only,
when the machine has an NVIDIA GPU but neither the CUDA toolkit nor the Vulkan SDK. `pie install -v` shows the build's output, and the logs
are in the build directory PIE prints (`native/*.log`).

PIE remembers each package it was asked for, also one whose build failed (in `~/.pie/php<version>_<hash>/pie.json`), and resolves
them all on every `pie install` for that PHP. After a failed `pie install skein/ext-skein`, fix the cause and install it again; a `pie install`
of another package fails to resolve until then, or until its line is removed from that pie.json.

**5. The library and a first run:**

```sh
composer require skein/std
php -d memory_limit=-1 -r 'require "vendor/autoload.php"; print_r(Skein\backends());'
```

Graphs run on the best device found (the first GPU, else ggml's CPU device); `php -r 'require "vendor/autoload.php";
echo Skein\Project::default()->explain();'` says which. The programs in [AGENTS.md](../AGENTS.md) are the next step.

## macOS (Apple Silicon)

```sh
xcode-select --install                                   # the compilers
brew install cmake autoconf automake libtool php composer
curl -fsSL -o /opt/homebrew/bin/pie https://github.com/php/pie/releases/download/1.6.0/pie.phar && chmod +x /opt/homebrew/bin/pie
pie install frodeborli/ext-buffers
pie install skein/ext-skein                              # Metal and the CPU
composer require skein/std
```

## Prebuilt binaries

There are none yet. PIE builds from source. Its `pre-packaged-binary` download method (per PHP version, OS, architecture, libc and
thread safety) would suit the CPU and Metal builds. A CUDA binary would also have to match the user's driver and the CUDA runtime it links,
or bundle the runtime: a release decision, not made.

## From a checkout

To build everything from a clone (the tests, other PHP installations, ASan): README-PHP.md, Install (`tools/build.sh`).

## Verified

`tools/release/install-test/` runs the commands above for 0.1.0-beta1 (2026-11-24): ext-buffers 0.2.0-beta1 from Packagist,
ext-skein and skein/std from the release tree through path repositories (`pie repository:add path <tree>`, then
`pie install 'skein/ext-skein:*@dev'`; Composer: a `path` repository), otherwise the same. Each run ends with Qwen3.5-0.8B generating 24
tokens, and all three give the same ids.

| where | how | result |
|---|---|---|
| clean container `nvidia/cuda:12.8.0-devel-ubuntu24.04`, PHP 8.3.6, an RTX 3090 | `run.sh cuda <work dir>` | `devices: ggml-cuda:0, ggml-cpu:0`, `ggml-cuda:0: 24 tokens in 0.72 s` |
| clean container `ubuntu:24.04` (`libvulkan-dev glslc libvulkan1 spirv-headers`, no CUDA), `--enable-skein-vulkan` | `run.sh vulkan <work dir>` | `devices: ggml-vulkan:0, ggml-cpu:0`, `ggml-vulkan:0: 24 tokens in 6.48 s` (shaders compiled on first use) |
| macOS 27.0.1 on an Apple M4, Homebrew, PHP 8.3.37 | `mac.sh <work dir> <tree> <model>` | `devices: ggml-metal:0, ggml-cpu:0`, `ggml-metal:0: 24 tokens in 2.80 s` |

The tokens: `<think>\n\n</think>\n\nThe capital of Norway is Oslo.<|im_end|>...` (ids `248068,271,248069,271,760,6511,314,30466,369,55918,13,...`).

What the runs do not show:
- In the Vulkan run, the container builds and installs, and the host runs what it installed with the host's PHP 8.3 (same Ubuntu 24.04, glibc and
  PHP API; `LD_LIBRARY_PATH` to the installed `skein/`, the plugin directory through `SKEIN_PLUGIN_PATH`). NVIDIA's Vulkan driver does not start
  inside a container on the test machine (its ICD gives no `vkCreateInstance`, with the driver's libraries, the ICD file and
  `/dev/nvidia-modeset` present), so the GPU was not reachable from inside.
- On the Mac, PIE and Composer run under Homebrew's PHP and install into a private PHP 8.3.37 (`--with-php-config`), so as not to change the
  machine's own PHP. Composer is told to ignore the platform requirements `ext-skein` and `ext-buffers`, which Homebrew's PHP does not load.
- AMD and Intel GPUs (Vulkan) and Linux on arm64 were not tested.
