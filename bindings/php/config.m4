dnl SPDX-License-Identifier: MIT OR Apache-2.0
dnl Two ways to build:
dnl  - against a libskein built already: --with-skein=DIR (its prefix: include/skein/skein.h, lib/libskein), or --with-skein-include and
dnl    --with-skein-lib (tools/build.sh);
dnl  - from source (PIE: pie install skein/ext-skein runs ./configure without arguments): libskein, ggml and libskein's ggml plugin are built
dnl    here (tools/pie/native.sh, CMake) with the GPU backends whose toolkits are installed, and `make install` puts them in
dnl    <extension_dir>/skein/ beside the extension (Makefile.frag).
PHP_ARG_WITH([skein],
  [for skein support (the PHP binding of libskein)],
  [AS_HELP_STRING([--with-skein=DIR],
    [Enable skein; DIR is the prefix of a libskein built already (include/skein/skein.h, lib/libskein.so), or use --with-skein-include and --with-skein-lib; without DIR libskein and its ggml plugin are built from this source tree])],
  [no])
PHP_ARG_WITH([skein-include], [for the libskein headers], [AS_HELP_STRING([--with-skein-include=DIR], [directory of skein.h])], [no], [no])
PHP_ARG_WITH([skein-lib], [for libskein], [AS_HELP_STRING([--with-skein-lib=DIR], [directory of libskein.so])], [no], [no])
PHP_ARG_ENABLE([skein-cuda], [whether to build the CUDA backend],
  [AS_HELP_STRING([--enable-skein-cuda], [From source: CUDA (ggml-cuda) is required; --disable-skein-cuda leaves it out (default: when nvcc is found)])], [auto], [no])
PHP_ARG_ENABLE([skein-vulkan], [whether to build the Vulkan backend],
  [AS_HELP_STRING([--enable-skein-vulkan], [From source: Vulkan (ggml-vulkan) is required; --disable-skein-vulkan leaves it out (default: when the Vulkan headers and glslc are found)])], [auto], [no])
PHP_ARG_ENABLE([skein-metal], [whether to build the Metal backend],
  [AS_HELP_STRING([--enable-skein-metal], [From source: Metal (ggml-metal) is required; --disable-skein-metal leaves it out (default: on macOS)])], [auto], [no])
PHP_ARG_ENABLE([skein-slang], [whether to bundle Slang (generated kernels)],
  [AS_HELP_STRING([--enable-skein-slang], [From source: bundle Slang (a pinned release, 36 MB, downloaded; generated kernels need it); --disable-skein-slang leaves it out (default: bundled where the CUDA kernels are built)])], [auto], [no])
PHP_ARG_WITH([skein-slang-dir], [for a Slang release],
  [AS_HELP_STRING([--with-skein-slang-dir=DIR], [From source: Slang from this unpacked release (include/slang.h, lib/libslang-compiler.so) instead of the download (a build machine without network)])], [no], [no])
PHP_ARG_WITH([skein-cuda-architectures], [for the CUDA architectures],
  [AS_HELP_STRING([--with-skein-cuda-architectures=LIST], [From source: CMake's CUDA architectures, e.g. "86;89" (default: the GPUs of this machine)])], [no], [no])
PHP_ARG_WITH([skein-ggml-source], [for a local llama.cpp tree],
  [AS_HELP_STRING([--with-skein-ggml-source=DIR], [From source: ggml from this llama.cpp tree (at the commit tools/pie/native.sh names) instead of downloading it])], [no], [no])

if test "$PHP_SKEIN" != "no"; then
  if test "$PHP_SKEIN_INCLUDE" != "no" || test "$PHP_SKEIN_LIB" != "no" || test "$PHP_SKEIN" != "yes"; then
    dnl a libskein built already
    if test "$PHP_SKEIN_INCLUDE" != "no"; then SKEIN_INC=$PHP_SKEIN_INCLUDE; else SKEIN_INC=$PHP_SKEIN/include/skein; fi
    if test "$PHP_SKEIN_LIB" != "no"; then SKEIN_LIB=$PHP_SKEIN_LIB; else SKEIN_LIB=$PHP_SKEIN/lib; fi
    if test ! -f "$SKEIN_INC/skein.h"; then
      AC_MSG_ERROR([skein.h not found in $SKEIN_INC])
    fi
    PHP_ADD_INCLUDE($SKEIN_INC)
    PHP_ADD_LIBRARY_WITH_PATH(skein, $SKEIN_LIB, SKEIN_SHARED_LIBADD)
  else
    dnl from source: the native libraries into $abs_builddir/native/lib, installed to <extension_dir>/skein
    SKEIN_ROOT=`cd "$abs_srcdir/../.." && pwd`
    test -f "$SKEIN_ROOT/core/include/skein.h" || AC_MSG_ERROR([no libskein source tree at $SKEIN_ROOT (core/include/skein.h)])
    SKEIN_PHP_INCDIR=`$PHP_CONFIG --include-dir`
    if test ! -f "$SKEIN_PHP_INCDIR/ext/buffers/php_buffers_api.h"; then
      AC_MSG_ERROR([ext-buffers is not installed for this PHP ($SKEIN_PHP_INCDIR/ext/buffers/php_buffers_api.h is missing): install it first, pie install frodeborli/ext-buffers])
    fi
    SKEIN_EXTDIR=`$PHP_CONFIG --extension-dir`
    SKEIN_NATIVE=$abs_builddir/native
    AC_MSG_NOTICE([building libskein, ggml and the ggml plugin (tools/pie/native.sh; logs in $SKEIN_NATIVE)])
    skein_arch=; test "$PHP_SKEIN_CUDA_ARCHITECTURES" != "no" && skein_arch=$PHP_SKEIN_CUDA_ARCHITECTURES
    skein_src=; test "$PHP_SKEIN_GGML_SOURCE" != "no" && skein_src=$PHP_SKEIN_GGML_SOURCE
    skein_slang_dir=; test "$PHP_SKEIN_SLANG_DIR" != "no" && skein_slang_dir=`cd "$PHP_SKEIN_SLANG_DIR" && pwd`
    ROOT="$SKEIN_ROOT" OUT="$SKEIN_NATIVE" SKEIN_PLUGIN_DIR="$SKEIN_EXTDIR/skein/plugins" \
      SKEIN_CUDA="$PHP_SKEIN_CUDA" SKEIN_VULKAN="$PHP_SKEIN_VULKAN" SKEIN_METAL="$PHP_SKEIN_METAL" \
      SKEIN_CUDA_ARCHITECTURES="$skein_arch" SKEIN_GGML_SOURCE="$skein_src" SKEIN_SLANG="$PHP_SKEIN_SLANG" SKEIN_SLANG_DIR="$skein_slang_dir" \
      sh "$SKEIN_ROOT/tools/pie/native.sh" || AC_MSG_ERROR([building libskein failed (the lines above say why)])
    PHP_ADD_INCLUDE($SKEIN_ROOT/core/include)
    dnl (linked against the build's libskein, found when loaded beside it: make install puts libskein in <extension_dir>/skein/, so the module's run path is
    dnl $ORIGIN/skein, never the build directory or the extension directory's absolute path. PHP_ADD_LIBRARY_WITH_PATH would add the build directory
    dnl to the run path; the build tree's own module finds libskein through modules/skein, a link made by Makefile.frag)
    case $host_os in darwin*) skein_origin='@loader_path' ;; *) skein_origin='$$ORIGIN' ;; esac
    SKEIN_SHARED_LIBADD="-L$SKEIN_NATIVE/lib -lskein -Wl,-rpath,'$skein_origin/skein' $SKEIN_SHARED_LIBADD"
    PHP_SUBST(SKEIN_NATIVE)
    PHP_ADD_MAKEFILE_FRAGMENT($abs_srcdir/Makefile.frag)
  fi
  PHP_SUBST(SKEIN_SHARED_LIBADD)
  AC_DEFINE(HAVE_SKEIN, 1, [ Have skein support ])
  PHP_NEW_EXTENSION(skein, skein.c expr.c fn.c graph.c tensor.c job.c project.c onnx/onnx.c onnx/parse.c lang/lang.c ggml/ggml.c, $ext_shared)
  PHP_ADD_BUILD_DIR($ext_builddir/onnx)
  PHP_ADD_BUILD_DIR($ext_builddir/lang)
  PHP_ADD_BUILD_DIR($ext_builddir/ggml)
  PHP_INSTALL_HEADERS([ext/skein], [php_skein_api.h])
fi
