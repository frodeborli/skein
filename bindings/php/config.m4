PHP_ARG_WITH([skein],
  [for skein support (the PHP binding of libskein)],
  [AS_HELP_STRING([--with-skein=DIR],
    [Enable skein; DIR is the libskein prefix (include/skein/skein.h, lib/libskein.so), or use --with-skein-include and --with-skein-lib])],
  [no])
PHP_ARG_WITH([skein-include], [for the libskein headers], [AS_HELP_STRING([--with-skein-include=DIR], [directory of skein.h])], [no], [no])
PHP_ARG_WITH([skein-lib], [for libskein], [AS_HELP_STRING([--with-skein-lib=DIR], [directory of libskein.so])], [no], [no])

if test "$PHP_SKEIN" != "no"; then
  if test "$PHP_SKEIN_INCLUDE" != "no"; then SKEIN_INC=$PHP_SKEIN_INCLUDE; else SKEIN_INC=$PHP_SKEIN/include/skein; fi
  if test "$PHP_SKEIN_LIB" != "no"; then SKEIN_LIB=$PHP_SKEIN_LIB; else SKEIN_LIB=$PHP_SKEIN/lib; fi
  if test ! -f "$SKEIN_INC/skein.h"; then
    AC_MSG_ERROR([skein.h not found in $SKEIN_INC])
  fi
  PHP_ADD_INCLUDE($SKEIN_INC)
  dnl in the source tree, the plugin's header is next to the plugin
  if test -f "$SKEIN_INC/../../plugins/onnxruntime/skein_onnxruntime.h"; then
    PHP_ADD_INCLUDE([$SKEIN_INC/../../plugins/onnxruntime])
  fi
  if test -f "$SKEIN_INC/../../plugins/iree/skein_iree.h"; then
    PHP_ADD_INCLUDE([$SKEIN_INC/../../plugins/iree])
  fi
  PHP_ADD_LIBRARY_WITH_PATH(skein, $SKEIN_LIB, SKEIN_SHARED_LIBADD)
  PHP_SUBST(SKEIN_SHARED_LIBADD)
  AC_DEFINE(HAVE_SKEIN, 1, [ Have skein support ])
  PHP_NEW_EXTENSION(skein, skein.c expr.c fn.c graph.c tensor.c job.c context.c onnx/onnx.c onnx/parse.c iree/iree.c ggml/ggml.c, $ext_shared)
  PHP_ADD_BUILD_DIR($ext_builddir/onnx)
  PHP_ADD_BUILD_DIR($ext_builddir/iree)
  PHP_ADD_BUILD_DIR($ext_builddir/ggml)
  PHP_INSTALL_HEADERS([ext/skein], [php_skein_api.h])
fi
