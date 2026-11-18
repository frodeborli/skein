dnl SPDX-License-Identifier: MIT OR Apache-2.0
PHP_ARG_ENABLE([skein-test], [whether to enable the php-skein test extension], [AS_HELP_STRING([--enable-skein-test], [the test backend of php-skein])], [no])
if test "$PHP_SKEIN_TEST" != "no"; then
  PHP_ADD_LIBRARY(skein, 1, SKEIN_TEST_SHARED_LIBADD)
  PHP_SUBST(SKEIN_TEST_SHARED_LIBADD)
  PHP_NEW_EXTENSION(skein_test, skein_test.c, $ext_shared)
fi
