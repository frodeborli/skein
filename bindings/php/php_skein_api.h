// SPDX-License-Identifier: MIT OR Apache-2.0
/* php-skein C API for other PHP extensions (include <ext/skein/php_skein_api.h>): the libskein context of the request's thread and the
 * mapping between PHP values and libskein expressions. Check PHP_SKEIN_API_VERSION against php_skein_api_version() at MINIT. */
#ifndef PHP_SKEIN_API_H
#define PHP_SKEIN_API_H

#include "php.h"
#include "skein.h"

#define PHP_SKEIN_API_VERSION 1

#if defined(__GNUC__)
# define PHP_SKEIN_API __attribute__((visibility("default")))
#else
# define PHP_SKEIN_API
#endif

PHP_SKEIN_API int php_skein_api_version(void);
PHP_SKEIN_API sk_context *php_skein_context(void);
/* a Tensor or Expression as an expression (a new reference); false after throwing */
PHP_SKEIN_API bool php_skein_expr_from_zval(zval *value, sk_expr **out);
/* the PHP value of an expression (the same Expression object for the same node while it lives; a captured tensor gives its Tensor) */
PHP_SKEIN_API void php_skein_expr_to_zval(sk_expr *e, zval *rv);
/* throws the error of the last failed libskein call as the matching PHP exception */
PHP_SKEIN_API void php_skein_throw(void);

#endif
