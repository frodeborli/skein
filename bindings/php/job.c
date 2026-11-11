/* Transparent async: Skein\set_waiter() and waiting for a libskein job through it. The job's completion is a file descriptor (an
 * eventfd on Linux, a pipe elsewhere); the waiter gets a PHP stream over a duplicate of it and returns when it is readable (in a fiber
 * it parks the fiber meanwhile). */
#include "php_skein.h"
#include "zend_exceptions.h"
#include "main/php_streams.h"
#include "skein_arginfo.h"
#include <unistd.h>
#include <fcntl.h>

PHP_FUNCTION(Skein_set_waiter)
{
	zval *w = NULL;

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_ZVAL(w)
	ZEND_PARSE_PARAMETERS_END();
	if (Z_TYPE_P(w) != IS_NULL && !zend_is_callable(w, 0, NULL)) { zend_argument_type_error(1, "must be a valid callback or null"); RETURN_THROWS(); }
	zval_ptr_dtor(&PSG(waiter));
	if (Z_TYPE_P(w) == IS_NULL) ZVAL_UNDEF(&PSG(waiter)); else ZVAL_COPY(&PSG(waiter), w);
}

/* the waiter, or NULL when there is none or one is running already (a compute() inside a waiter stays synchronous) */
zval *ps_waiter(void)
{
	if (PSG(in_waiter)) return NULL;
	if (PSG(call_waiter)) return PSG(call_waiter);
	if (Z_TYPE(PSG(waiter)) == IS_UNDEF) return NULL;
	return &PSG(waiter);
}

void ps_job_rshutdown(void)
{
	zval_ptr_dtor(&PSG(waiter));
	ZVAL_UNDEF(&PSG(waiter));
	PSG(in_waiter) = false;
}

static php_stream *job_stream(sk_job *job)
{
	sk_waitable w;
	php_stream *s;
	int d;

	if (sk_job_waitable(job, &w) != SK_OK) return NULL;
	d = dup((int)w.handle);
	if (d < 0) return NULL;
	fcntl(d, F_SETFD, FD_CLOEXEC);
	s = php_stream_fopen_from_fd(d, "r", NULL);
	if (!s) { close(d); return NULL; }
	php_stream_set_option(s, PHP_STREAM_OPTION_READ_BUFFER, PHP_STREAM_BUFFER_NONE, NULL);
	return s;
}

/* If the waiter throws (a cancelled fiber, a fiber destroyed while suspended) the job is cancelled and waited for, and false is returned with
 * the exception pending. */
bool ps_job_wait_with(sk_job *job, zval *waiter)
{
	zval ret, stream;
	sk_job_state state;
	php_stream *s;
	bool ok = true;

	if (sk_job_poll(job, &state) != SK_OK && state == SK_JOB_RUNNING) { ps_throw(); return false; }
	if (state != SK_JOB_RUNNING) return true;   /* finished before anyone could wait */
	if (!(s = job_stream(job))) { zend_throw_exception(zend_ce_exception, "Cannot make the stream of a job", 0); return false; }
	php_stream_to_zval(s, &stream);
	while (state == SK_JOB_RUNNING) {
		PSG(in_waiter) = true;
		ZVAL_UNDEF(&ret);
		call_user_function(NULL, NULL, waiter, &ret, 1, &stream);
		PSG(in_waiter) = false;
		zval_ptr_dtor(&ret);
		if (EG(exception)) { ok = false; break; }
		if (sk_job_poll(job, &state) != SK_OK && state == SK_JOB_RUNNING) { zval_ptr_dtor(&stream); ps_throw(); return false; }
		if (state == SK_JOB_RUNNING) sk_job_wait(job, -1, &state);   /* a waiter that returned early: the work is waited for here */
	}
	zval_ptr_dtor(&stream);
	if (!ok) {
		sk_job_cancel(job);
		sk_job_wait(job, -1, &state);
	}
	return ok;
}
