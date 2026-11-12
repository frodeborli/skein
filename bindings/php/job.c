/* Transparent async: Skein\set_waiter() and waiting for a libskein job through it. The job's completion is a file descriptor (an
 * eventfd on Linux, a pipe elsewhere); the waiter gets a PHP stream over a duplicate of it and returns when it is readable (in a fiber
 * it parks the fiber meanwhile). */
#include "php_skein.h"
#include "zend_exceptions.h"
#include "main/php_streams.h"
#include "skein_arginfo.h"
#include <unistd.h>
#include <fcntl.h>
#include <poll.h>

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

/* Skein\waiter(): the waiter a compute() would call here (null: none, or inside a waiter), for code that waits for its own events the same way */
PHP_FUNCTION(Skein_waiter)
{
	ZEND_PARSE_PARAMETERS_NONE();
	zval *w = ps_waiter();
	if (w) RETURN_COPY(w);
	RETURN_NULL();
}

/* the waiter, or NULL when there is none or one is running already (a compute() inside a waiter stays synchronous) */
zval *ps_waiter(void)
{
	void *me = EG(active_fiber) ? (void *)EG(active_fiber) : (void *)1;
	for (uint32_t i = 0; i < PSG(n_in_waiter); i++) if (PSG(in_waiter)[i] == me) return NULL;
	if (PSG(call_waiter)) return PSG(call_waiter);
	if (Z_TYPE(PSG(waiter)) == IS_UNDEF) return NULL;
	return &PSG(waiter);
}

void ps_job_rshutdown(void)
{
	zval_ptr_dtor(&PSG(waiter));
	ZVAL_UNDEF(&PSG(waiter));
	if (PSG(in_waiter)) efree(PSG(in_waiter));
	PSG(in_waiter) = NULL;
	PSG(n_in_waiter) = PSG(cap_in_waiter) = 0;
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
		void *me = EG(active_fiber) ? (void *)EG(active_fiber) : (void *)1;
		if (PSG(n_in_waiter) == PSG(cap_in_waiter)) { PSG(cap_in_waiter) = PSG(cap_in_waiter) ? 2 * PSG(cap_in_waiter) : 8; PSG(in_waiter) = erealloc(PSG(in_waiter), PSG(cap_in_waiter) * sizeof(void *)); }
		PSG(in_waiter)[PSG(n_in_waiter)++] = me;
		ZVAL_UNDEF(&ret);
		call_user_function(NULL, NULL, waiter, &ret, 1, &stream);
		for (uint32_t i = 0; i < PSG(n_in_waiter); i++) if (PSG(in_waiter)[i] == me) { PSG(in_waiter)[i] = PSG(in_waiter)[--PSG(n_in_waiter)]; break; }
		zval_ptr_dtor(&ret);
		if (EG(exception)) { ok = false; break; }
		/* readable: the job wants attention. That is its end, or (a call waiting for a coalesced run) its turn to start the next run: the waiter
		 * is called again. A waiter that returned while nothing was readable returned early: the work is waited for here */
		sk_waitable w;
		struct pollfd pf = { -1, POLLIN, 0 };
		bool readable = sk_job_waitable(job, &w) == SK_OK && (pf.fd = (int)w.handle, poll(&pf, 1, 0) > 0);
		if (sk_job_poll(job, &state) != SK_OK && state == SK_JOB_RUNNING) { zval_ptr_dtor(&stream); ps_throw(); return false; }
		if (state == SK_JOB_RUNNING && !readable) sk_job_wait(job, -1, &state);
	}
	zval_ptr_dtor(&stream);
	if (!ok) {
		sk_job_cancel(job);
		sk_job_wait(job, -1, &state);
	}
	return ok;
}
