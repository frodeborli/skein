// SPDX-License-Identifier: MIT OR Apache-2.0
/* Transparent async: Skein\set_waiter() and waiting for a libskein job through it. The job's completion is a file descriptor (an
 * eventfd on Linux, a pipe elsewhere); the waiter gets a PHP stream over a duplicate of it and returns when it is readable (in a fiber
 * it parks the fiber meanwhile). */
#include "php_skein.h"
#include "zend_exceptions.h"
#include "zend_closures.h"
#include "main/php_streams.h"
#include "skein_arginfo.h"
#include <unistd.h>
#include <fcntl.h>
#include <poll.h>
#include <sched.h>
#include <time.h>
#include <errno.h>

static php_stream *job_stream_new(int handle);

/* the async setup: the waiter ($readable, called with a stream) and the gather closure (NULL: none). The one place both are set and removed */
static void async_set(zval *readable, zval *gather)
{
	zval_ptr_dtor(&PSG(waiter));
	zval_ptr_dtor(&PSG(gather));
	ZVAL_UNDEF(&PSG(waiter));
	ZVAL_UNDEF(&PSG(gather));
	if (readable) ZVAL_COPY(&PSG(waiter), readable);
	if (readable && gather) ZVAL_COPY(&PSG(gather), gather);
}

/* Skein\setup_async(Closure $readableSuspendFn, ?Closure $gatherSuspendFn = null) (round 97) */
PHP_FUNCTION(Skein_setup_async)
{
	zend_object *r = NULL, *g = NULL;

	ZEND_PARSE_PARAMETERS_START(1, 2)
		Z_PARAM_OBJ_OF_CLASS(r, zend_ce_closure)
		Z_PARAM_OPTIONAL
		Z_PARAM_OBJ_OF_CLASS_OR_NULL(g, zend_ce_closure)
	ZEND_PARSE_PARAMETERS_END();
	zval rz, gz;
	ZVAL_OBJ(&rz, r);
	if (g) ZVAL_OBJ(&gz, g);
	async_set(&rz, g ? &gz : NULL);
}

/* Skein\reset_async() (round 97): no async setup */
PHP_FUNCTION(Skein_reset_async)
{
	ZEND_PARSE_PARAMETERS_NONE();
	async_set(NULL, NULL);
}

/* Skein\set_waiter(): deprecated since 0.1.0-beta1 (setup_async()); the deprecation is the function's flag (the stub's @deprecated) */
PHP_FUNCTION(Skein_set_waiter)
{
	zval *w = NULL;

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_ZVAL(w)
	ZEND_PARSE_PARAMETERS_END();
	if (Z_TYPE_P(w) != IS_NULL && !zend_is_callable(w, 0, NULL)) { zend_argument_type_error(1, "must be a valid callback or null"); RETURN_THROWS(); }
	async_set(Z_TYPE_P(w) == IS_NULL ? NULL : w, NULL);
}

bool ps_gather_set(void) { return Z_TYPE(PSG(gather)) != IS_UNDEF; }

bool ps_job_gather(sk_job *job)
{
	if (!sk_job_gathering(job)) return true;
	if (Z_TYPE(PSG(gather)) != IS_UNDEF) {
		void *me = EG(active_fiber) ? (void *)EG(active_fiber) : (void *)1;   /* (marked as in a waiter: a compute() inside it runs synchronously) */
		if (PSG(n_in_waiter) == PSG(cap_in_waiter)) { PSG(cap_in_waiter) = PSG(cap_in_waiter) ? 2 * PSG(cap_in_waiter) : 8; PSG(in_waiter) = erealloc(PSG(in_waiter), PSG(cap_in_waiter) * sizeof(void *)); }
		PSG(in_waiter)[PSG(n_in_waiter)++] = me;
		zval ret, fn;
		ZVAL_UNDEF(&ret);
		ZVAL_COPY(&fn, &PSG(gather));   /* (held: the closure may remove the setup) */
		call_user_function(NULL, NULL, &fn, &ret, 0, NULL);
		zval_ptr_dtor(&fn);
		for (uint32_t i = 0; i < PSG(n_in_waiter); i++) if (PSG(in_waiter)[i] == me) { PSG(in_waiter)[i] = PSG(in_waiter)[--PSG(n_in_waiter)]; break; }
		zval_ptr_dtor(&ret);
	}
	sk_job_gather_end(job);   /* (after an exception too: the calls queued meanwhile go) */
	return !EG(exception);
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
	if (Z_TYPE(PSG(waiter)) == IS_UNDEF) return NULL;
	return &PSG(waiter);
}

/* Skein\defer_runs() (round 96): runs outside a fiber whose results all stay on a device return once their work is queued there; the previous setting */
PHP_FUNCTION(Skein_defer_runs)
{
	bool on;

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_BOOL(on)
	ZEND_PARSE_PARAMETERS_END();
	bool was = PSG(defer_runs);
	PSG(defer_runs) = on;
	RETURN_BOOL(was);
}

/* Skein\ready() (round 96): returns when the device work that writes $t is done; in a fiber with a waiter, the fiber waits (the waiter gets a stream
 * that becomes readable then), so that reading a device tensor of a deferred run does not block the thread */
PHP_FUNCTION(Skein_ready)
{
	zend_object *t;
	ps_dl dl;

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_OBJ_OF_CLASS(t, buffers_get_class(BUFFERS_CE_TENSOR))
	ZEND_PARSE_PARAMETERS_END();
	if (!ps_tensor_dlpack(t, &dl) || !ps_wait_tensor(&dl.m)) RETURN_THROWS();
}

/* Skein\is_ready(): whether the device work that writes $t is done: never waits */
PHP_FUNCTION(Skein_is_ready)
{
	zend_object *t;
	ps_dl dl;
	sk_waitable w;

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_OBJ_OF_CLASS(t, buffers_get_class(BUFFERS_CE_TENSOR))
	ZEND_PARSE_PARAMETERS_END();
	if (!ps_tensor_dlpack(t, &dl)) RETURN_THROWS();
	if (sk_tensor_ready(ps_ctx(), &dl.m, &w) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	if (w.handle < 0) RETURN_TRUE;
	struct pollfd pf = { (int)w.handle, POLLIN, 0 };
	const bool done = poll(&pf, 1, 0) > 0;
	close((int)w.handle);
	RETURN_BOOL(done);
}

bool ps_wait_tensor(const DLManagedTensorVersioned *t)
{
	sk_waitable w;

	if (sk_tensor_ready(ps_ctx(), t, &w) != SK_OK) { ps_throw(); return false; }
	if (w.handle < 0) return true;
	int fd = (int)w.handle;
	zval *waiter = ps_waiter();
	if (waiter && EG(active_fiber)) {
		php_stream *s = job_stream_new(fd);
		if (s) {
			zval stream, ret;
			php_stream_to_zval(s, &stream);
			void *me = (void *)EG(active_fiber);
			if (PSG(n_in_waiter) == PSG(cap_in_waiter)) { PSG(cap_in_waiter) = PSG(cap_in_waiter) ? 2 * PSG(cap_in_waiter) : 8; PSG(in_waiter) = erealloc(PSG(in_waiter), PSG(cap_in_waiter) * sizeof(void *)); }
			PSG(in_waiter)[PSG(n_in_waiter)++] = me;
			ZVAL_UNDEF(&ret);
			call_user_function(NULL, NULL, waiter, &ret, 1, &stream);
			for (uint32_t i = 0; i < PSG(n_in_waiter); i++) if (PSG(in_waiter)[i] == me) { PSG(in_waiter)[i] = PSG(in_waiter)[--PSG(n_in_waiter)]; break; }
			zval_ptr_dtor(&ret);
			zval_ptr_dtor(&stream);
		}
	}
	struct pollfd pf = { fd, POLLIN, 0 };
	if (!EG(exception)) {
		if (waiter && EG(active_fiber)) { while (poll(&pf, 1, -1) < 0 && errno == EINTR) {} }   /* (a waiter that returned early: the work is waited for here) */
		else {   /* (no fiber: a short wait keeps this thread's core, yielding; a sleep makes the host code after it run 2.6x slower. A wait past 2 ms is a long run: blocked, not a core burned for seconds) */
			struct timespec t0, t1;
			clock_gettime(CLOCK_MONOTONIC, &t0);
			int r;
			while ((r = poll(&pf, 1, 0)) == 0 || (r < 0 && errno == EINTR)) {
				clock_gettime(CLOCK_MONOTONIC, &t1);
				if ((t1.tv_sec - t0.tv_sec) * 1000000000LL + (t1.tv_nsec - t0.tv_nsec) > 2000000LL) { while (poll(&pf, 1, -1) < 0 && errno == EINTR) {} break; }
				sched_yield();
			}
		}
	}
	close(fd);
	return !EG(exception);
}

void ps_job_rshutdown(void)
{
	PSG(defer_runs) = false;
	zval_ptr_dtor(&PSG(waiter));
	ZVAL_UNDEF(&PSG(waiter));
	zval_ptr_dtor(&PSG(gather));
	ZVAL_UNDEF(&PSG(gather));
	if (PSG(job_streams)) { zend_hash_destroy(PSG(job_streams)); FREE_HASHTABLE(PSG(job_streams)); PSG(job_streams) = NULL; }
	if (PSG(in_waiter)) efree(PSG(in_waiter));
	PSG(in_waiter) = NULL;
	PSG(n_in_waiter) = PSG(cap_in_waiter) = 0;
}

static php_stream *job_stream_new(int handle)
{
	php_stream *s;
	int d = dup(handle);
	if (d < 0) return NULL;
	fcntl(d, F_SETFD, FD_CLOEXEC);
	s = php_stream_fopen_from_fd(d, "r", NULL);
	if (!s) { close(d); return NULL; }
	php_stream_set_option(s, PHP_STREAM_OPTION_READ_BUFFER, PHP_STREAM_BUFFER_NONE, NULL);
	return s;
}

/* the job's stream into *out (a new reference); false when there is none. On Linux one per eventfd for the request (round 88: a stream made and
 * closed per call was dup, fcntl, fstat and close a row of a batched decode); a stream its waiter closed is made anew */
static bool job_stream(sk_job *job, zval *out)
{
	sk_waitable w;
	php_stream *s;

	if (sk_job_waitable(job, &w) != SK_OK) return false;
#ifdef __linux__
	if (!PSG(job_streams)) { ALLOC_HASHTABLE(PSG(job_streams)); zend_hash_init(PSG(job_streams), 16, NULL, ZVAL_PTR_DTOR, 0); }
	zval *z = zend_hash_index_find(PSG(job_streams), (zend_ulong)w.handle);
	if (z && Z_TYPE_P(z) == IS_RESOURCE && Z_RES_P(z)->type == php_file_le_stream() && Z_RES_P(z)->ptr) { ZVAL_COPY(out, z); return true; }
	if (!(s = job_stream_new((int)w.handle))) return false;
	php_stream_to_zval(s, out);
	Z_ADDREF_P(out);
	zend_hash_index_update(PSG(job_streams), (zend_ulong)w.handle, out);
	return true;
#else
	if (!(s = job_stream_new((int)w.handle))) return false;
	php_stream_to_zval(s, out);
	return true;
#endif
}

/* If the waiter throws (a cancelled fiber, a fiber destroyed while suspended) the job is cancelled and waited for, and false is returned with
 * the exception pending. */
bool ps_job_wait_with(sk_job *job, zval *waiter)
{
	zval ret, stream;
	sk_job_state state;
	bool ok = true;

	if (sk_job_poll(job, &state) != SK_OK && state == SK_JOB_RUNNING) { ps_throw(); return false; }
	if (state != SK_JOB_RUNNING) return true;   /* finished before anyone could wait */
	if (!job_stream(job, &stream)) { zend_throw_exception(zend_ce_exception, "Cannot make the stream of a job", 0); return false; }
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
