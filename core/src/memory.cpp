// SPDX-License-Identifier: MIT OR Apache-2.0
/* Memory: what the process may hold of host memory, and what it may still take. The one owner of these figures (cleanup round 1): the
 * placement plans a host target against host_memory_cap(), refuses a plan whose host stages need more than host_memory_left(), and the
 * device lists (backend_devices(), sk_devices()), a project's host device and the reference backend's size check read them here.
 * And a device's room for a plan (cleanup 4, device_room()): what is free on it now, read when a plan is made, and what the device holds for its
 * backend besides the plans (temporaries, fixed part), the backend's figures. */
#include "core.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <thread>
#include <cmath>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#include <mach/mach.h>
#endif
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#ifdef __linux__
#include <sched.h>
#include <sys/syscall.h>
#endif

namespace sk {

/* (widen round 10, 11) the host memory of a host target (ggml-cpu). The plan is made against a limit that is the same on every run of one
 * program under one cap (host_memory_cap()); what the process still has (host_memory_left()) only refuses a plan whose host stages need more,
 * and never changes it. Round 10 planned against what was left (memory.current, page cache and the allocator's free memory included, and the
 * system's MemAvailable): skein-std's ProjectTest 'step 8' rows were refused inside the whole suite ("ggml-cpu 1.63 GB") and passed alone.
 * Before round 10 a host target was the machine's whole memory (64.7 GB here) while the process ran under a 40 GB limit: a training step's
 * CPU stage of 33 GB (estimated) was killed at the limit (runs/widen/r10/q-split4.out).
 *   the limit: the process's cgroup v2 limit (the smallest memory.max of its cgroup and its parents), else the machine's memory; and
 *   (compiler round 16, Linux) the memory of the nodes the process is bound to, when its memory policy binds it to fewer than the machine's
 *   (numactl --membind, set_mempolicy(MPOL_BIND), a cpuset's mems): bound_nodes_total(). A training step's CPU stage of 37 GB was accepted
 *   under a cgroup limit of 40 GiB in a process bound to a node of 32 GB, and the kernel killed it there (constraint MEMORY_POLICY);
 *   what it holds: under a cgroup limit the cgroup's memory less its file pages (the page cache of the files read, which the kernel reclaims
 *   at the limit), else the process's own (Linux: its anonymous and shared resident memory; macOS: its physical footprint), after the
 *   allocator's free memory went back (malloc_trim). Free memory elsewhere on the machine is no limit, nor others' use of it.
 * SKEIN_TEST_HOST_LEFT (bytes left), SKEIN_TEST_HOST_HELD (bytes the process holds, under the limit as found) and, Linux, SKEIN_TEST_CGROUP
 * (a directory of a cgroup's files, the only level): test hooks */
static uint64_t host_total()
{
#if defined(__APPLE__)
	uint64_t ram = 0;
	size_t len = sizeof ram;
	if (sysctlbyname("hw.memsize", &ram, &len, nullptr, 0) == 0) return ram;
#elif defined(__linux__)
	long pg = sysconf(_SC_PHYS_PAGES), sz = sysconf(_SC_PAGE_SIZE);
	if (pg > 0 && sz > 0) return (uint64_t)pg * (uint64_t)sz;
#endif
	return UINT64_MAX;
}
/* the cgroup levels with a limit: (limit, what is held there); empty without cgroup v2 or a limit */
static std::vector<std::pair<uint64_t, uint64_t>> cgroup_limits()
{
	std::vector<std::pair<uint64_t, uint64_t>> r;
#ifdef __linux__
	auto num = [](const std::string &fn, uint64_t &v) {
		FILE *m = fopen(fn.c_str(), "r");
		if (!m) return false;
		char b[64] = "";
		bool ok = fgets(b, sizeof b, m) && b[0] >= '0' && b[0] <= '9';
		if (ok) v = strtoull(b, nullptr, 10);
		fclose(m);
		return ok;
	};
	const char *fake = getenv("SKEIN_TEST_CGROUP");   /* (a test hook: a directory with memory.max, memory.current and memory.stat, the only level) */
	if (FILE *f = fake ? nullptr : fopen("/proc/self/cgroup", "r"); f || fake) {
		char line[4096] = "0::";
		while (fake || fgets(line, sizeof line, f)) {
			if (strncmp(line, "0::", 3)) continue;
			std::string path(line + 3);
			while (!path.empty() && (path.back() == '\n' || path.back() == '/')) path.pop_back();
			for (;;) {
				const std::string dir = fake ? std::string(fake) : "/sys/fs/cgroup" + path;
				uint64_t mx = 0, cur = 0, fp = 0;
				if (num(dir + "/memory.max", mx)) {
					num(dir + "/memory.current", cur);
					if (FILE *m = fopen((dir + "/memory.stat").c_str(), "r")) {   /* active_file + inactive_file (shmem is not among them) */
						char l[256];
						while (fgets(l, sizeof l, m))
							if (!strncmp(l, "active_file ", 12)) fp += strtoull(l + 12, nullptr, 10);
							else if (!strncmp(l, "inactive_file ", 14)) fp += strtoull(l + 14, nullptr, 10);
						fclose(m);
					}
					r.push_back({ mx, cur > fp ? cur - fp : 0 });
				}
				size_t k = path.rfind('/');
				if (fake || path.empty() || k == std::string::npos) break;
				path.resize(k);
			}
			if (fake) break;
		}
		if (f) fclose(f);
	}
#endif
	return r;
}
/* what the process itself holds (Linux: its anonymous and shared resident memory; macOS: its physical footprint) */
static uint64_t own_held()
{
	uint64_t held = 0;
#if defined(__APPLE__)
	task_vm_info_data_t vi;
	mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
	if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &n) == KERN_SUCCESS) held = vi.phys_footprint;
#elif defined(__linux__)
	if (FILE *f = fopen("/proc/self/status", "r")) {   /* RssAnon + RssShmem (kB) */
		char l[256];
		while (fgets(l, sizeof l, f))
			if (!strncmp(l, "RssAnon:", 8)) held += strtoull(l + 8, nullptr, 10) * 1024;
			else if (!strncmp(l, "RssShmem:", 9)) held += strtoull(l + 9, nullptr, 10) * 1024;
		fclose(f);
	}
#endif
	return held;
}
/* (compiler round 16) the memory of the nodes this thread may allocate on, when that is not every node: the nodes its cpuset allows, and of
 * these the ones its memory policy binds it to (MPOL_BIND; a preferred or interleaved policy falls back to the other nodes and is no limit).
 * UINT64_MAX: every node, not Linux, or not known. The policy is the thread's that asks first (the threads it starts inherit it) */
static uint64_t read_bound_nodes_total()
{
#ifdef __linux__
	enum { BITS = 1024, WORDS = BITS / (8 * sizeof(unsigned long)) };
	unsigned long allowed[WORDS] = {}, bound[WORDS] = {};
	int mode = 0;
	if (syscall(SYS_get_mempolicy, nullptr, allowed, (unsigned long)BITS, nullptr, 4UL /* MPOL_F_MEMS_ALLOWED */) != 0) return UINT64_MAX;
	if (syscall(SYS_get_mempolicy, &mode, bound, (unsigned long)BITS, nullptr, 0UL) == 0 && (mode & 0xff) == 2 /* MPOL_BIND */)
		for (size_t w = 0; w < WORDS; w++) allowed[w] &= bound[w];
	uint64_t sum = 0, all = 0;
	for (int n = 0; n < BITS; n++) {
		char fn[64], l[256];
		snprintf(fn, sizeof fn, "/sys/devices/system/node/node%d/meminfo", n);
		FILE *f = fopen(fn, "r");
		if (!f) { if (n > 64 && !all) break; continue; }   /* (node numbers may have gaps) */
		while (fgets(l, sizeof l, f)) {
			const char *q = strstr(l, "MemTotal:");
			if (!q) continue;
			const uint64_t b = strtoull(q + 9, nullptr, 10) * 1024;
			all += b;
			if (allowed[n / (8 * sizeof(unsigned long))] >> (n % (8 * sizeof(unsigned long))) & 1) sum += b;
			break;
		}
		fclose(f);
	}
	if (sum && sum < all) return sum;
#endif
	return UINT64_MAX;
}
static uint64_t bound_nodes_total()
{
	if (getenv("SKEIN_TEST_CGROUP")) return UINT64_MAX;   /* (that hook's directory is the only level) */
	static const uint64_t v = read_bound_nodes_total();   /* (read once, as the limit is: it walks the nodes' files, and every plan with a host stage asks) */
	return v;
}
uint64_t host_memory_cap()
{
	if (getenv("SKEIN_TEST_HOST_LEFT")) return UINT64_MAX;   /* (the test hook: only what is left) */
	auto find = [] {
		uint64_t cap = UINT64_MAX;
		for (const auto &l : cgroup_limits()) cap = std::min(cap, l.first);
		return std::min(cap != UINT64_MAX ? cap : host_total(), bound_nodes_total());
	};
	if (getenv("SKEIN_TEST_CGROUP")) return find();
	static const uint64_t cap = find();   /* (the limit of the process: read once) */
	return cap;
}
uint64_t host_memory_left(bool trim)
{
	if (const char *t = getenv("SKEIN_TEST_HOST_LEFT")) return strtoull(t, nullptr, 10);
#ifdef __GLIBC__
	if (trim) malloc_trim(0);   /* (the allocator's free memory, back before it is counted: only when the plan would be refused without it, as it walks the
	                             * heap: done for every plan with a host stage, grad_fd.phpt's thousands of small runs took 128 s instead of 24) */
#else
	(void)trim;
#endif
	const char *held_t = getenv("SKEIN_TEST_HOST_HELD");
	auto lims = cgroup_limits();
	const uint64_t nodes = bound_nodes_total();   /* (the nodes the process is bound to hold its own memory, whatever its cgroup holds) */
	if (nodes != UINT64_MAX) lims.push_back({ nodes, own_held() });
	if (!lims.empty()) {
		uint64_t left = UINT64_MAX;
		for (const auto &l : lims) {
			const uint64_t held = held_t ? strtoull(held_t, nullptr, 10) : l.second;
			left = std::min(left, l.first > held ? l.first - held : 0);
		}
		return left;
	}
	const uint64_t total = host_total();
	if (total == UINT64_MAX) return UINT64_MAX;
	const uint64_t held = held_t ? strtoull(held_t, nullptr, 10) : own_held();
	return total > held ? total - held : 0;
}


/* the memory of the host as a device has it: the process's limit (host_memory_cap()), else the machine's (under the test hook
 * SKEIN_TEST_HOST_LEFT, which has no limit); 0: not known */
uint64_t host_memory_total()
{
	const uint64_t cap = host_memory_cap(), t = cap != UINT64_MAX ? cap : host_total();
	return t == UINT64_MAX ? 0 : t;
}

uint64_t host_memory_machine() { const uint64_t t = host_total(); return t == UINT64_MAX ? 0 : t; }

/* (archs round 10) sk_host_api.host_memory_left */
uint64_t host_memory_left_api(void) { return host_memory_left(false); }

/* (cleanup fix, the compiler agent's report) the threads a computation on the host takes: the physical cores among the processors the process
 * may run on (its affinity: numactl, taskset, a container's cpuset), at most what its cgroup's CPU quota gives (cpu.max). Measured on a
 * 2 x 14-core machine with two hardware threads a core, the process bound to one node (28 processors, 14 cores, a few busy): ggml-cpu at 14
 * threads 0.47 ms a tiny model's pass and 37 ms a 1024-wide one, at 28 threads 41 ms and 71 ms (its threads wait for each other at every
 * operation: a thread on a busy processor holds them all), 4 threads on 2 processors 1.4 ms against 0.48. Before, every host computation took
 * half the machine's hardware threads (std::thread::hardware_concurrency() / 2) whatever the affinity: 28 threads under numactl, a pass of a
 * tiny model 1.1 s instead of 1-2 ms. One reader: sk_host_api.host_threads, the ggml plugin's default, the core's own threads */
uint32_t host_threads()
{
	static const uint32_t n = [] {
		uint32_t cpus = 0, cores = 0;
#ifdef __linux__
		cpu_set_t set;
		CPU_ZERO(&set);
		if (sched_getaffinity(0, sizeof set, &set) == 0) {
			std::vector<std::string> seen;   /* (a core: the processors that share it, topology/thread_siblings_list) */
			for (int c = 0; c < CPU_SETSIZE; c++) {
				if (!CPU_ISSET(c, &set)) continue;
				cpus++;
				char path[96], buf[128] = "";
				snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
				FILE *f = fopen(path, "r");
				if (f) { if (!fgets(buf, sizeof buf, f)) buf[0] = 0; fclose(f); }
				std::string key = buf[0] ? std::string(buf) : std::to_string(c);
				if (std::find(seen.begin(), seen.end(), key) == seen.end()) seen.push_back(key);
			}
			cores = (uint32_t)seen.size();
		}
		{   /* cgroup v2: cpu.max of the process's group and of each group above it ("max" or "<quota> <period>") */
			FILE *f = fopen("/proc/self/cgroup", "r");
			char line[512];
			std::string rel;
			while (f && fgets(line, sizeof line, f)) if (!strncmp(line, "0::", 3)) { rel = line + 3; while (!rel.empty() && (rel.back() == '\n' || rel.back() == '\r')) rel.pop_back(); }
			if (f) fclose(f);
			for (std::string g = rel == "/" ? "" : rel; !rel.empty();) {   /* (the group, then each group above it, the root last) */
				FILE *q = fopen(("/sys/fs/cgroup" + g + "/cpu.max").c_str(), "r");
				char a[64] = "", b[64] = "";
				if (q) { if (fscanf(q, "%63s %63s", a, b) == 2 && strcmp(a, "max") && atof(b) > 0) { const uint32_t c = (uint32_t)std::max(1.0, std::ceil(atof(a) / atof(b))); if (!cores || c < cores) cores = c; } fclose(q); }
				if (g.empty()) break;
				const size_t k = g.find_last_of('/');
				g = k == std::string::npos || k == 0 ? std::string() : g.substr(0, k);
			}
		}
#elif defined(__APPLE__)
		int v = 0; size_t sz = sizeof v;
		if (sysctlbyname("hw.physicalcpu", &v, &sz, nullptr, 0) == 0 && v > 0) cores = (uint32_t)v;
#endif
		if (!cores) cores = cpus ? cpus : std::max(1u, std::thread::hardware_concurrency());
		return std::max<uint32_t>(1, cores);
	}();
	return n;
}
uint32_t host_threads_api(void) { return host_threads(); }

/* (cleanup 4) device's memory as its backend has it now: free (0: not known: a backend without sk_backend.device_memory, a device of host memory;
 * not read unless free_now: a driver call, made only for a run's plan), its temporaries and fixed part (0 where the backend cannot
 * say: the first run measures them). One reader, asked before each plan */
DeviceRoom device_room(const BackendRec *be, const char *device, bool free_now)
{
	DeviceRoom r;
	uint64_t fr = 0, te = SK_MEMORY_UNKNOWN, fx = SK_MEMORY_UNKNOWN;
	if (!be || !device || be->b.struct_size < offsetof(sk_backend, device_memory) + sizeof be->b.device_memory || !be->b.device_memory) return r;
	if (be->b.device_memory(be->b.state, device, free_now ? &fr : nullptr, &te, &fx) != SK_OK) { clear_error(); return r; }
	r.free_now = fr;
	r.temporaries = te == SK_MEMORY_UNKNOWN ? 0 : te;
	r.fixed = fx == SK_MEMORY_UNKNOWN ? 0 : fx;
	return r;
}

} // namespace sk
