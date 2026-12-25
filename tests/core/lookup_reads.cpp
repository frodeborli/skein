// SPDX-License-Identifier: MIT OR Apache-2.0
/* (cleanup round 1, runs/prof35) a lookup-only table read where it is mapped (core/src/mapped.h advise_random(), prefetch_rows(): the lookup front's
 * gather_rows): rows of 72 bytes looked up at random in a file not in the page cache read about a page each, not the readahead around every fault.
 * Regression: Qwen4-35B-A3B's 11.5 GB n-gram table read about 90 KB a row on a new prompt (550-780 ms of a 512-token chunk's lookups). Measured as the
 * bytes this process read from the disk (/proc/self/io read_bytes) a row; skipped (exit 77) where the page cache cannot be dropped for the file */
#include "mapped.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>

static uint64_t read_bytes()
{
	FILE *f = fopen("/proc/self/io", "r");
	if (!f) return 0;
	char line[128];
	uint64_t v = 0;
	while (fgets(line, sizeof line, f)) if (!strncmp(line, "read_bytes:", 11)) v = strtoull(line + 11, nullptr, 10);
	fclose(f);
	return v;
}

int main()
{
	const size_t row = 72, rows = (size_t)1 << 20;   /* (72 MiB) */
	const char *dir = getenv("TMPDIR") ? getenv("TMPDIR") : "/var/tmp";
	std::string path = std::string(dir) + "/skein-lookup-reads-" + std::to_string(getpid());
	{
		FILE *f = fopen(path.c_str(), "wb");
		if (!f) { perror(path.c_str()); return 2; }
		std::vector<uint8_t> buf(row * 4096);
		for (size_t i = 0; i < rows; i += 4096) { for (size_t k = 0; k < buf.size(); k++) buf[k] = (uint8_t)(i + k); fwrite(buf.data(), 1, buf.size(), f); }
		fflush(f); fdatasync(fileno(f));
		posix_fadvise(fileno(f), 0, 0, POSIX_FADV_DONTNEED);
		fclose(f);
	}
	int status = 0;
	std::mt19937_64 rng(7);
	std::vector<int64_t> ids(2000);
	for (int64_t &i : ids) i = (int64_t)(rng() % rows);
	for (int pass = 0; pass < 2; pass++) {   /* (0: as mapped, the kernel's readahead; 1: as the lookup front reads it) */
		int fd = open(path.c_str(), O_RDONLY);
		posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
		void *p = mmap(nullptr, row * rows, PROT_READ, MAP_PRIVATE, fd, 0);
		close(fd);
		if (p == MAP_FAILED) { perror("mmap"); unlink(path.c_str()); return 2; }
		const uint8_t *base = (const uint8_t *)p;
		uint64_t r0 = read_bytes(), sum = 0;
		if (pass) { sk::advise_random(base, row * rows); sk::prefetch_rows(base, row, ids.data(), (int64_t)ids.size()); }
		for (int64_t i : ids) for (size_t k = 0; k < row; k++) sum += base[(size_t)i * row + k];
		double per = (double)(read_bytes() - r0) / (double)ids.size();
		printf("%s: %.1f KB read a row (%llu)\n", pass ? "advised and prefetched" : "as mapped", per / 1024, (unsigned long long)sum % 7);
		munmap(p, row * rows);
		if (pass == 0 && per < 8192) { printf("lookup_reads: skipped (the file stayed in the page cache, or reads are not counted)\n"); status = 77; break; }
		if (pass == 1 && per > 12288) { fprintf(stderr, "FAIL: %.1f KB read a row of 72 bytes (at most 12 KB: a page and its neighbour)\n", per / 1024); status = 1; }
	}
	unlink(path.c_str());
	if (!status) printf("lookup_reads: ok\n");
	return status;
}
