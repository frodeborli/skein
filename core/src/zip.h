// SPDX-License-Identifier: MIT OR Apache-2.0
/* ZIP archives and DEFLATE (RFC 1951) for .npz files, without zlib: inflate, a deflate encoder (LZ77 with dynamic Huffman blocks), CRC-32,
 * the central directory (ZIP64 included) and a writer. */
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace sk {
namespace zip {

uint32_t crc32(uint32_t crc, const uint8_t *p, size_t n);
/* raw DEFLATE data into exactly outlen bytes; false with err on malformed or short data */
bool inflate(const uint8_t *in, size_t inlen, uint8_t *out, size_t outlen, std::string &err);
/* raw DEFLATE data of n bytes (level: 0 stored blocks only, else LZ77 with hash chains of that many probes) */
std::vector<uint8_t> deflate(const uint8_t *in, size_t n, int level = 16);

struct Entry {
	std::string name;
	uint16_t method = 0;         /* 0 stored, 8 deflated */
	uint64_t csize = 0, usize = 0;
	uint64_t data_off = 0;       /* the offset of the (compressed) data in the archive */
	uint32_t crc = 0;
};
/* the entries of an archive held in memory (a mapped file) */
bool read_dir(const uint8_t *base, size_t len, std::vector<Entry> &out, std::string &err);

/* writes an archive: add() each member, then finish() (the central directory); ZIP64 records where sizes or offsets need them */
struct Writer {
	FILE *f = nullptr;
	uint64_t at = 0;
	struct Rec { std::string name; uint16_t method; uint64_t csize, usize, off; uint32_t crc; };
	std::vector<Rec> recs;
	bool add(const std::string &name, const uint8_t *data, size_t n, bool compress);
	bool finish();
};

} // namespace zip
} // namespace sk
