// SPDX-License-Identifier: MIT OR Apache-2.0
/* ZIP archives and DEFLATE without zlib (see zip.h). Inflate follows the structure of Mark Adler's puff.c (canonical Huffman codes decoded
 * by counts); the encoder finds matches with hash chains and writes each block as dynamic Huffman codes or stored, whichever is smaller. */
#include "zip.h"
#include <algorithm>
#include <cstring>
#include <queue>

namespace sk {
namespace zip {

/* ---- CRC-32 (the polynomial of ZIP, zlib and PNG) ---- */

uint32_t crc32(uint32_t crc, const uint8_t *p, size_t n)
{
	static uint32_t t[8][256];
	static bool init = false;
	if (!init) {   /* (a race writes the same values) */
		for (uint32_t i = 0; i < 256; i++) {
			uint32_t c = i;
			for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
			t[0][i] = c;
		}
		for (uint32_t i = 0; i < 256; i++) for (int k = 1; k < 8; k++) t[k][i] = (t[k - 1][i] >> 8) ^ t[0][t[k - 1][i] & 255];
		init = true;
	}
	crc = ~crc;
	while (n >= 8) {   /* slicing by 8 */
		uint32_t a = crc ^ ((uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24);
		crc = t[7][a & 255] ^ t[6][(a >> 8) & 255] ^ t[5][(a >> 16) & 255] ^ t[4][a >> 24] ^ t[3][p[4]] ^ t[2][p[5]] ^ t[1][p[6]] ^ t[0][p[7]];
		p += 8; n -= 8;
	}
	while (n--) crc = t[0][(crc ^ *p++) & 255] ^ (crc >> 8);
	return ~crc;
}

/* ---- the DEFLATE tables ---- */

const uint16_t LBASE[29] = { 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258 };
const uint8_t LEXT[29] = { 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0 };
const uint16_t DBASE[30] = { 1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577 };
const uint8_t DEXT[30] = { 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13 };
const uint8_t CLORDER[19] = { 16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15 };

/* ---- inflate ---- */

namespace {

struct In {
	const uint8_t *p; size_t len, pos = 0;
	uint64_t buf = 0; int cnt = 0;
	bool err = false;
	inline uint32_t bits(int need)
	{
		while (cnt < need) {
			if (pos >= len) { err = true; return 0; }
			buf |= (uint64_t)p[pos++] << cnt;
			cnt += 8;
		}
		uint32_t v = (uint32_t)(buf & ((1ull << need) - 1));
		buf >>= need;
		cnt -= need;
		return v;
	}
};

struct Huff { int16_t count[16]; int16_t symbol[288]; };

/* 0: complete, > 0 incomplete, < 0 over-subscribed */
int build(Huff &h, const uint8_t *len, int n)
{
	int16_t offs[16];
	memset(h.count, 0, sizeof h.count);
	for (int s = 0; s < n; s++) h.count[len[s]]++;
	if (h.count[0] == n) return 0;
	int left = 1;
	for (int l = 1; l < 16; l++) { left <<= 1; left -= h.count[l]; if (left < 0) return left; }
	offs[1] = 0;
	for (int l = 1; l < 15; l++) offs[l + 1] = (int16_t)(offs[l] + h.count[l]);
	for (int s = 0; s < n; s++) if (len[s]) h.symbol[offs[len[s]]++] = (int16_t)s;
	return left;
}

int decode(In &in, const Huff &h)
{
	int code = 0, first = 0, index = 0;
	for (int l = 1; l < 16; l++) {
		code |= (int)in.bits(1);
		int count = h.count[l];
		if (code - count < first) return h.symbol[index + (code - first)];
		index += count; first += count; first <<= 1; code <<= 1;
		if (in.err) return -1;
	}
	return -1;
}

} // namespace

bool inflate(const uint8_t *src, size_t inlen, uint8_t *out, size_t outlen, std::string &err)
{
	In in{ src, inlen };
	size_t o = 0;
	int last;
	Huff fl, fd;
	bool fixed_made = false;

	do {
		last = (int)in.bits(1);
		int type = (int)in.bits(2);
		if (in.err) { err = "the compressed data ends early"; return false; }
		if (type == 0) {
			in.buf = 0; in.cnt = 0;
			if (in.pos + 4 > in.len) { err = "the compressed data ends early"; return false; }
			unsigned n = in.p[in.pos] | in.p[in.pos + 1] << 8, nn = in.p[in.pos + 2] | in.p[in.pos + 3] << 8;
			in.pos += 4;
			if (n != (~nn & 0xFFFF)) { err = "a stored block's length is corrupt"; return false; }
			if (in.pos + n > in.len || o + n > outlen) { err = "a stored block does not fit"; return false; }
			memcpy(out + o, in.p + in.pos, n);
			in.pos += n; o += n;
			continue;
		}
		if (type == 3) { err = "an invalid block type"; return false; }
		Huff dl, dd;
		const Huff *lc, *dc;
		if (type == 1) {
			if (!fixed_made) {
				uint8_t l[288];
				int s = 0;
				for (; s < 144; s++) l[s] = 8;
				for (; s < 256; s++) l[s] = 9;
				for (; s < 280; s++) l[s] = 7;
				for (; s < 288; s++) l[s] = 8;
				build(fl, l, 288);
				for (s = 0; s < 30; s++) l[s] = 5;
				build(fd, l, 30);
				fixed_made = true;
			}
			lc = &fl; dc = &fd;
		} else {
			uint8_t l[320];
			int nlen = (int)in.bits(5) + 257, ndist = (int)in.bits(5) + 1, ncode = (int)in.bits(4) + 4, idx;
			if (nlen > 286 || ndist > 30) { err = "bad code counts"; return false; }
			memset(l, 0, sizeof l);
			for (idx = 0; idx < ncode; idx++) l[CLORDER[idx]] = (uint8_t)in.bits(3);
			Huff cl;
			if (build(cl, l, 19) != 0) { err = "an incomplete code-length code"; return false; }
			idx = 0;
			while (idx < nlen + ndist) {
				int sym = decode(in, cl), len = 0, rep;
				if (sym < 0 || in.err) { err = "a bad code length"; return false; }
				if (sym < 16) { l[idx++] = (uint8_t)sym; continue; }
				if (sym == 16) { if (idx == 0) { err = "a repeat with no first length"; return false; } len = l[idx - 1]; rep = 3 + (int)in.bits(2); }
				else if (sym == 17) rep = 3 + (int)in.bits(3);
				else rep = 11 + (int)in.bits(7);
				if (idx + rep > nlen + ndist) { err = "too many code lengths"; return false; }
				while (rep--) l[idx++] = (uint8_t)len;
			}
			if (l[256] == 0) { err = "no end-of-block code"; return false; }
			int e = build(dl, l, nlen);
			if (e < 0 || (e > 0 && nlen - dl.count[0] != 1)) { err = "an incomplete literal/length code"; return false; }
			e = build(dd, l + nlen, ndist);
			if (e < 0 || (e > 0 && ndist - dd.count[0] != 1)) { err = "an incomplete distance code"; return false; }
			lc = &dl; dc = &dd;
		}
		for (;;) {
			int sym = decode(in, *lc);
			if (sym < 0 || in.err) { err = "a bad literal/length code"; return false; }
			if (sym < 256) {
				if (o >= outlen) { err = "more data than the entry's size"; return false; }
				out[o++] = (uint8_t)sym;
				continue;
			}
			if (sym == 256) break;
			sym -= 257;
			if (sym >= 29) { err = "a bad length code"; return false; }
			size_t len = LBASE[sym] + in.bits(LEXT[sym]);
			int ds = decode(in, *dc);
			if (ds < 0 || ds >= 30) { err = "a bad distance code"; return false; }
			size_t dist = DBASE[ds] + in.bits(DEXT[ds]);
			if (in.err) { err = "the compressed data ends early"; return false; }
			if (dist > o) { err = "a distance before the start"; return false; }
			if (o + len > outlen) { err = "more data than the entry's size"; return false; }
			for (size_t k = 0; k < len; k++, o++) out[o] = out[o - dist];
		}
	} while (!last);
	if (o != outlen) { err = "less data than the entry's size"; return false; }
	return true;
}

/* ---- deflate ---- */

namespace {

struct Out {
	std::vector<uint8_t> v;
	uint64_t buf = 0; int cnt = 0;
	void put(uint32_t val, int n)
	{
		buf |= (uint64_t)val << cnt;
		cnt += n;
		while (cnt >= 8) { v.push_back((uint8_t)buf); buf >>= 8; cnt -= 8; }
	}
	void align() { if (cnt) { v.push_back((uint8_t)buf); buf = 0; cnt = 0; } }
};

/* Huffman code lengths of at most `limit` bits for the frequencies (at least two codes get a length) */
void lengths(std::vector<uint32_t> f, int limit, uint8_t *len)
{
	int n = (int)f.size(), used = 0;
	for (int s = 0; s < n; s++) used += f[s] != 0;
	for (int s = 0; used < 2 && s < n; s++) if (!f[s]) { f[s] = 1; used++; }
	for (;;) {
		struct Node { uint64_t w; int l, r; };
		std::vector<Node> nodes;
		typedef std::pair<uint64_t, int> P;
		std::priority_queue<P, std::vector<P>, std::greater<P>> q;
		for (int s = 0; s < n; s++) if (f[s]) { nodes.push_back({ f[s], -1, s }); q.push({ f[s], (int)nodes.size() - 1 }); }
		while (q.size() > 1) {
			P a = q.top(); q.pop();
			P b = q.top(); q.pop();
			nodes.push_back({ a.first + b.first, a.second, b.second });
			q.push({ a.first + b.first, (int)nodes.size() - 1 });
		}
		memset(len, 0, (size_t)n);
		int maxd = 0;
		std::vector<std::pair<int, int>> st{ { q.top().second, 0 } };
		while (!st.empty()) {
			auto [i, d] = st.back();
			st.pop_back();
			if (nodes[i].l < 0) { len[nodes[i].r] = (uint8_t)std::max(d, 1); maxd = std::max(maxd, d); continue; }
			st.push_back({ nodes[i].l, d + 1 });
			st.push_back({ nodes[i].r, d + 1 });
		}
		if (maxd <= limit) return;
		for (uint32_t &x : f) if (x) x = (x >> 1) | 1;   /* flatter frequencies: shallower trees */
	}
}

void codes(const uint8_t *len, int n, uint16_t *code)
{
	int count[16] = { 0 }, next[16];
	for (int s = 0; s < n; s++) count[len[s]]++;
	count[0] = 0;
	int c = 0;
	for (int l = 1; l < 16; l++) { c = (c + count[l - 1]) << 1; next[l] = c; }
	for (int s = 0; s < n; s++) {
		if (!len[s]) { code[s] = 0; continue; }
		unsigned v = (unsigned)next[len[s]]++, r = 0;
		for (int k = 0; k < len[s]; k++) { r = (r << 1) | (v & 1); v >>= 1; }   /* Huffman codes go most significant bit first */
		code[s] = (uint16_t)r;
	}
}

int lcode(unsigned len) { int c = 0; while (c < 28 && LBASE[c + 1] <= len) c++; return c; }
int dcode(unsigned dist) { int c = 0; while (c < 29 && DBASE[c + 1] <= dist) c++; return c; }

struct Sym { uint16_t len; uint16_t dist; uint8_t lit; };   /* len 0: a literal */

void stored(Out &o, const uint8_t *p, size_t n, bool last)
{
	do {
		size_t k = std::min<size_t>(n, 65535);
		n -= k;
		o.put(last && n == 0 ? 1 : 0, 1);
		o.put(0, 2);
		o.align();
		o.v.push_back((uint8_t)k); o.v.push_back((uint8_t)(k >> 8));
		o.v.push_back((uint8_t)~k); o.v.push_back((uint8_t)(~k >> 8));
		o.v.insert(o.v.end(), p, p + k);
		p += k;
	} while (n);
}

void block(Out &o, const std::vector<Sym> &syms, const uint8_t *raw, size_t rawlen, bool last)
{
	std::vector<uint32_t> lf(286, 0), df(30, 0);
	for (const Sym &s : syms) {
		if (!s.len) lf[s.lit]++;
		else { lf[257 + lcode(s.len)]++; df[dcode(s.dist)]++; }
	}
	lf[256] = 1;
	uint8_t ll[286], dl[30];
	lengths(lf, 15, ll);
	lengths(df, 15, dl);
	int nlen = 286, ndist = 30;
	while (nlen > 257 && !ll[nlen - 1]) nlen--;
	while (ndist > 1 && !dl[ndist - 1]) ndist--;
	/* the code lengths, run-length coded */
	std::vector<uint8_t> all(ll, ll + nlen);
	all.insert(all.end(), dl, dl + ndist);
	std::vector<std::pair<uint8_t, uint8_t>> rl;   /* symbol, extra */
	for (size_t i = 0; i < all.size();) {
		size_t r = 1;
		while (i + r < all.size() && all[i + r] == all[i]) r++;
		if (all[i] == 0 && r >= 3) {
			size_t k = std::min<size_t>(r, 138);
			if (k >= 11) rl.push_back({ 18, (uint8_t)(k - 11) }); else rl.push_back({ 17, (uint8_t)(k - 3) });
			i += k;
		} else if (all[i] != 0 && r >= 4) {
			rl.push_back({ all[i], 0 });
			size_t k = std::min<size_t>(r - 1, 6);
			rl.push_back({ 16, (uint8_t)(k - 3) });
			i += 1 + k;
		} else { rl.push_back({ all[i], 0 }); i++; }
	}
	std::vector<uint32_t> cf(19, 0);
	for (auto &x : rl) cf[x.first]++;
	uint8_t cl[19];
	lengths(cf, 7, cl);
	int ncode = 19;
	while (ncode > 4 && !cl[CLORDER[ncode - 1]]) ncode--;
	uint16_t lc[286], dc[30], cc[19];
	codes(ll, 286, lc); codes(dl, 30, dc); codes(cl, 19, cc);
	/* the size in bits, against stored blocks */
	uint64_t bits = 3 + 14 + 3 * (uint64_t)ncode;
	for (auto &x : rl) bits += cl[x.first] + (x.first == 16 ? 2 : x.first == 17 ? 3 : x.first == 18 ? 7 : 0);
	for (const Sym &s : syms) {
		if (!s.len) bits += ll[s.lit];
		else { int c = lcode(s.len), d = dcode(s.dist); bits += ll[257 + c] + LEXT[c] + dl[d] + DEXT[d]; }
	}
	bits += ll[256];
	if (bits / 8 + 1 >= rawlen + 5 * (rawlen / 65535 + 1)) { stored(o, raw, rawlen, last); return; }
	o.put(last, 1);
	o.put(2, 2);
	o.put((uint32_t)(nlen - 257), 5);
	o.put((uint32_t)(ndist - 1), 5);
	o.put((uint32_t)(ncode - 4), 4);
	for (int i = 0; i < ncode; i++) o.put(cl[CLORDER[i]], 3);
	for (auto &x : rl) {
		o.put(cc[x.first], cl[x.first]);
		if (x.first == 16) o.put(x.second, 2); else if (x.first == 17) o.put(x.second, 3); else if (x.first == 18) o.put(x.second, 7);
	}
	for (const Sym &s : syms) {
		if (!s.len) { o.put(lc[s.lit], ll[s.lit]); continue; }
		int c = lcode(s.len), d = dcode(s.dist);
		o.put(lc[257 + c], ll[257 + c]);
		if (LEXT[c]) o.put(s.len - LBASE[c], LEXT[c]);
		o.put(dc[d], dl[d]);
		if (DEXT[d]) o.put(s.dist - DBASE[d], DEXT[d]);
	}
	o.put(lc[256], ll[256]);
}

} // namespace

std::vector<uint8_t> deflate(const uint8_t *in, size_t n, int level)
{
	Out o;
	if (level <= 0 || n < 16) { stored(o, in, n, true); o.align(); return o.v; }
	const int WBITS = 15, W = 1 << WBITS, HBITS = 15, H = 1 << HBITS;
	std::vector<int64_t> head(H, -1), prev(W, -1);
	std::vector<Sym> syms;
	size_t start = 0, i = 0;
	auto hash = [&](size_t k) { return (uint32_t)((in[k] | in[k + 1] << 8 | in[k + 2] << 16) * 2654435761u) >> (32 - HBITS); };
	auto insert = [&](size_t k) { if (k + 3 <= n) { uint32_t h = hash(k); prev[k & (W - 1)] = head[h]; head[h] = (int64_t)k; } };
	syms.reserve(1 << 15);
	while (i < n) {
		unsigned best = 0, bdist = 0;
		if (i + 3 <= n) {
			int64_t c = head[hash(i)];
			int probes = level;
			size_t maxlen = std::min<size_t>(258, n - i);
			while (c >= 0 && (int64_t)i - c <= W - 1 && probes--) {
				const uint8_t *a = in + c, *b = in + i;
				if (a[best] == b[best] || best == 0) {
					unsigned l = 0;
					while (l < maxlen && a[l] == b[l]) l++;
					if (l > best) { best = l; bdist = (unsigned)(i - c); if (l == maxlen) break; }
				}
				int64_t nc = prev[c & (W - 1)];
				if (nc >= c) break;
				c = nc;
			}
		}
		if (best >= 3) {
			syms.push_back({ (uint16_t)best, (uint16_t)bdist, 0 });
			for (unsigned k = 0; k < best; k++) insert(i + k);
			i += best;
		} else {
			syms.push_back({ 0, 0, in[i] });
			insert(i);
			i++;
		}
		if (syms.size() >= (1 << 15) - 1 || i == n) {
			block(o, syms, in + start, i - start, i == n);
			syms.clear();
			start = i;
		}
	}
	o.align();
	return o.v;
}

/* ---- archives ---- */

namespace {
inline uint16_t r16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }
inline uint32_t r32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
inline uint64_t r64(const uint8_t *p) { return (uint64_t)r32(p) | (uint64_t)r32(p + 4) << 32; }
inline void w16(std::string &s, uint32_t v) { s.push_back((char)v); s.push_back((char)(v >> 8)); }
inline void w32(std::string &s, uint32_t v) { w16(s, v & 0xFFFF); w16(s, v >> 16); }
inline void w64(std::string &s, uint64_t v) { w32(s, (uint32_t)v); w32(s, (uint32_t)(v >> 32)); }
}

bool read_dir(const uint8_t *b, size_t len, std::vector<Entry> &out, std::string &err)
{
	if (len < 22) { err = "too short for a ZIP archive"; return false; }
	size_t eocd = SIZE_MAX;
	for (size_t k = len - 22 + 1; k-- > 0 && len - k <= 65557;) if (r32(b + k) == 0x06054b50) { eocd = k; break; }
	if (eocd == SIZE_MAX) { err = "no end of central directory (not a ZIP archive)"; return false; }
	uint64_t count = r16(b + eocd + 10), cdsize = r32(b + eocd + 12), cdoff = r32(b + eocd + 16);
	if ((count == 0xFFFF || cdsize == 0xFFFFFFFF || cdoff == 0xFFFFFFFF) && eocd >= 20 && r32(b + eocd - 20) == 0x07064b50) {
		uint64_t z = r64(b + eocd - 20 + 8);
		if (z + 56 > len || r32(b + z) != 0x06064b50) { err = "a corrupt ZIP64 end of central directory"; return false; }
		count = r64(b + z + 32); cdsize = r64(b + z + 40); cdoff = r64(b + z + 48);
	}
	if (cdoff > len || cdsize > len - cdoff) { err = "the central directory lies outside the file"; return false; }
	const uint8_t *p = b + cdoff, *end = p + cdsize;
	for (uint64_t i = 0; i < count; i++) {
		if (p + 46 > end || r32(p) != 0x02014b50) { err = "a corrupt central directory"; return false; }
		Entry e;
		e.method = r16(p + 10);
		e.crc = r32(p + 16);
		e.csize = r32(p + 20);
		e.usize = r32(p + 24);
		uint16_t nl = r16(p + 28), xl = r16(p + 30), cl = r16(p + 32);
		uint64_t loff = r32(p + 42);
		if (p + 46 + nl + xl + cl > end) { err = "a corrupt central directory"; return false; }
		e.name.assign((const char *)p + 46, nl);
		for (const uint8_t *x = p + 46 + nl, *xe = x + xl; x + 4 <= xe;) {
			uint16_t id = r16(x), sz = r16(x + 2);
			if (x + 4 + sz > xe) break;
			if (id == 1) {
				const uint8_t *v = x + 4, *ve = v + sz;
				if (e.usize == 0xFFFFFFFF && v + 8 <= ve) { e.usize = r64(v); v += 8; }
				if (e.csize == 0xFFFFFFFF && v + 8 <= ve) { e.csize = r64(v); v += 8; }
				if (loff == 0xFFFFFFFF && v + 8 <= ve) { loff = r64(v); v += 8; }
			}
			x += 4 + sz;
		}
		if (loff + 30 > len || r32(b + loff) != 0x04034b50) { err = "a corrupt local header of '" + e.name + "'"; return false; }
		e.data_off = loff + 30 + r16(b + loff + 26) + r16(b + loff + 28);
		if (e.data_off > len || e.csize > len - e.data_off) { err = "the data of '" + e.name + "' lies outside the file"; return false; }
		out.push_back(e);
		p += 46 + nl + xl + cl;
	}
	return true;
}

bool Writer::add(const std::string &name, const uint8_t *data, size_t n, bool compress)
{
	std::vector<uint8_t> z;
	const uint8_t *body = data;
	uint64_t csize = n;
	uint16_t method = 0;
	if (compress) {
		z = deflate(data, n);
		if (z.size() < n) { body = z.data(); csize = z.size(); method = 8; }
	}
	Rec r{ name, method, csize, n, at, crc32(0, data, n) };
	bool big = csize >= 0xFFFFFFFFu || n >= 0xFFFFFFFFu;
	std::string h;
	w32(h, 0x04034b50); w16(h, big ? 45 : 20); w16(h, 0); w16(h, method); w16(h, 0); w16(h, 0x21);
	w32(h, r.crc); w32(h, big ? 0xFFFFFFFFu : (uint32_t)csize); w32(h, big ? 0xFFFFFFFFu : (uint32_t)n);
	w16(h, (uint32_t)name.size()); w16(h, big ? 20 : 0);
	h += name;
	if (big) { w16(h, 1); w16(h, 16); w64(h, n); w64(h, csize); }
	if (fwrite(h.data(), 1, h.size(), f) != h.size() || (csize && fwrite(body, 1, csize, f) != csize)) return false;
	at += h.size() + csize;
	recs.push_back(r);
	return true;
}

bool Writer::finish()
{
	std::string c;
	uint64_t cdoff = at;
	for (const Rec &r : recs) {
		bool zs = r.usize >= 0xFFFFFFFFu, zc = r.csize >= 0xFFFFFFFFu, zo = r.off >= 0xFFFFFFFFu;
		std::string x;
		if (zs) w64(x, r.usize);
		if (zc) w64(x, r.csize);
		if (zo) w64(x, r.off);
		w32(c, 0x02014b50); w16(c, 45); w16(c, x.empty() ? 20 : 45); w16(c, 0); w16(c, r.method); w16(c, 0); w16(c, 0x21);
		w32(c, r.crc); w32(c, zc ? 0xFFFFFFFFu : (uint32_t)r.csize); w32(c, zs ? 0xFFFFFFFFu : (uint32_t)r.usize);
		w16(c, (uint32_t)r.name.size()); w16(c, x.empty() ? 0 : (uint32_t)x.size() + 4); w16(c, 0); w16(c, 0); w16(c, 0); w32(c, 0);
		w32(c, zo ? 0xFFFFFFFFu : (uint32_t)r.off);
		c += r.name;
		if (!x.empty()) { w16(c, 1); w16(c, (uint32_t)x.size()); c += x; }
	}
	uint64_t cdsize = c.size(), n = recs.size();
	if (n >= 0xFFFF || cdoff >= 0xFFFFFFFFu || cdsize >= 0xFFFFFFFFu) {
		uint64_t z = cdoff + cdsize;
		w32(c, 0x06064b50); w64(c, 44); w16(c, 45); w16(c, 45); w32(c, 0); w32(c, 0); w64(c, n); w64(c, n); w64(c, cdsize); w64(c, cdoff);
		w32(c, 0x07064b50); w32(c, 0); w64(c, z); w32(c, 1);
		w32(c, 0x06054b50); w16(c, 0); w16(c, 0); w16(c, 0xFFFF); w16(c, 0xFFFF); w32(c, 0xFFFFFFFFu); w32(c, 0xFFFFFFFFu); w16(c, 0);
	} else {
		w32(c, 0x06054b50); w16(c, 0); w16(c, 0); w16(c, (uint32_t)n); w16(c, (uint32_t)n); w32(c, (uint32_t)cdsize); w32(c, (uint32_t)cdoff); w16(c, 0);
	}
	return fwrite(c.data(), 1, c.size(), f) == c.size();
}

} // namespace zip
} // namespace sk
