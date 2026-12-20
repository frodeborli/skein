// SPDX-License-Identifier: MIT OR Apache-2.0
/* skein-node's wire format (round 104), shared by the node backend plugin (client.cpp) and the skein-node server (tools/skein-node).
 *
 * A connection is TCP. Every message is a frame: u32 length (of what follows), u8 type, u64 id (a request's id; its reply carries the same),
 * then the payload. Integers are little-endian (both ends are: x86-64 and arm64), strings are u32 length + bytes. The node speaks first:
 * HELLO (protocol version, a 32-byte nonce); the client answers AUTH (its version, HMAC-SHA256 of the nonce under the shared secret); the node
 * answers WELCOME (its name, devices, backend flags) or an ERROR and closes. After that the client sends requests (several in flight: the next
 * pass's activations go out while the node computes this one) and the node answers each with its reply or an ERROR (status, message, detail).
 * PING / PONG keep a quiet connection known to be alive both ways; a side that hears nothing for the timeout drops it.
 *
 * Programs travel once, at compile: the node keeps the plan, and a run sends the plan's id, its inputs (bytes, or the id of a tensor that lives
 * on the node: a slot pool, a result kept there) and scalars. Weights never travel: a captured tensor that is a view of a file travels as the
 * file's identity (size and a hash of sampled blocks) and the offset, and the node maps its own copy of the file (the same path, or one of
 * its model directories); only small captured tensors that are not views of a file (tables a decomposition made) travel as bytes. */
#pragma once

#include "skein_plugin.h"
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <memory>
#include <stdexcept>
#include <cerrno>
#include <poll.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <netdb.h>

#ifdef __APPLE__   /* (macOS: no MSG_NOSIGNAL, SOCK_CLOEXEC or accept4; SO_NOSIGPIPE per socket instead) */
# ifndef MSG_NOSIGNAL
#  define MSG_NOSIGNAL 0
# endif
# ifndef SOCK_CLOEXEC
#  define SOCK_CLOEXEC 0
# endif
#endif

namespace node {

constexpr uint32_t PROTOCOL = 2;   /* (2: a program carries the device it is for, compiler round 3) */
constexpr uint32_t MAX_FRAME = 1u << 31;   /* (a frame past 2 GB is an error: a stage's activations are far smaller) */

enum Msg : uint8_t {
	M_HELLO = 1, M_AUTH, M_WELCOME, M_ERROR, M_PING, M_PONG,
	M_SUPPORTS = 10, M_CLAIMS, M_UNITS, M_COMPILE, M_FREE_PLAN, M_RUN, M_PUT, M_GET, M_FREE, M_COPY, M_OK, M_STATS,
};

/* ---- bytes ---- */
struct Out {
	std::string b;
	void u8(uint8_t v) { b.push_back((char)v); }
	void u32(uint32_t v) { b.append((const char *)&v, 4); }
	void i32(int32_t v) { b.append((const char *)&v, 4); }
	void u64(uint64_t v) { b.append((const char *)&v, 8); }
	void i64(int64_t v) { b.append((const char *)&v, 8); }
	void f64(double v) { b.append((const char *)&v, 8); }
	void str(const char *s) { if (!s) { u32(UINT32_MAX); return; } uint32_t n = (uint32_t)strlen(s); u32(n); b.append(s, n); }
	void str(const std::string &s) { u32((uint32_t)s.size()); b.append(s); }
	void raw(const void *p, size_t n) { b.append((const char *)p, n); }
	void bytes(const void *p, size_t n) { u64(n); raw(p, n); }
};
/* the same calls as Out, folded into a 64-bit FNV-1a hash instead of kept: a program's fingerprint (n_claims asks once a step and must know the program) */
struct HashOut {
	uint64_t h = 0x9E3779B97F4A7C15ull;
	void word(uint64_t v) { h = (h ^ v) * 0xFF51AFD7ED558CCDull; h ^= h >> 32; }
	void mix(const void *p, size_t n) { const unsigned char *c = (const unsigned char *)p; for (; n >= 8; n -= 8, c += 8) { uint64_t w; memcpy(&w, c, 8); word(w); } uint64_t w = 0; if (n) { memcpy(&w, c, n); word(w ^ ((uint64_t)n << 56)); } }
	void u8(uint8_t v) { word(v); }
	void u32(uint32_t v) { word(v); }
	void i32(int32_t v) { word((uint64_t)(uint32_t)v); }
	void u64(uint64_t v) { word(v); }
	void i64(int64_t v) { word((uint64_t)v); }
	void f64(double v) { uint64_t w; memcpy(&w, &v, 8); word(w); }
	void str(const char *s) { if (!s) { u32(UINT32_MAX); return; } uint32_t n = (uint32_t)strlen(s); u32(n); mix(s, n); }
	void str(const std::string &s) { u32((uint32_t)s.size()); mix(s.data(), s.size()); }
	void raw(const void *p, size_t n) { mix(p, n); }
	void bytes(const void *p, size_t n) { u64(n); raw(p, n); }
};
struct In {
	const char *p, *e;
	In(const char *a, size_t n) : p(a), e(a + n) {}
	void need(size_t n) { if ((size_t)(e - p) < n) throw std::runtime_error("a truncated message"); }
	uint8_t u8() { need(1); return (uint8_t)*p++; }
	uint32_t u32() { uint32_t v; need(4); memcpy(&v, p, 4); p += 4; return v; }
	int32_t i32() { int32_t v; need(4); memcpy(&v, p, 4); p += 4; return v; }
	uint64_t u64() { uint64_t v; need(8); memcpy(&v, p, 8); p += 8; return v; }
	int64_t i64() { int64_t v; need(8); memcpy(&v, p, 8); p += 8; return v; }
	double f64() { double v; need(8); memcpy(&v, p, 8); p += 8; return v; }
	/* a string or NULL (ok false) */
	std::string str(bool *ok = nullptr) { uint32_t n = u32(); if (n == UINT32_MAX) { if (ok) *ok = false; return std::string(); } if (ok) *ok = true; need(n); std::string s(p, n); p += n; return s; }
	const char *raw(size_t n) { need(n); const char *a = p; p += n; return a; }
	const char *bytes(uint64_t *n) { *n = u64(); return raw((size_t)*n); }
};

/* ---- SHA-256 and HMAC (FIPS 180-4, RFC 2104) ---- */
struct Sha256 {
	uint32_t h[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
	uint8_t buf[64]; size_t nb = 0; uint64_t len = 0;
	static uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
	void block(const uint8_t *m)
	{
		static const uint32_t k[64] = {
			0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
			0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
			0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
			0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
			0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
			0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2 };
		uint32_t w[64], a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
		for (int i = 0; i < 16; i++) w[i] = (uint32_t)m[4 * i] << 24 | (uint32_t)m[4 * i + 1] << 16 | (uint32_t)m[4 * i + 2] << 8 | m[4 * i + 3];
		for (int i = 16; i < 64; i++) {
			uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3), s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
			w[i] = w[i - 16] + s0 + w[i - 7] + s1;
		}
		for (int i = 0; i < 64; i++) {
			uint32_t S1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25), ch = (e & f) ^ (~e & g), t1 = hh + S1 + ch + k[i] + w[i];
			uint32_t S0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22), mj = (a & b) ^ (a & c) ^ (b & c), t2 = S0 + mj;
			hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
		}
		h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
	}
	void add(const void *data, size_t n)
	{
		const uint8_t *m = (const uint8_t *)data;
		len += n;
		while (n) {
			size_t t = std::min(n, 64 - nb);
			memcpy(buf + nb, m, t); nb += t; m += t; n -= t;
			if (nb == 64) { block(buf); nb = 0; }
		}
	}
	void done(uint8_t out[32])
	{
		uint64_t bits = len * 8;
		uint8_t pad = 0x80, z = 0;
		add(&pad, 1);
		while (nb != 56) add(&z, 1);
		for (int i = 7; i >= 0; i--) { uint8_t c = (uint8_t)(bits >> (8 * i)); add(&c, 1); }
		for (int i = 0; i < 8; i++) for (int j = 0; j < 4; j++) out[4 * i + j] = (uint8_t)(h[i] >> (24 - 8 * j));
	}
};
inline std::string hex(const uint8_t *d, size_t n) { static const char *x = "0123456789abcdef"; std::string s; for (size_t i = 0; i < n; i++) { s += x[d[i] >> 4]; s += x[d[i] & 15]; } return s; }
inline void hmac_sha256(const std::string &key, const void *msg, size_t n, uint8_t out[32])
{
	uint8_t k[64] = {}, ip[64], op[64], inner[32];
	if (key.size() > 64) { Sha256 s; s.add(key.data(), key.size()); s.done(k); } else memcpy(k, key.data(), key.size());
	for (int i = 0; i < 64; i++) { ip[i] = k[i] ^ 0x36; op[i] = k[i] ^ 0x5c; }
	Sha256 a; a.add(ip, 64); a.add(msg, n); a.done(inner);
	Sha256 b; b.add(op, 64); b.add(inner, 32); b.done(out);
}
/* (constant time) */
inline bool same32(const uint8_t *a, const uint8_t *b) { uint8_t d = 0; for (int i = 0; i < 32; i++) d |= a[i] ^ b[i]; return d == 0; }

/* the shared secret: a file's contents, trailing whitespace dropped; empty or unreadable: "" (an error at the caller) */
inline std::string read_secret(const std::string &path)
{
	FILE *f = fopen(path.c_str(), "rb");
	if (!f) return "";
	std::string s; char buf[4096]; size_t n;
	while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
	fclose(f);
	while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
	return s;
}

/* a file's identity: its size and the SHA-256 of sampled blocks (the first and last MiB and 14 blocks of 64 KiB evenly between): a few
 * milliseconds for a file of any size. A full hash of every byte is an explicit option (skein-node --verify-weights) */
inline std::string file_sample_hash(int fd, uint64_t size)
{
	Sha256 s;
	std::vector<char> buf(1 << 20);
	auto take = [&](uint64_t off, size_t n) {
		if (off >= size) return;
		n = (size_t)std::min<uint64_t>(n, size - off);
		size_t got = 0;
		while (got < n) { ssize_t r = pread(fd, buf.data(), n - got, (off_t)(off + got)); if (r <= 0) break; s.add(buf.data(), (size_t)r); got += (size_t)r; }
	};
	s.add(&size, 8);
	take(0, 1 << 20);
	for (int i = 1; i <= 14; i++) take(size / 15 * i, 64 << 10);
	if (size > (2u << 20)) take(size - (1 << 20), 1 << 20);
	uint8_t d[32]; s.done(d);
	return hex(d, 32);
}
inline std::string file_full_hash(int fd, uint64_t size)
{
	Sha256 s;
	std::vector<char> buf(8 << 20);
	for (uint64_t off = 0; off < size;) { ssize_t r = pread(fd, buf.data(), buf.size(), (off_t)off); if (r <= 0) break; s.add(buf.data(), (size_t)r); off += (uint64_t)r; }
	uint8_t d[32]; s.done(d);
	return hex(d, 32);
}

/* ---- sockets: every wait bounded ---- */
/* all of n bytes, or false (closed, an error, or nothing for timeout_ms while waiting) */
inline bool write_all(int fd, const void *p, size_t n, int timeout_ms)
{
	const char *c = (const char *)p;
	while (n) {
		ssize_t w = send(fd, c, n, MSG_NOSIGNAL);
		if (w > 0) { c += w; n -= (size_t)w; continue; }
		if (w < 0 && errno == EINTR) continue;
		if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
			struct pollfd pf = { fd, POLLOUT, 0 };
			if (poll(&pf, 1, timeout_ms) <= 0) return false;
			continue;
		}
		return false;
	}
	return true;
}
inline bool read_all(int fd, void *p, size_t n, int timeout_ms)
{
	char *c = (char *)p;
	while (n) {
		struct pollfd pf = { fd, POLLIN, 0 };
		int r = poll(&pf, 1, timeout_ms);
		if (r < 0 && errno == EINTR) continue;
		if (r <= 0) return false;
		ssize_t g = recv(fd, c, n, 0);
		if (g > 0) { c += g; n -= (size_t)g; continue; }
		if (g < 0 && (errno == EINTR || errno == EAGAIN)) continue;
		return false;
	}
	return true;
}
struct Frame { uint8_t type = 0; uint64_t id = 0; std::string body; };
/* the frame header and payload (type, id, payload): one write */
inline std::string frame(uint8_t type, uint64_t id, const std::string &payload)
{
	std::string f;
	uint32_t len = (uint32_t)(1 + 8 + payload.size());
	f.reserve(4 + len);
	f.append((const char *)&len, 4); f.push_back((char)type); f.append((const char *)&id, 8); f.append(payload);
	return f;
}
/* a frame; idle_ms: how long to wait for its first byte (then the rest within body_ms) */
inline bool read_frame(int fd, Frame &f, int idle_ms, int body_ms)
{
	uint32_t len;
	if (!read_all(fd, &len, 4, idle_ms)) return false;
	if (len < 9 || len > MAX_FRAME) return false;
	char h[9];
	if (!read_all(fd, h, 9, body_ms)) return false;
	f.type = (uint8_t)h[0]; memcpy(&f.id, h + 1, 8);
	f.body.resize(len - 9);
	return f.body.empty() || read_all(fd, &f.body[0], f.body.size(), body_ms);
}
inline void tune_socket(int fd)
{
	int one = 1;
#ifdef __APPLE__
	setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
	setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
	int big = 8 << 20;
	setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &big, sizeof big);
	setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &big, sizeof big);
}
/* host:port (or [v6]:port) split; false when malformed */
inline bool split_addr(const std::string &a, std::string &host, std::string &port)
{
	size_t c = a.rfind(':');
	if (c == std::string::npos || c == 0 || c + 1 >= a.size()) return false;
	host = a.substr(0, c); port = a.substr(c + 1);
	if (host.size() > 2 && host.front() == '[' && host.back() == ']') host = host.substr(1, host.size() - 2);
	return true;
}
/* a connected socket, or -1 with why; the connect bounded by timeout_ms */
inline int dial(const std::string &addr, int timeout_ms, std::string &why)
{
	std::string host, port;
	if (!split_addr(addr, host, port)) { why = "not host:port: '" + addr + "'"; return -1; }
	struct addrinfo hints = {}, *res = nullptr;
	hints.ai_socktype = SOCK_STREAM;
	int e = getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
	if (e) { why = std::string("cannot resolve ") + host + ": " + gai_strerror(e); return -1; }
	int fd = -1;
	for (struct addrinfo *r = res; r; r = r->ai_next) {
		fd = socket(r->ai_family, r->ai_socktype | SOCK_CLOEXEC, r->ai_protocol);
		if (fd < 0) continue;
		fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);
		int c = connect(fd, r->ai_addr, r->ai_addrlen);
		if (c != 0 && errno == EINPROGRESS) {
			struct pollfd pf = { fd, POLLOUT, 0 };
			if (poll(&pf, 1, timeout_ms) == 1) { int err = 0; socklen_t l = sizeof err; getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &l); c = err ? -1 : 0; errno = err ? err : ETIMEDOUT; }
			else { c = -1; errno = ETIMEDOUT; }
		}
		if (c == 0) break;
		why = std::string("cannot connect to ") + addr + ": " + strerror(errno);
		close(fd); fd = -1;
	}
	freeaddrinfo(res);
	if (fd >= 0) tune_socket(fd);
	return fd;
}

/* ---- tensors ---- */
inline uint64_t numel(const DLTensor &t) { uint64_t n = 1; for (int i = 0; i < t.ndim; i++) n *= (uint64_t)t.shape[i]; return n; }
inline uint64_t elem_bytes(const DLDataType &d) { return ((uint64_t)d.bits * d.lanes + 7) / 8; }
/* the bytes of n elements of d: the block-quantised formats (DLPack code SK_DLPACK_QUANT + k, bits per weight) are whole blocks, not bits / 8 each (Q5_0: 22 bytes a 32 weights;
 * a table of them counted at one byte a weight was 1.5 times its size: "a captured tensor past the end of the file", archs round 6) */
inline uint64_t dtype_bytes(const DLDataType &d, uint64_t n)
{
	sk_dtype t;
	if (d.code >= SK_DLPACK_QUANT && sk_dtype_from_dlpack(d, &t) == SK_OK) return sk_dtype_bytes(t, (int64_t)n);
	return n * elem_bytes(d);
}
inline uint64_t nbytes(const DLTensor &t) { return dtype_bytes(t.dtype, numel(t)); }
inline bool contiguous(const DLTensor &t)
{
	if (!t.strides) return true;
	int64_t s = 1;
	for (int i = t.ndim - 1; i >= 0; i--) { if (t.shape[i] != 1 && t.strides[i] != s) return false; s *= t.shape[i]; }
	return true;
}
/* t's elements in row-major order into dst (or from src into t): any strides */
inline void strided_copy(const DLTensor &t, char *dense, bool to_dense)
{
	uint64_t es = elem_bytes(t.dtype), n = numel(t);
	char *base = (char *)t.data + t.byte_offset;
	if (contiguous(t)) { const uint64_t nb = dtype_bytes(t.dtype, n); if (to_dense) memcpy(dense, base, nb); else memcpy(base, dense, nb); return; }
	std::vector<int64_t> idx((size_t)t.ndim, 0);
	for (uint64_t k = 0; k < n; k++) {
		int64_t off = 0;
		for (int i = 0; i < t.ndim; i++) off += idx[i] * t.strides[i];
		if (to_dense) memcpy(dense + k * es, base + off * (int64_t)es, es); else memcpy(base + off * (int64_t)es, dense + k * es, es);
		for (int i = t.ndim - 1; i >= 0; i--) { if (++idx[i] < t.shape[i]) break; idx[i] = 0; }
	}
}
/* a tensor's description: dtype, shape (row-major, dense) */
struct Meta { DLDataType dtype{}; std::vector<int64_t> shape; };
template <class O> inline void put_meta(O &o, const DLTensor &t) { o.u8(t.dtype.code); o.u8(t.dtype.bits); o.u32(t.dtype.lanes); o.u32((uint32_t)t.ndim); for (int i = 0; i < t.ndim; i++) o.i64(t.shape[i]); }
inline Meta get_meta(In &in) { Meta m; m.dtype.code = in.u8(); m.dtype.bits = in.u8(); m.dtype.lanes = (uint16_t)in.u32(); uint32_t n = in.u32(); if (n > 64) throw std::runtime_error("a tensor of more than 64 dimensions"); for (uint32_t i = 0; i < n; i++) m.shape.push_back(in.i64()); return m; }
inline uint64_t meta_bytes(const Meta &m) { uint64_t n = 1; for (int64_t d : m.shape) n *= (uint64_t)d; return dtype_bytes(m.dtype, n); }

/* a host tensor of its own (dense): the shape, the bytes; its deleter frees it */
struct HostTensor { DLManagedTensorVersioned m{}; std::vector<int64_t> shape; std::vector<char> data; };
inline DLManagedTensorVersioned *host_tensor(const Meta &md, const char *bytes)
{
	HostTensor *h = new HostTensor;
	h->shape = md.shape;
	h->data.resize((size_t)meta_bytes(md) + 1);
	if (bytes) memcpy(h->data.data(), bytes, (size_t)meta_bytes(md));
	h->m.version = { DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION };
	h->m.manager_ctx = h;
	h->m.deleter = [](DLManagedTensorVersioned *m) { delete (HostTensor *)m->manager_ctx; };
	DLTensor &t = h->m.dl_tensor;
	t.data = h->data.data(); t.device = { kDLCPU, 0 }; t.ndim = (int32_t)h->shape.size(); t.dtype = md.dtype;
	t.shape = h->shape.data(); t.strides = nullptr; t.byte_offset = 0;
	return &h->m;
}

/* ---- programs ---- */
template <class O> inline void put_attr(O &o, const sk_attr &a)
{
	o.str(a.name); o.u32((uint32_t)a.kind);
	switch (a.kind) {
	case SK_ATTR_INT: o.i64(a.u.i); break;
	case SK_ATTR_FLOAT: o.f64(a.u.f); break;
	case SK_ATTR_BOOL: o.u8(a.u.b); break;
	case SK_ATTR_STRING: o.str(a.u.s); break;
	case SK_ATTR_DTYPE: o.i32((int32_t)a.u.dtype); break;
	case SK_ATTR_INTS: o.u64(a.u.ints.count); for (size_t i = 0; i < a.u.ints.count; i++) o.i64(a.u.ints.data[i]); break;
	case SK_ATTR_DIMS: o.u64(a.u.dims.count); for (size_t i = 0; i < a.u.dims.count; i++) { o.i64(a.u.dims.data[i].value); o.str(a.u.dims.data[i].name); } break;
	case SK_ATTR_BYTES: o.bytes(a.u.bytes.data, a.u.bytes.size); break;
	}
}
/* a program's steps and settings (params as their count: what a param is travels apart). device: the device the program is for as the reader
 * names it (the client: the node's own name of its device); null: as the program names it */
template <class O> inline void put_program(O &o, const sk_program *p, const char *device = nullptr)
{
	o.u32(p->nsteps);
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step &s = p->steps[i];
		o.u32((uint32_t)s.kind); o.i32(s.op); o.str(s.op_name); o.i32(s.index); o.i32(s.dtype); o.i32(s.ndim);
		for (int32_t d = 0; d < s.ndim; d++) o.i64(s.dims ? s.dims[d] : -1);
		o.u8(s.dim_names != nullptr);
		if (s.dim_names) for (int32_t d = 0; d < s.ndim; d++) o.str(s.dim_names[d]);
		o.u32(s.noperands); for (uint32_t k = 0; k < s.noperands; k++) o.i32(s.operands[k]);
		o.u32(s.niv); for (uint32_t k = 0; k < s.niv; k++) o.i64(s.iv[k]);
		o.f64(s.fv); o.str(s.name);
		o.u32(s.nattrs); for (uint32_t k = 0; k < s.nattrs; k++) put_attr(o, s.attrs[k]);
		o.u8(s.decomposable); o.u32(s.made); o.i32(s.has_range); o.i64(s.lo); o.i64(s.hi);
		o.u8(s.body != nullptr);
		if (s.body) {
			put_program(o, s.body);
			/* (a body's params: small tensors a decomposition made, as bytes) */
			o.u32(s.body->params ? s.body->nparams : 0);
			if (s.body->params) for (uint32_t k = 0; k < s.body->nparams; k++) {
				const DLTensor &t = s.body->params[k]->dl_tensor;
				std::vector<char> d((size_t)nbytes(t));
				put_meta(o, t); strided_copy(t, d.data(), true); o.bytes(d.data(), d.size());
			}
		}
	}
	o.u32(p->nparams); o.u32(p->ninputs); o.u32(p->nscalars);
	o.u32(p->noutputs); for (uint32_t k = 0; k < p->noutputs; k++) o.i32(p->outputs[k]);
	o.u32(p->ndim_ranges);
	for (uint32_t k = 0; k < p->ndim_ranges; k++) { o.str(p->dim_ranges[k].name); o.i64(p->dim_ranges[k].min); o.i64(p->dim_ranges[k].typical); o.i64(p->dim_ranges[k].max); }
	o.u8(p->scalar_values != nullptr);
	if (p->scalar_values) for (uint32_t k = 0; k < p->nscalars; k++) { o.i64(p->scalar_values[k].i); o.f64(p->scalar_values[k].d); }
	o.i32(p->matmul_precision); o.i32(p->prefer); o.i32(p->deterministic); o.i32(p->fused_kernels); o.i32(p->numerics);
	o.str(device ? device : p->device);   /* (what a backend claims may depend on the device: a generated kernel is claimed for one) */
}

/* a program read back: it owns everything its pointers point to */
struct Program {
	sk_program p{};
	std::vector<sk_step> steps;
	std::vector<std::unique_ptr<std::string>> strs;
	std::vector<std::vector<int64_t>> i64s;
	std::vector<std::vector<int32_t>> i32s;
	std::vector<std::vector<const char *>> names;
	std::vector<std::vector<sk_attr>> attrs;
	std::vector<std::vector<sk_dim>> dims;
	std::vector<std::unique_ptr<Program>> bodies;
	std::vector<DLManagedTensorVersioned *> body_params;     /* (this program's, as a body: owned) */
	std::vector<const DLManagedTensorVersioned *> body_param_ptrs;
	std::vector<sk_dim_range> ranges;
	std::vector<sk_scalar> scalars;
	~Program() { for (DLManagedTensorVersioned *m : body_params) m->deleter(m); }
	const char *keep(const std::string &s) { strs.emplace_back(new std::string(s)); return strs.back()->c_str(); }
	const char *keep_opt(In &in) { bool ok; std::string s = in.str(&ok); return ok ? keep(s) : nullptr; }
};
inline void get_program(In &in, Program &P)
{
	uint32_t n = in.u32();
	if (n > (1u << 24)) throw std::runtime_error("a program of too many steps");
	P.steps.resize(n);
	/* (the vectors whose data the steps point to: reserved, never reallocated while filled) */
	P.i64s.reserve(3 * n + 8); P.i32s.reserve(n + 8); P.names.reserve(n + 8); P.attrs.reserve(n + 8); P.dims.reserve(n + 8);
	for (uint32_t i = 0; i < n; i++) {
		sk_step &s = P.steps[i];
		s.kind = (sk_step_kind)in.u32(); s.op = in.i32(); s.op_name = P.keep_opt(in); s.index = in.i32(); s.dtype = in.i32(); s.ndim = in.i32();
		if (s.ndim > 64) throw std::runtime_error("a step of more than 64 dimensions");
		if (s.ndim > 0) { P.i64s.emplace_back(); for (int32_t d = 0; d < s.ndim; d++) P.i64s.back().push_back(in.i64()); s.dims = P.i64s.back().data(); }
		if (in.u8()) { P.names.emplace_back(); for (int32_t d = 0; d < std::max(0, s.ndim); d++) P.names.back().push_back(P.keep_opt(in)); s.dim_names = P.names.back().data(); }
		s.noperands = in.u32();
		if (s.noperands) { P.i32s.emplace_back(); for (uint32_t k = 0; k < s.noperands; k++) P.i32s.back().push_back(in.i32()); s.operands = P.i32s.back().data(); }
		s.niv = in.u32();
		if (s.niv) { P.i64s.emplace_back(); for (uint32_t k = 0; k < s.niv; k++) P.i64s.back().push_back(in.i64()); s.iv = P.i64s.back().data(); }
		s.fv = in.f64(); s.name = P.keep_opt(in);
		s.nattrs = in.u32();
		if (s.nattrs) {
			P.attrs.emplace_back(s.nattrs);
			for (uint32_t k = 0; k < s.nattrs; k++) {
				sk_attr &a = P.attrs.back()[k];
				a.name = P.keep_opt(in); a.kind = (sk_attr_kind)in.u32();
				switch (a.kind) {
				case SK_ATTR_INT: a.u.i = in.i64(); break;
				case SK_ATTR_FLOAT: a.u.f = in.f64(); break;
				case SK_ATTR_BOOL: a.u.b = in.u8(); break;
				case SK_ATTR_STRING: a.u.s = P.keep_opt(in); break;
				case SK_ATTR_DTYPE: a.u.dtype = (sk_dtype)in.i32(); break;
				case SK_ATTR_INTS: { uint64_t c = in.u64(); P.i64s.emplace_back(); for (uint64_t q = 0; q < c; q++) P.i64s.back().push_back(in.i64()); a.u.ints.data = P.i64s.back().data(); a.u.ints.count = c; break; }
				case SK_ATTR_DIMS: { uint64_t c = in.u64(); P.dims.emplace_back(); for (uint64_t q = 0; q < c; q++) { sk_dim d{}; d.value = in.i64(); d.name = P.keep_opt(in); P.dims.back().push_back(d); } a.u.dims.data = P.dims.back().data(); a.u.dims.count = c; break; }
				case SK_ATTR_BYTES: { uint64_t c; const char *b = in.bytes(&c); a.u.bytes.data = P.keep(std::string(b, (size_t)c)); a.u.bytes.size = c; break; }
				default: throw std::runtime_error("an attribute of an unknown kind");
				}
			}
			s.attrs = P.attrs.back().data();
		}
		s.decomposable = in.u8(); s.made = in.u32(); s.has_range = in.i32(); s.lo = in.i64(); s.hi = in.i64();
		if (in.u8()) {
			P.bodies.emplace_back(new Program);
			Program &B = *P.bodies.back();
			get_program(in, B);
			uint32_t np = in.u32();
			for (uint32_t k = 0; k < np; k++) { Meta m = get_meta(in); uint64_t c; const char *b = in.bytes(&c); if (c != meta_bytes(m)) throw std::runtime_error("a body tensor of the wrong size"); B.body_params.push_back(host_tensor(m, b)); }
			for (DLManagedTensorVersioned *m : B.body_params) B.body_param_ptrs.push_back(m);
			if (np) { B.p.params = B.body_param_ptrs.data(); }
			s.body = &B.p;
		}
	}
	P.p.nsteps = n; P.p.steps = P.steps.data();
	P.p.nparams = in.u32(); P.p.ninputs = in.u32(); P.p.nscalars = in.u32();
	P.p.noutputs = in.u32();
	P.i32s.emplace_back(); for (uint32_t k = 0; k < P.p.noutputs; k++) P.i32s.back().push_back(in.i32());
	P.p.outputs = P.i32s.back().data();
	P.p.ndim_ranges = in.u32();
	for (uint32_t k = 0; k < P.p.ndim_ranges; k++) { sk_dim_range r; r.name = P.keep_opt(in); r.min = in.i64(); r.typical = in.i64(); r.max = in.i64(); P.ranges.push_back(r); }
	P.p.dim_ranges = P.ranges.empty() ? nullptr : P.ranges.data();
	if (in.u8()) { for (uint32_t k = 0; k < P.p.nscalars; k++) { sk_scalar v; v.i = in.i64(); v.d = in.f64(); P.scalars.push_back(v); } P.p.scalar_values = P.scalars.data(); }
	P.p.matmul_precision = in.i32(); P.p.prefer = in.i32(); P.p.deterministic = in.i32(); P.p.fused_kernels = in.i32(); P.p.numerics = in.i32();
	P.p.device = P.keep_opt(in);
	for (uint32_t i = 0; i < n; i++) if (P.steps[i].noperands) for (uint32_t k = 0; k < P.steps[i].noperands; k++) if (P.steps[i].operands[k] < 0 || (uint32_t)P.steps[i].operands[k] >= i) throw std::runtime_error("a step whose operand is not an earlier step");
}

} // namespace node
