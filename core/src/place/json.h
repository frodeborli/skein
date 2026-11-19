// SPDX-License-Identifier: MIT OR Apache-2.0
/* A small JSON reader for the "key=<json>" options of sk_backend_spec, shared by the plugins (header only, C). Values are a tree of
 * nodes; strings are unescaped (\uXXXX as UTF-8). A bare word that is not JSON is read as a string. */
#ifndef SKJ_JSON_H
#define SKJ_JSON_H

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

typedef enum { SKJ_NULL, SKJ_BOOL, SKJ_NUM, SKJ_STR, SKJ_ARR, SKJ_OBJ } skj_kind;

typedef struct skj {
	skj_kind kind;
	bool b;                    /* SKJ_BOOL: its value; SKJ_NUM: written as a float (a point or an exponent) */
	double num;
	char *str;                 /* SKJ_STR */
	char *key;                 /* the member name when inside an object */
	struct skj *child, *next;  /* SKJ_ARR / SKJ_OBJ: the first element, and its siblings */
	size_t n;                  /* elements */
} skj;

static inline void skj_free(skj *v)
{
	while (v) {
		skj *nx = v->next;
		skj_free(v->child);
		free(v->str);
		free(v->key);
		free(v);
		v = nx;
	}
}

static inline void skj_ws(const char **p) { while (**p == ' ' || **p == '\t' || **p == '\n' || **p == '\r') (*p)++; }

static inline char *skj_string(const char **p)
{
	size_t cap = 16, n = 0;
	char *o = (char *)malloc(cap);

	(*p)++;   /* " */
	while (**p && **p != '"') {
		char c = *(*p)++;
		unsigned cp;

		if (n + 5 >= cap) { cap *= 2; o = (char *)realloc(o, cap); }
		if (c != '\\') { o[n++] = c; continue; }
		c = *(*p)++;
		switch (c) {
		case 'n': o[n++] = '\n'; break;
		case 't': o[n++] = '\t'; break;
		case 'r': o[n++] = '\r'; break;
		case 'b': o[n++] = '\b'; break;
		case 'f': o[n++] = '\f'; break;
		case 'u':
			if (sscanf(*p, "%4x", &cp) != 1) { free(o); return NULL; }
			*p += 4;
			if (cp < 0x80) o[n++] = (char)cp;
			else if (cp < 0x800) { o[n++] = (char)(0xc0 | (cp >> 6)); o[n++] = (char)(0x80 | (cp & 63)); }
			else { o[n++] = (char)(0xe0 | (cp >> 12)); o[n++] = (char)(0x80 | ((cp >> 6) & 63)); o[n++] = (char)(0x80 | (cp & 63)); }
			break;
		default: o[n++] = c; break;
		}
	}
	if (**p != '"') { free(o); return NULL; }
	(*p)++;
	o[n] = 0;
	return o;
}

static inline skj *skj_value(const char **p, int depth)
{
	skj *v;

	skj_ws(p);
	if (depth > 32) return NULL;
	v = (skj *)calloc(1, sizeof *v);
	if (**p == '{' || **p == '[') {
		char close = **p == '{' ? '}' : ']';
		skj **tail = &v->child;

		v->kind = close == '}' ? SKJ_OBJ : SKJ_ARR;
		(*p)++;
		skj_ws(p);
		if (**p == close) { (*p)++; return v; }
		for (;;) {
			char *key = NULL;
			skj *e;

			skj_ws(p);
			if (v->kind == SKJ_OBJ) {
				if (**p != '"' || !(key = skj_string(p))) goto bad;
				skj_ws(p);
				if (**p != ':') { free(key); goto bad; }
				(*p)++;
			}
			if (!(e = skj_value(p, depth + 1))) { free(key); goto bad; }
			e->key = key;
			*tail = e;
			tail = &e->next;
			v->n++;
			skj_ws(p);
			if (**p == ',') { (*p)++; continue; }
			if (**p == close) { (*p)++; return v; }
			goto bad;
		}
	}
	if (**p == '"') { v->kind = SKJ_STR; if (!(v->str = skj_string(p))) goto bad; return v; }
	if (!strncmp(*p, "true", 4)) { v->kind = SKJ_BOOL; v->b = true; *p += 4; return v; }
	if (!strncmp(*p, "false", 5)) { v->kind = SKJ_BOOL; *p += 5; return v; }
	if (!strncmp(*p, "null", 4)) { v->kind = SKJ_NULL; *p += 4; return v; }
	{
		char *end;
		double d = strtod(*p, &end);
		if (end != *p) {   /* (b: written as a float, with a point or an exponent: 28.0 is a float, 28 an integer) */
			v->kind = SKJ_NUM; v->num = d;
			for (const char *q = *p; q < end; q++) if (*q == '.' || *q == 'e' || *q == 'E') v->b = true;
			*p = end; return v;
		}
	}
bad:
	skj_free(v);
	return NULL;
}

/* the value of an option string; a bare word (not JSON) becomes a string */
static inline skj *skj_parse(const char *s)
{
	const char *p = s;
	skj *v = skj_value(&p, 0);

	skj_ws(&p);
	if (v && !*p) return v;
	skj_free(v);
	v = (skj *)calloc(1, sizeof *v);
	v->kind = SKJ_STR;
	v->str = strdup(s);
	return v;
}

static inline skj *skj_get(const skj *o, const char *key)
{
	if (!o || o->kind != SKJ_OBJ) return NULL;
	for (skj *e = o->child; e; e = e->next) if (e->key && !strcmp(e->key, key)) return e;
	return NULL;
}

static inline bool skj_true(const skj *v)
{
	if (!v) return false;
	switch (v->kind) {
	case SKJ_BOOL: return v->b;
	case SKJ_NUM: return v->num != 0;
	case SKJ_STR: return v->str[0] && strcmp(v->str, "0");
	case SKJ_ARR: case SKJ_OBJ: return v->n > 0;
	default: return false;
	}
}

static inline long long skj_int(const skj *v, long long def)
{
	if (!v) return def;
	if (v->kind == SKJ_NUM) return (long long)v->num;
	if (v->kind == SKJ_BOOL) return v->b;
	if (v->kind == SKJ_STR) return atoll(v->str);
	return def;
}

/* the value as text: strings as they are, numbers and bools formatted */
static inline const char *skj_text(const skj *v, char *buf, size_t n)
{
	if (!v) return "";
	switch (v->kind) {
	case SKJ_STR: return v->str;
	case SKJ_NUM: if (v->num == (double)(long long)v->num) snprintf(buf, n, "%lld", (long long)v->num); else snprintf(buf, n, "%.17g", v->num); return buf;
	case SKJ_BOOL: return v->b ? "1" : "";
	default: return "";
	}
}

/* splits "key=value" of an option: the key in key[keyn], the value after the '=' */
static inline const char *skj_option(const char *opt, char *key, size_t keyn)
{
	const char *eq = strchr(opt, '=');
	size_t k = eq ? (size_t)(eq - opt) : strlen(opt);

	if (k >= keyn) k = keyn - 1;
	memcpy(key, opt, k);
	key[k] = 0;
	return eq ? eq + 1 : "";
}

#endif
