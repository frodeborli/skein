// SPDX-License-Identifier: MIT OR Apache-2.0
/* llama-greedy <model.gguf> <n> <prompt | ids:1,2,..>: llama.cpp's greedy decoding on the CPU, for comparisons (skein-std tests/GgufTest.php): {"prompt": [ids], "ids": [[best, second, top logit, gap] per step]}.
 * cc -O2 -I $LLAMA/include -I $LLAMA/ggml/include llama-greedy.c $LLAMA_BUILD/bin/libllama.so (.dylib on macOS) -Wl,-rpath,$LLAMA_BUILD/bin -o llama-greedy */
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv)
{
	llama_backend_init();
	struct llama_model_params mp = llama_model_default_params();
	mp.n_gpu_layers = getenv("NGL") ? atoi(getenv("NGL")) : 0;   /* NGL=99: on the GPU (a control: llama.cpp against itself) */
	struct llama_model *m = llama_model_load_from_file(argv[1], mp);
	if (!m) return 1;
	const struct llama_vocab *v = llama_model_get_vocab(m);
	int n = atoi(argv[2]), cap = (int)strlen(argv[3]) + 16;
	llama_token *toks = malloc(sizeof *toks * cap);
	int nt = 0;
	if (!strncmp(argv[3], "ids:", 4)) for (char *q = argv[3] + 4; *q && nt < cap; q += strspn(q, ",")) toks[nt++] = (llama_token)strtol(q, &q, 10);   /* ids:1,2,3: the prompt's tokens */
	else nt = llama_tokenize(v, argv[3], (int)strlen(argv[3]), toks, cap, false, true);
	if (nt < 1) return 1;
	struct llama_context_params cp = llama_context_default_params();
	cp.n_ctx = nt + n < 512 ? 512 : nt + n; cp.n_batch = cp.n_ubatch = nt < 512 ? 512 : nt; cp.no_perf = true;
	if (getenv("UBATCH") && atoi(getenv("UBATCH")) > 0 && (uint32_t)atoi(getenv("UBATCH")) < cp.n_ubatch) cp.n_ubatch = (uint32_t)atoi(getenv("UBATCH"));   /* UBATCH=512: a long prompt in parts of that many (one batch: its compute buffer on a GPU) */   /* the context the prompt and the tokens need, the prompt one batch */
	struct llama_context *c = llama_init_from_model(m, cp);
	if (!c) return 1;
	printf("{\"prompt\":[");
	for (int i = 0; i < nt; i++) printf("%s%d", i ? "," : "", toks[i]);
	printf("],\"ids\":[");
	struct llama_batch b = llama_batch_get_one(toks, nt);
	int nv = llama_vocab_n_tokens(v);
	for (int k = 0; k < n; k++) {
		if (llama_decode(c, b)) return 2;
		const float *lg = llama_get_logits_ith(c, -1);
		int best = 0, second = -1;
		for (int i = 1; i < nv; i++) if (lg[i] > lg[best]) best = i;
		for (int i = 0; i < nv; i++) if (i != best && (second < 0 || lg[i] > lg[second])) second = i;
		printf("%s[%d,%d,%.6g,%.6g]", k ? "," : "", best, second, lg[best], lg[best] - lg[second]);
		toks[0] = best;
		b = llama_batch_get_one(toks, 1);
	}
	printf("]}\n");
	/* freed before exit: ggml-metal asserts at exit that its residency sets are empty (an abort after the output otherwise) */
	llama_free(c);
	llama_model_free(m);
	llama_backend_free();
	free(toks);
	return 0;
}
