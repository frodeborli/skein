// SPDX-License-Identifier: MIT OR Apache-2.0
/* The plugin's own operations of convolutional models on ggml-cuda (vision.cu): what backend.cpp's translation records per node (Plan::vis_ops,
 * the custom node's userdata) and the one entry that runs a node on the backend's stream. Tensors are in libskein's order ([N, C, H, W]: W
 * contiguous), which is ggml's ne reversed. */
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

struct ggml_backend;
struct ggml_tensor;

enum { VIS_CONV2D = 1, VIS_GROUP_NORM = 2, VIS_UPSAMPLE = 3, VIS_ATTENTION = 4, VIS_LAYER_NORM = 5, VIS_LINEAR = 6, VIS_GEGLU = 7, VIS_ATTENTION_GRAD = 8, VIS_CROSS_ENTROPY = 9, VIS_CROSS_ENTROPY_GRAD = 10, VIS_CONV2D_GRAD = 11, VIS_BATCH_NORM = 12, VIS_BATCH_NORM_GRAD = 13, VIS_ERF = 14, VIS_LAYER_NORM_GRAD = 15, VIS_GELU_GRAD = 16, VIS_MATMUL = 17, VIS_COLSUM = 18, VIS_TO_BF16 = 19, VIS_TO_F32 = 20, VIS_ADAMW = 21, VIS_WIDEN = 22, VIS_GELU = 23, VIS_SUMSQ = 24, VIS_SOFTMAX = 25, VIS_SOFTMAX_GRAD = 26, VIS_VIEW_COPY = 27, VIS_RMS_DW = 28, VIS_ROPE = 29 };
/* VIS_WIDEN's source kinds (VisOp::C): an input's bytes as the host has them, widened on the device to the dtype ggml holds (Int32; Bool: Float32) */
enum { VIS_SRC_U8 = 0, VIS_SRC_I8 = 1, VIS_SRC_U16 = 2, VIS_SRC_I16 = 3, VIS_SRC_BOOL = 4 };
enum { VIS_W_F16 = 0, VIS_W_BF16 = 1, VIS_W_F32 = 2 };   /* (VIS_W_F32, widen round 11: a Float32 weight as it is, conv2d's staged path; exact: Float32 products, else TF32) */

struct VisOp {
	int kind = 0;
	bool copy = false;   /* VIS_WIDEN: this run's input is held widened already (src[1]): copied as it is */
	/* conv2d: srcs x [N, C, H, W] (Float32), w [O, C, KH, KW] (Float16 or BFloat16: wtype; the activation is rounded to it, the sums are Float32),
	 * bias [O] (Float32) or none; the result [N, O, Ho, Wo] (Float32) */
	int64_t N = 0, C = 0, H = 0, W = 0, O = 0, KH = 0, KW = 0, sh = 1, sw = 1, ph = 0, pw = 0, dh = 1, dw = 1, Ho = 0, Wo = 0;
	int wtype = VIS_W_F16;
	bool bias = false;
	/* packed: w is [O up to a multiple of 64][ceil(C / 16)][KH KW][16] in the 16-bit dtype (the channels in blocks of 16, zeros past C and O): the
	 * implicit kernel (no staged columns); else w as the model has it, [O][C][KH][KW]: the columns staged, the product cuBLAS's */
	bool packed = false;
	bool half = false;   /* conv2d_grad (widen round 13): w in BFloat16, dy and x's columns rounded to it, Float32 sums (the precision 'medium') */
	/* group_norm: srcs x [N, C, S] (Float32, S the product of the dimensions after C), weight [C], bias [C] (Float32) or none; the result of x's
	 * shape, through silu when `silu` (the fusion of silu(group_norm(x))) */
	int64_t S = 0, G = 0;
	float eps = 0;
	bool silu = false, weight = false;
	/* layer_norm: srcs x [N rows][D] (Float32), weight [D], bias [D] or none (the flags of group_norm's); eps */
	/* linear: srcs x [N rows][C] (Float32), w [O][C] (wtype); the result [N][O] (Float32) */
	bool sums16 = false;   /* linear and geglu: the product's sums in Float16 (option f16_sums) */
	/* geglu: srcs x [N][C] (Float32), w [O][C] (wtype), bias [O] (Float32) or none; h = x w^T + bias, the result [N][O / 2] = h[:, :O / 2] gelu(h[:, O / 2:]) */
	/* upsample: src x [N, C, H, W] (Float32); the result [N, C, H scale, W scale], each value repeated */
	int64_t scale = 1;
	/* erf (widen round 12): src x (Float32, contiguous), N elements; the result erf(x) (CUDA's erff, within 2 ulp) */
	/* colsum (compiler 4): src x [N rows][C] (Float32, contiguous); the result [C], the sum of the rows, each column's in row order in 8 parts */
	/* gelu_grad (widen round 13): srcs dy, x (Float32, contiguous), N elements; the result dy gelu'(x) (tanh_form: the tanh approximation's).
	 * (compiler 4) BFloat16 operands and result: io16 */
	bool tanh_form = false;
	/* adamw (compiler 4): srcs p, g, m, v (Float32, contiguous, N elements), the parameters [lr, b1, b2, eps, wd, 1 / (1 - b1^t), 1 / (1 - b2^t),
	 * s] (Float32); the result p's update; m and v updated where they are. ggml's OPT_STEP_ADAMW of the gradient g s (s: a clip's coefficient) */
	/* to_f32: src x (BFloat16, contiguous), N elements; the result x in Float32 (a saved activation's copy, widened where the backward reads it;
	 * the sources after the first only order it) */
	/* layer_norm_grad (widen round 13): srcs dy, x [N rows][D], weight [D] (Float32, contiguous); eps; the result one buffer [dx | dweight | dbias] */
	/* attention of many queries, no mask: srcs q [B, H, T, D], k [B, Hk, S, D], v [B, Hk, S, D] (Float32; H a multiple of Hk); the result
	 * [B, H, T, D] (Float32). q and k are rounded to Float16, the scores and the softmax are Float32, the weights rounded to Float16 for
	 * the product with v (Float16), summed in Float32 */
	int64_t B = 0, Hq = 0, Hk = 0, T = 0, Sk = 0, D = 0;
	float attn_scale = 0;
	/* q, k, v or the result as [B, T, H, D] (the layout a model has them in before its permute to heads first and after its permute back):
	 * the kernel reads and writes them there, no copy */
	bool q_rows_first = false, k_rows_first = false, v_rows_first = false, out_rows_first = false;
	bool dy_rows_first = false;   /* (attention_grad, widen round 14: dy, and its results with out_rows_first, read and written in that layout too) */
	/* (compiler 4) attention_grad: q, k, v and dy each as any view whose head dimension is contiguous: its strides in elements, of a batch, a head and a
	 * row (sb, sh, sr; sb 0: the layout the flags above give). A slice of a fused qkv product split into heads is read where it lies */
	int64_t lay[4][3] = {};
	/* (compiler 4) a BFloat16 copy of the result (layer_norm) or of the operand (colsum), written into src[y16_src] (a VIS_TO_BF16 node of that value,
	 * filled: its own pass is not run); y16_only: the Float32 result has no reader, only the copy is written */
	/* (compiler 4) softmax: src x [N rows][C] (contiguous; io16 2: BFloat16), the result (io16 4: BFloat16); z = x s + m: s src[sm_s] (one Float32,
	 * 0: none), m src[sm_m] (Float32, or BFloat16: sm_m16; 0: none) at row r = i1 + ne1 (i2 + ne2 i3) (sm_ne = {ne1, ne2}) element
	 * i1 ms[0] + i2 ms[1] + i3 ms[2] of its row. softmax_grad: srcs dy, y [N][C] (io16 2, 1: BFloat16), the result dx (4) */
	/* sm_st: src of the rows' max and 1 / sum (Float32, 2 a row: the forward writes them; 0: none). softmax_grad with sm_rec: srcs dy, x, the
	 * mask and scale (sm_m, sm_s), the statistics (sm_st), the forward's layout; y recomputed from them (io16 1: x BFloat16) */
	int sm_s = 0, sm_m = 0, sm_m16 = 0, sm_st = 0;
	int sm_os = 0;   /* (softmax_grad) src of a following scale applied as dx is written (one Float32: epilogue_scale()); 0: none */
	bool sm_os16 = false;   /* (and dx rounded to BFloat16 before it: the scale of the BFloat16 result) */
	bool sm_rec = false;
	int64_t sm_ne[2] = { 1, 1 }, sm_ms[3] = {};
	int y16_src = 0;
	bool y16_only = false, filled = false;
	/* (compiler 4) VIS_COLSUM: gelu_grad's pass in its prologue, as Inductor fuses GeluBackward into the bias gradient's sum (fuse_gelu_colsum()):
	 * src[gg_dy] and src[gg_x] are gelu_grad's operands (gg_io16: 1 dy BFloat16, 2 x), the column sum's operand is its result, written by this
	 * node as the gelu_grad node (filled) would; 0: none */
	int gg_dy = 0, gg_x = 0, gg_io16 = 0;
	bool gg_tanh = false;
	/* (compiler 4) a multi-tensor launch, as torch's fused AdamW and foreach norm: the last node of a group runs the work of every node of it
	 * (group: its nodes in order, itself last; group_ops: their VisOps), the others are filled (no pass of their own). group_together() keeps a
	 * group's nodes together at its last's place, which is valid as no node outside the group reads what a node of it writes */
	std::vector<ggml_tensor *> group;
	std::vector<const VisOp *> group_ops;
	/* (compiler 4) VIS_SUMSQ: one gradient's sum of squares, in the order the per-tensor path sums them (Tr::sumsq()), into one buffer T (in
	 * place: src[0] T as the node before left it, src[1] the gradient, Float32 or BFloat16 or Float16: io16 1 or 2). sq: elements n, its
	 * columns C (0: the whole as one row), the parts P, the sum's slot in T, the columns' sums' place in T, the parts' place, the count of sums
	 * (T[count] the total, which the node of sq_total adds in the sums' order) */
	int64_t sq[7] = {};
	bool sq_total = false;
	/* (compiler 4) a pointwise epilogue: src[epi_add] (of the result's size: Float32, or BFloat16 with epi16) added to the result as the kernel writes
	 * it (the add that read the result alone, fuse: epilogue_add()); 0: none. layer_norm_grad: added to dx */
	int epi_add = 0;
	bool epi16 = false;
	/* (compiler 4) attention: attn_lse, its rows' log-sum-exp (log2, the BFloat16 kernel's) written into src[3] (Float32 [B, H, T]) for its
	 * gradient; attention_grad: ag_fw, src[4] the forward's result o ([B, H, T, D] heads first; ag_o16: BFloat16) and src[5] that lse, so
	 * Dr = rowsum(dy o) is one pass and the probabilities' first pass (lse and Dr from the scores again) is not run, as FlashAttention-2's */
	bool attn_lse = false, ag_fw = false, ag_o16 = false, ag_o_rows = false;   /* (ag_o_rows: o as [B, T, H, D]) */
	bool out_packed = false;   /* (compiler 4) attention_grad: dq, dk and dv the slices of one [B, rows, (Hq + 2 Hk) D] (q, k and v came so) */
	bool attn_bf16 = false;   /* (compiler 4) attention and its gradient as FlashAttention under autocast: BFloat16 operands, Float32 sums and softmax, no scales */
	bool v_scale = false;   /* (compiler 4) attention and its gradient: v staged in Float16 times a power of two that puts its largest magnitude in range */
	/* attention_grad (the fused backward, widen round 7): srcs q [B, H, T, D], k and v [B, Hk, S, D], dy [B, H, T, D] (Float32, contiguous), causal or
	 * no mask; the result one buffer [dq | dk | dv | lse and Dr [B, H, T] | [B, Hk, 64] (the largest |dy|, in pieces)] (Float32): the fields of attention, Sk the keys S */
	bool causal = false;
	/* cross_entropy and its gradient (widen round 7): N rows of ce_V logits (Float32 or BFloat16), the targets as Float32 (below 0: a row that does
	 * not count); the mean over the rows that count, or the sum (ce_sum). The layouts of the results: vision.cu, cross_entropy() */
	int64_t ce_V = 0;
	bool ce_sum = false;
	/* (compiler 4) ggml's ROPE or ROPE_BACK as the plugin's (own_ropes(); gdn_slots.cu, skein_rope: ggml's arithmetic): srcs x, positions (Int32),
	 * freq_factors (Float32, or none); rope_io16 1: x BFloat16, read at element rope_xoff with the element strides rope_sx (of dimensions 1 to 3);
	 * the result Float32, and its BFloat16 copy into src[y16_src] (y16_only: that copy alone); rope_dims the rotated part, rope_neox (the halves;
	 * else pairs), rope_fwd (else the gradient) */
	int rope_io16 = 0, rope_dims = 0;
	int64_t rope_sx[3] = {}, rope_xoff = 0;
	bool rope_neox = false, rope_fwd = true, rope_ff = false;   /* (rope_ff: src[2] the freq_factors; the slots after the operands are fuse_bf16_casts()'s) */
	float rope_base = 10000.0f, rope_attn = 1.0f;
	/* conv2d_grad (widen round 11): srcs dy [N, O, Ho, Wo], x [N, C, H, W], w [O, C, KH, KW] (Float32, contiguous; conv2d's geometry fields); the result one
	 * buffer [dx | dw] (Float32). exact: Float32 products (else TF32, as ggml-cuda's Float32 products) */
	bool exact = false;
	/* matmul (widen round 14): srcs a [K, M] and b [K, N] in ggml's order (ggml_mul_mat's operands; Float32, or BFloat16 both: half), each a 2-D view
	 * whose K axis or other axis is the one with unit stride (a transposed view as it is: no copy); the result [M, N] (Float32) = a^T b. mm_ta: a's
	 * K axis has unit stride (cuBLAS transposes it), mm_lda its other axis's stride in elements; mm_tb: b's other axis has unit stride. M = O, N, K = C;
	 * exact: Float32 products (else TF32, as ggml-cuda's Float32 products) */
	bool mm_ta = false, mm_tb = false;
	bool out16 = false;   /* (half, operands already BFloat16: no rounding pass) the result [M, N] in BFloat16, the sums rounded once in the product */
	int64_t mm_lda = 0, mm_ldb = 0;
	/* (compiler 4) a batch of mm_batch such products (BFloat16 both, autocast's: an attention written out, its heads), the matrices of a and b
	 * mm_sa and mm_sb elements apart (mm_sa 0: one a for all), the result's M N apart: [M, N, batch] */
	int64_t mm_batch = 1, mm_sa = 0, mm_sb = 0;
	int64_t mm_ldc = 0, mm_sc = 0;   /* (a batch) the result's row and batch strides in elements, 0: O and O N (dense): a permuted layout its reader wants */
	/* (compiler 4) view copy: src a view of [vc_ne] with element strides 1, vc_s[0..2] (dims 1..3) from element vc_off of src[0]'s bytes; vc_es bytes an element */
	int64_t vc_ne[4] = {}, vc_s[3] = {}, vc_off = 0;
	int vc_es = 0;
	/* (compiler 4) the add of the product's reader in cuBLASLt's epilogue (fuse_matmul_adds()): mm_bias the source of a bias [M] added to each column,
	 * mm_acc the source of a value [M, N] added (beta 1); 0: none */
	int mm_bias = 0, mm_acc = 0;
	int io16 = 0;   /* (compiler 4, autocast) BFloat16 operands and results where set, else Float32. rms_dw: 1 dy, 2 x; gelu, gelu_grad: 1 dy, 2 x, 4 the result; attention and its gradient (attn_bf16 only): 1 q, k, v and dy, 4 attention's result, 8 the gradient's dq, dk and dv BFloat16 values (held in Float32), 16 those stored as BFloat16; colsum: 1 x */
	/* batch_norm (widen round 11): srcs x [N, C, S], weight [C] and bias [C] or none (Float32); the result [y | mean [C] | biased var [C]]. Its
	 * gradient: srcs dy, x, weight, mean, var; the result [dx | dweight | dbias]. N, C, S, eps, weight, bias */
};

/* whether the implicit convolution kernel takes this geometry */
extern "C" bool skein_vision_conv_implicit(int64_t KH, int64_t KW, int64_t sh, int64_t sw, int64_t dh, int64_t dw);

/* whether vision.cu has the attention kernel for this head dimension (q, k and v alike) */
extern "C" bool skein_vision_attention_has(int64_t D);

/* whether vision.cu has the fused attention backward for this head dimension (q, k and v alike) */
extern "C" bool skein_vision_attention_grad_has(int64_t D);

/* frees vision.cu's scratch buffers and cuBLAS handles (the plugin's shutdown) */
extern "C" void skein_vision_shutdown(void);

/* runs node t (its srcs and its result on the device) on the backend's stream, not waited for; 0 on success */
extern "C" int skein_vision_run(ggml_backend *be, const VisOp *op, const ggml_tensor *t);
/* (widen round 12) the scratch memory an operation asks for while it runs, outside the graph's: its parts in the device's one buffer, kept and shared
 * by every plan (a plan holds the largest of its operations') */
enum { VIS_SCRATCH_SLOTS = 7 };
extern "C" size_t skein_vision_scratch_need(const VisOp *op);
/* (compiler 4) n narrow integers (or Bool) of kind (VIS_SRC_*) from host memory into dst, device memory of ggml-cuda, widened there (Int32;
 * Bool Float32): the bytes over the bus, not the widened values. Synchronous. false: dst is not device memory (nothing done) */
extern "C" bool skein_vision_widen_set(void *dst, const void *host, int64_t n, int kind);
