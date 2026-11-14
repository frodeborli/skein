# Two ideas from Frode's accelerator design (not implemented)

Recorded in round 16, after "format conversion at the edges" was adopted (a stream carries its format; casts are absorbed into the operation that
loads or stores it). These two are for later.

## 1. Resumable jobs with progress state

A run today is all or nothing: `compute()` either finishes or fails, and a placement's stages hand tensors over without anyone being able to
stop, look or move the work in between.

The idea: a job is a sequence of checkpoints — after each stage of a placement, and inside a long stage after each chunk (a prefill chunk, a
block of layers, a speculative round). At a checkpoint the job's state is small and explicit: the tensors crossing the boundary (activations,
updated caches by reference, recurrent states) plus "next: stage s, chunk c". With that:

- **failover for skein-node:** when a node on the LAN disappears, the job resumes from the last checkpoint on another device, instead of
  restarting the request. Key-value caches that lived on the lost node are rebuilt from the tokens (the cost is the lost node's share of the
  prefill).
- **GPU sharing:** a scheduler can interleave jobs at checkpoints (a long prefill yields to a decode step of another request) without
  preemption inside kernels.
- **progress reporting:** "stage 3 of 5, chunk 12 of 40" is the checkpoint counter; a waiter (PHP fibers) can show it and cancel at the next
  checkpoint.

What it needs: placement already knows the stage boundaries and hand-over tensors; chunks would become a first-class loop in the plan
instead of a loop in skein-std's Generator. Checkpoints cost a synchronisation each, so their spacing is a plan parameter (milliseconds of
work), not every operation.

## 2. A "descriptor" plugin tier

Today a backend plugin receives whole programs and compiles them itself (ggml graphs; formerly also ONNX Runtime and IREE graphs), and libskein's own fusion is the
plugins' fusion passes (the ggml plugin's patterns). The long-term target is the reverse:

- a minimal device plugin executes only **fused element programs** (a straight-line program of elementwise operations over a few inputs,
  with reductions along one axis) over **strided or tiled ranges**, plus **products** (matrix-vector and matrix-matrix tiles), where every
  operand and result carries a **format descriptor**: dtype, block format (Q8_0, Q4_K, Q8_1 ...), strides, tile shape;
- libskein does the rest: fusion (which elementwise steps become one element program), tiling, the order of the tiles, scheduling across
  devices, and the format conversions on load and store (the descriptors say what to convert; a cast never becomes a pass of its own).

Why: a new device (a Mac's Metal, an NPU, a LAN node, an FPGA) would need a small kernel set rather than a graph compiler, and every device
would get the same fusion decisions, so the numerics of a model would not depend on each plugin's pattern matching. The contracts already in
place (each named operation's decomposition and tolerance, the Q8_1 definition) are what such element programs would be checked against.

Order of work, when it is taken up: an element-program format (a few dozen opcodes, Float32 compute, descriptor-typed loads and stores) and a
reference executor first; then libskein's fuser emitting it from the primitives; then one real device (Vulkan compute or Metal) as the first
descriptor plugin, compared node for node and in GPU time with the ggml plugin on the same models.
