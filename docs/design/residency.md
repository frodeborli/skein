# Residency: where a tensor lives between the times it is read

Status: **proposal** (compiler round 19, 2026-12-24). Nothing here is built. It is written for review; section 11 lists what is
left for Frode and the coordinator to decide.

## 1. The principle

Frode, 2026-12-24: "everything can be on disk, unless it is needed frequently or unless it takes too much time to fetch from disk.
The ladder should be: keep on disk, then host, then vram." And: "we don't have to leave vram on the table when we know it isn't
needed for anything else."

So the question Skein asks about a tensor flips. Today it is "this is a weight, so it goes on the device, unless a rule keeps it
out" (round 67's lookup-only tables, `reside()`, a plan that does not fit). It becomes "this stays where it is cheapest to keep,
and moves up only for a measured gain". There is no configuration: no names, no sizes, no per-model lists. It is a rule of the
graph and of measured costs.

## 2. The tiers

| Tier | What it is | Costs to hold | Costs to leave |
|---|---|---|---|
| 0 **file** | the tensor's bytes in a mapped file: the model file, or a file Skein wrote in its cache (section 7) | nothing that is ours: page cache, which the kernel takes back by itself | nothing: no write-back, `MADV_PAGEOUT` at most |
| 1 **host** | anonymous host memory: a copy, a converted form (dequantised, widened), pinned staging memory | process memory, counted against the cgroup's limit | freeing it; a copy that no file holds must be written to the spill directory first |
| 2 **device** | a device's own memory | the device's memory | freeing it when a lower tier still holds the bytes, else a download |

Three things follow from the table and must hold everywhere figures are reported:

- **A tier-0 tensor is not anonymous memory.** `memory()`, the memory gate and `host_memory_left` count it as *mapped*, apart
  from host bytes. Only tier 1 counts against the process limit. (Today `weights_in_place_drop.phpt` already reports "mapped
  pages in memory"; the same split goes into `memory()`.)
- **A device in host memory** (ggml-cpu, unified memory) has no tier 2 apart from tier 1. For it the ladder has two steps:
  mapped, or copied/converted. That is what archs rounds 8-10 built (weights read in place); it becomes the general case rather
  than a special path.
- **A tensor with no file** (made by the script, a trained parameter, state) starts at tier 1. Its tier 0 exists only if Skein
  writes one (a spill, a checkpoint). State is never demoted by dropping it; that rule of `project.md` stays.

## 3. What is measured

The planner already remembers, per device, a product rate and the host link's rate both ways (`probe_link`, keyed by the device
fingerprint). The ladder adds, with the same remember-and-revise scheme:

- **file read rate, cold:** bytes a second for pages not in the page cache, per file system the file is on (keyed by `st_dev`),
  measured on first use by timing a read of pages `mincore()` says are absent. Sequential and scattered (row-sized) separately:
  on a spinning or network disk they differ by orders of magnitude, on NVMe little.
- **file read rate, warm:** bytes a second from the page cache (a memory copy; near the host's copy rate, measured, not assumed).
- **host to device, device to host:** as today.
- **what a run reads of each tensor:** counted, not guessed. Per captured tensor and per plan: runs, and bytes read a run. A
  product reads the whole operand. A take reads its rows. A product with chosen experts reads the chosen experts. The lookup
  front already counts rows and bytes per table (`LookupFront::Table`); the same counters go on every partial read.
- **how often the plan runs:** runs a second over a recent window, per graph (the project has `runs` already).

Before the first run there are no counts. The first plan uses the graph's own structure: a read through a take with indices
from the inputs is charged its rows, everything else is charged whole, and the run rate is taken as "as often as the graph is
asked". After the first runs the counts replace the estimate, and the plan is made again if the placement they give is better by
more than the cost of moving (the same 10% rule the planner uses between candidate plans).

## 4. The rule

For each tensor T and each tier t the plan could serve it from, the cost a run pays is

    serve(T, t) = bytes_read_per_run(T) / rate(t -> where the reading operation runs)  +  fixed cost of the hop

and tier t+1 is worth taking when

    (serve(T, t) - serve(T, t+1)) * runs_expected  >  move_cost(T, t -> t+1)

with `move_cost` the one-time read or upload. `runs_expected` is the measured run rate times a horizon; the horizon is the one
number in this rule that is a judgement (see section 11).

Two orderings come out of this and replace today's special cases:

1. **Need** (the ladder going up). A tensor whose every read a run could not afford from below is promoted first. A layer's
   weight read whole every token is the obvious case: served from the file it would cost the file's size over the cold rate a
   token.
2. **Room** (Frode's nuance). Free device memory and free host memory are a cache. After need is met, what is left is filled
   with the tensors of largest `saving per run * run rate / bytes`, until the room is used or nothing gains. Nothing is left
   unused "to be safe": the eviction rule below takes it back cheaply.

Because tier 0 costs nothing to leave, promoting a file-backed tensor into free room is never a risk to memory, only a one-time
copy. That is why the default can be "fill what is free" without a knob.

## 5. Eviction: giving room back

Who asks: a lease that does not fit (another graph of the project, another project on the device), a cap (section 8), the
cgroup's limit for tier 1, or a plan made again because the counts changed.

What goes first, in order:

1. tensors promoted for **room** (rule 2 above) before tensors promoted for **need**;
2. within each, the smallest `saving per run * run rate / bytes` first: the one whose absence costs least a second;
3. rank and last use as `project.md` has them, between graphs.

Where it goes: one tier down, to the lowest tier that still holds the bytes. A tensor whose file is mapped is dropped (freed on
the device, nothing written: this is today's `SK_RESIDE_DROP`). A tensor with no file goes to host, and from host to the spill
directory only when host memory is asked for too.

Granularity: **per tensor, not per graph.** `project.md` rule 5 evicts whole graphs' weights; the plugin's weight memory is one
buffer per plan (`WBuf`), which is why. The ladder needs single tensors to move. That is the main piece of engineering in the
ggml plugin: weight memory in several buffers (per tensor above a size, small ones grouped), so that one can be freed. Round
19's fix (a count of readers per tensor of a buffer) is a first step in that direction, not the mechanism.

Keeping a demotion cheap: a demoted tensor keeps its place in the plan as a tensor *served from below*: the operation that reads
it gets its bytes the way a host input arrives (whole, or the rows of this run). No recompile when the transport is already in
the plan; see section 6.

## 6. Transport: how a lower tier serves a read

The decision (which tier) and the transport (how the bytes arrive) are separate. The transports that exist:

- **the row gather on the host** (round 67's front, and the planner's host stage): a take's rows are copied from the table and
  sent as an input. This stays, as the general way any lower tier serves a partial read. It is generalised to indices computed
  from the inputs alone (the architecture agent builds that for qwen4exp's n-gram table) and to chosen experts (the gather of
  whole expert blocks by the router's indices).
- **whole-tensor streaming:** a weight too big for the device is sent for the run and freed after (or kept while room lasts).
  Today such a plan is refused or split across devices; streaming is one more candidate the planner prices. A product over a
  weight that does not fit at all is run in row blocks of the weight (the product is separable over the weight's rows), each
  block uploaded, multiplied, freed.
- **read in place** on a host-memory device: the mapping is the operand.

Embedding tables under this design, since Frode asked whether their special handling can go: **yes.** A table read by takes
alone is charged its rows, so the file tier serves it at almost no cost, and it goes up only into free room. A tied table, also
read whole by the LM-head product every token, is charged whole by that read and is promoted by need like any layer; no
exclusion is written anywhere. What is deleted once the ladder decides: `pl_lookup_only()`'s exclusions as a *decision* (its
analysis of "which reads are partial" stays, as an input to the cost), the option `lookup_tables: "device"`, and
`Generator::embedInGraph` (deprecated since round 68).

## 7. The file tier's layout

Frode: "One factor might be if on-disk memory layout is bad. Ideally skein could then transform the memory layout on disk cache
and mmap that instead."

What exists: the fold cache (`core/src/fold.cpp`) writes derived weights to `<cache dir>/fold/<hash>.bin`, maps them
read-only, keys them by the source files' records (path, size, modification time), and sweeps files whose source is gone or
changed.

What the ladder adds: tier 0 is "the best file Skein has for this tensor", not "the model file". When the way a run reads a
tensor is served badly by the file's layout, Skein writes a re-laid-out copy into the same cache once and maps that. Cases:

- a block-quantised format every read has to convert, where the converted form is what tier 1 would hold anyway: the converted
  file is then a tier-0 form of it, and host memory holds nothing;
- a weight stored transposed or interleaved relative to how the product reads it;
- a table whose rows are read scattered, stored so that a row crosses pages or is not aligned;
- a tensor split over files.

Decided by the same inequality: one-time cost (the time to write, and the disk bytes against the budget below) against the
saving a run times the runs expected. A conversion that only saves host memory (the first case) is priced by what that memory is
needed for: it is taken when tier 1 is under pressure, not otherwise.

The cache's disk budget, which the fold cache does not have today:

- a ceiling on `<cache dir>` as a share of the file system's free space when the cache is opened (proposed: it may use up to
  half of what is free, and never brings free space under 10% of the file system); measured, not a fixed size;
- least-recently-mapped files go first when a new file does not fit; a file mapped by a live process is never removed;
- the sweep (source removed or changed) stays as it is and runs before eviction by age;
- a file that cannot be written (no room, read-only directory) is not an error: the tensor stays served from the original.

## 8. Memory caps (the approved model, placed here)

Nothing is set by default. Skein uses what each device has free and what the process may take (`host_memory_left`), runs,
measures what the run really took, and plans again if it was over. A cap, when the user sets one, is only a ceiling on that
measurement: it does not make the planner aim for it. Splitting a model across devices happens when something does not fit a
tier it needs, not to meet a budget. Under the ladder a cap is simply one more asker in section 5.

## 9. What is reported

Per tensor group, `memory()` and the placement report say where the data is now and what will move it (the approved wording):
"7.15 GB mapped from model.gguf (read from there: 12 rows a run)", "2.4 GB on ggml-cuda:0 (in free room: goes back to the file
when asked)", "1.1 GB on ggml-cuda:0 (needed there every run)". Mapped bytes are a column of their own, never added to host
bytes.

## 10. Order of work (each step measured before and after, each with its test)

1. The counters: bytes read a run per captured tensor, for whole reads and partial reads alike; reported. No behaviour changes.
2. The file-rate probe (cold and warm, sequential and scattered), remembered beside the link rate.
3. The ladder as the decision for tables read by takes: `pl_lookup_only` becomes an input to the cost; the tied table is
   promoted by its product's read; the `lookup_tables` option and `embedInGraph` go. Gate: the memory gate's lookup rows and the
   decode benchmarks do not move.
4. Promotion into free room and per-tensor demotion on ggml-cuda (weight memory in several buffers). Gate: a second model loaded
   beside the first takes the room without a refused run, and the first model's steady-state speed is what it was before.
5. Rarely chosen MoE experts: the expert gather as a transport, experts promoted by how often the router picks them.
6. Streaming a weight that does not fit (whole, then in row blocks).
7. The memory-cap model (section 8) on top of 1-4.
8. Re-laid-out files and the cache's disk budget.

Steps 1-3 change no memory layout in the plugins and can be gated one at a time. Step 4 is the large one.

## 11. Open questions

1. **The horizon** in section 4: how many runs ahead a promotion may count on. Proposed: the number of runs the graph has done
   since it was made, at least one (a graph that has run a thousand times is expected to run a thousand more; a one-off pays
   only for itself). It needs no setting, but it is a judgement.
2. **Cold starts.** With everything at tier 0 and promotion by measurement, the very first run of a model is served from the
   file. Proposed: the first plan promotes by the structural estimate of section 3 before the first run, so a layer's weights
   are on the device before token one as today; only what the structure says is read partially waits for counts.
3. **How fast to react.** Counts change (a router starts picking other experts). Proposed: re-rank at safe points only, and move
   at most what one run's time pays for, so a run never stalls on a reshuffle.
4. **The disk budget's numbers** in section 7 (half of free space, 10% floor) are placeholders for a rule Frode should be
   comfortable with: this is the one place Skein writes large files on its own.
5. **Other backends.** The ladder's decision is in the core; per-tensor demotion needs the plugin's part. Backends without it
   keep whole-plan residency (`plan_reside`) and are simply offered coarser moves.
