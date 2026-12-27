# Residency: where a tensor lives is Skein's decision, by measured need

Frode's ladder (2026-12-24): disk, then host, then a device, each tier by what a tensor costs to fetch against how often it is read, and
free memory on a device is used as a cache. A user builds models and never moves data. This note covers the step that is missing today:
a tensor in host memory that a one-device plan reads (and writes) on every run.

## The bug it fixes

`Trainer::resume()` loaded the checkpoint into host tensors. The weights and AdamW state are inputs of every step (and the updates are
written back into them), so each step uploaded them and downloaded the new values: 17.5 ms/step before save(), 31 ms after resume(), the
losses right. Nothing noticed. The Trainer constructor's `->to($device)` and `placed_like()` are the same repair done by hand in
skein-std, one caller at a time.

## What exists

* The plan reads a captured tensor that is already on its device where it is (`in_place_w`, cleanup 10) and keeps it there while it
  is pinned (`g_tensor_reside`, `GT::pins`). A captured host weight is uploaded once, at compile. Neither crosses the link per run.
* A table that is only looked up in stays in host memory (`mapped_params`, `lookup_front`): the opposite direction, decided by the same
  kind of figure (rows read against the whole table). It stays as it is.
* The figures: the device profile and `placement-learned.json` give the link's measured rate (`link_up_mbps`, `link_down_mbps`), the
  project knows each device's budget and what is held (`held_on`, `project_make_room`), and a plan reports `run_input_copies` and
  `run_result_reads` per run.
* What is missing: a *bound input or destination* is a host tensor the plan uploads (or downloads) at every run, and no one counts it.

## The rule

A bound tensor that crosses the link on every run becomes resident on that device.

1. **Count.** The core keeps, per context, a ledger of the host tensors bound to runs of a plan on a device: its identity (below), bytes,
   runs it was uploaded in (as an input) and downloaded in (as a destination, a result written into it). A new batch is a new tensor every
   run and never reaches the threshold; weights, optimizer state, a KV cache, an Rng counter do.
2. **Promote** when it was bound in two runs in a row, and the crossing it costs per run is a meaningful share of the run: the binding makes
   the device copy and times it (the real figure for that tensor, not a profile's), and keeps the copy as the tensor's memory when
   copy time x directions (1 for an input, 2 for a destination the run writes back) x 16 is at least the run's own time (that run's backend time,
   not the running average, which carries the first runs' compile and allocation), and the device has room in its budget for it (the project's
   cap, else the card's free memory). 16 is the one policy constant: a crossing under 1/16 of a run is inside the run-to-run noise (about
   6%) and gains nothing a measurement could show; above it, it is a cost the run pays every time. Nothing is configured.
3. **Home.** The device copy is the tensor from then on, in place: the caller's `Tensor` object stays, its buffer is device memory. A write
   by a plan goes there; a read from PHP (`toString()`, `to(CpuDevice)`, `jsonSerialize()`) goes through the buffer's host copy that
   ext-buffers already keeps for device buffers (`buffers_register_host_access`, invalidated by device writes).
4. **Demote** when another plan, model or the cap needs the room: `project_make_room` takes the promoted tensors first (least crossing saved
   per byte first), downloads them, and gives the buffer its host memory back. A tensor the user placed on a device is never moved.
5. **Which tensors.** Only ones the user left on the host. A tensor already on a device stays where it is. Captured weights are not in the
   ledger (uploaded once). A lookup-only table is not (it never crosses whole). A plan on the host (ggml-cpu, reference) promotes nothing.

## One owner

The ledger, the rule and the demotion live in the core's placement/memory code (`project.cpp` for the budget and demotion,
`run.cpp` where a run's bindings are prepared, where it already decides copies to read inputs). skein-std does not move a tensor. What
a binding supplies is only (a) a stable identity for a bound Buffer, (b) one call: "make this buffer's home device D" and its reverse.

## What has to be built outside the core

* ext-buffers: `buffers_buffer_rehome(buffer, device, data, deleter)`, a Buffer keeps its object identity and changes its storage (device
  memory, with the host-copy mechanism), and back. `BUFFERS_API_VERSION` 5. A host copy of a rehomed buffer is dirty-tracked already.
* The binding passes the Buffer's identity in the binding (a new field of `sk_binding`), and implements the rehome call of the host API.

## Tests (red first)

1. Parameters made on the host, trained on one GPU, never moved by the user: after the first steps the plan's `run_input_copies` is the batch's
   only; the Parameters' buffers are on the device.
2. `resume()` with `placed_like()` reverted: the same.
3. A lookup-only table stays in host memory (the existing lookup tests stay green).
4. Demotion: a second model that needs the room pushes a promoted tensor back, tokens equal.
5. A write from PHP into a promoted tensor is seen by the next run, and a plan's write is seen by `toString()`.

## Open

* Whether the count should wait for two runs or one: one is enough where the same buffer is bound twice in a row, but a first run of
  a graph binds the model's weights once and then never again (inference through captured tensors): two runs.
* A destination that is also an input of a placed plan on another device: the promotion follows the plan's `inputs[k].device`
  (what `Trainer::settle()` reads today); `settle()` goes when this works for several devices.
