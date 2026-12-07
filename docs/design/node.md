# skein-node: stages on another machine (round 104)

`skein-node` (tools/skein-node) serves the devices of its machine to a libskein elsewhere. A placement can put whole stages of a graph there: the
stages compile on the node with its own plugins (all of Skein's kernels, not a remote ggml graph), keep their weights and slot state there, and
each pass sends only activations, token ids and control. It replaces ggml-rpc for pipeline stages on another machine.

    # on the node (black)
    SKEIN_PLUGIN_PATH=.../libskein-backend-ggml.so skein-node --secret ~/.config/skein/node.secret --models /data/models \
        --listen 192.168.10.15:7341 --name black --memory 46G
    # on the client
    SKEIN_PLUGIN_PATH=.../libskein-backend-ggml.so:.../libskein-backend-node.so SKEIN_NODE=192.168.10.15:7341 \
        SKEIN_NODE_SECRET=~/.config/skein/node.secret php app.php

The node's devices then appear as devices of the backend `node`: `node:black/ggml-cuda:0` in a project's devices, a Generator's `devices`,
`pins`; explain() and a pipeline's stats name them. They are never a default target (like ggml-rpc's): a placement uses them where named.

## Security

- **Authenticated, not encrypted.** A client proves it knows the shared secret (HMAC-SHA256 of a nonce the node sends; the secret file holds at
  least 16 bytes). The link itself carries activations and results in the clear: run it on a network you trust, or under a tunnel (ssh -L,
  WireGuard). TLS is not implemented yet.
- **Binds to 127.0.0.1 by default.** Nothing listens on other interfaces unless `--listen` says so.
- **Weight files only from `--models` directories** (required). A client names a file by its path, size and a hash of sampled blocks; the node
  uses it only where the file's real path (symlinks resolved) is inside one of those directories, else looks there for a file of that size and
  hash, else refuses with an error naming the rule. Without this, anyone holding the secret could read any file the node's user can, by
  computing on it and reading the results back.
- **A memory budget** (`--memory`): the plans and tensors of all clients together; a compile or a run past it is refused (SK_E_OUT_OF_MEMORY).

## What crosses the link

- **Once per stage:** the program (steps, attributes, sizes) and, per captured tensor, the identity of the file it is a view of (path, offset,
  size, sampled hash: 1 MiB head, 14 strided 64 KiB blocks, 1 MiB tail; cached on both sides by path, size and modification time). Weights are
  never sent; a file the node does not have is an error naming it. A small table made in memory (not a view of a file) may go as bytes, up to
  64 MB (`SKEIN_NODE_MAX_INLINE`, `--max-inline`). (ternary round 5) A weight libskein folded (a part of the graph computed once from weights and constants, such as
  Qwen3.5's reordered value heads: core/src/fold.cpp) goes as its recipe: the part's program and the file identities of the weights it reads;
  the node computes it from its own files (`sk_program_evaluate`, the same bits) and keeps it per recipe. No cache files are needed. `SKEIN_NODE_VERIFY_WEIGHTS=1` with `--verify-weights`: the whole file is hashed too.
- **Per pass:** the plan's id, the inputs (bytes, or the ids of tensors that stay on the node: slot pools, a previous pass's results), the
  scalars; back: the results the client reads (bytes when they are host memory there), or ids of results kept on the node.
- **Pipelining:** a node device takes several runs in flight (`sk_backend_device.max_in_flight`, `SKEIN_NODE_IN_FLIGHT`, default 4): the
  next run is sent while the node computes this one, and the node runs them in order. (A pipeline stage's batcher still has one pass in flight.)

## Failure

Heartbeats every `SKEIN_NODE_TIMEOUT`/10 seconds (default timeout 15 s). A node whose connection breaks, or that leaves the heartbeat
unanswered for the timeout, is gone: every call in flight fails with SK_E_DEVICE ("the node black (host:port) is gone: ..."), and so does every
later call, at once. There is no reconnecting yet: a new process connects again. On the node, a client that sends nothing for `--timeout`
seconds is dropped and everything it held is freed.

## Placement

The node's devices are measured like local ones: the link by transfers through the backend (probe_link: host to the node's device and back),
the devices' speeds by the probe programs compiled and run on the node. The round 103 trial and the pipeline placement then choose local,
remote or a pipeline over both with the hand-over over the measured link.

## Limits

One node per process (`SKEIN_NODE`); one connection per client; no TLS; no reconnect.
