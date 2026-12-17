# qwen4-35b-a3b

Qwen4-35B-A3B — a sparse MoE with 3B active parameters out of 35B, plus a 20B
n-gram embedding table and a 2B MTP draft head — served locally by llama.cpp
on port 8085 with MTP speculative decoding. The weights are ggml-org's GGUF
build, the one the Qwen4 launch blog points llama.cpp users at — or it runs on
a cloud GPU via spinloop cloud. Everything lives in the
[`Spinloop`](Spinloop) in this directory: there is no `preset.ini`. Each
engine option is a `PARAM`, rendered into the `llama-server` command in
llama.cpp's own dialect — `fa` becomes `--flash-attn`, `ngl` becomes
`--n-gpu-layers`, and so on. `PARAM hf` names the model in place of a
`MODEL`: `serve` (and `cloud deploy`) read it the way they read a preset's
`hf`, so a Spinloop with no preset file at all still deploys what it serves.

The architecture is a hybrid: 40 layers laid out as 10 × (3 × Gated
DeltaNet + 1 × Qwen Sparse Attention), each followed by MoE (256 routed
experts, 8 activated, plus 1 shared). The QSA layers carry the growing KV
cache; the linear-attention layers hold a small fixed state. On top sits the
PLE n-gram embedding — 128 × 160,003,584 parameters reading 16 rows per
token — and a 1-layer multi-token-prediction head for speculative decoding.
The model is multimodal, but this config is text-only.

- Model: `ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M` (32.9 GB download; about
  21 GB resident — the PLE table lazy-loads from disk)
- Context: 128K tokens (`CONTEXT 128K`) — native max 1048576
- Output: 64K (`OUTPUT 64K`)
- KV cache: q8 for both keys and values
- MTP speculative decoding is on, 3 draft tokens — the blog's setting
- Vision projector (mmproj) is off: text-only; the repo ships a 614 MB
  Q8_0 mmproj that `-hf` would otherwise download
- No `PARALLEL` line: MTP doesn't support parallel sequences

## Run

```sh
spinloop serve              # from this directory; reads ./Spinloop
spinloop serve --dry-run    # print the llama-server command without running it
```

`spinloop serve` builds the command from the Spinloop's PARAMs, so it runs
equivalently to (with `--ctx-size` and the bind set by the Spinloop):

```sh
llama-server \
  --hf-repo ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M \
  --no-mmproj --n-gpu-layers 99 --flash-attn on --jinja \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --repeat-penalty 1.0 --presence-penalty 0.0 \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --alias qwen4-35b-a3b --ctx-size 128000 \
  --host 127.0.0.1 --port 8085
```

On first run `llama-server` downloads the `Q4_K_M` weights (3 shards,
32.9 GB) and the `mtp-Qwen4-35B-A3B-Q4_0.gguf` sidecar (1.09 GB) into the
llama.cpp cache (`~/.cache/llama.cpp`) and then starts serving. The sidecar
is found automatically: with `--spec-type draft-mtp`, llama.cpp looks for an
`mtp-`-prefixed GGUF in the same repo whose quant is closest to the model's
tag — Q4_0 for Q4_K_M. The main weights are converted with `--no-mtp`, so
the draft head lives only in the sidecar.

### Check it's up

```sh
curl http://127.0.0.1:8085/v1/models
```

## Memory

Sized for a 32 GiB Apple Silicon machine, where the GPU can use about 29 GiB
(`sysctl iogpu.wired_limit_mb` reports 29696). The figures below are estimates
from the model's config and file size, not measurements.

The headline item is the PLE n-gram table: 128 × 160,003,584 parameters at
IQ4_NL, about 11.5 GB inside the GGUF. Under the default `--lazy-mode auto`
it lazy-loads from disk and is not resident in RAM, so the 32.9 GB download
leaves about 21 GB resident.

Only 10 of the model's 40 layers keep a KV cache that grows with context —
every fourth layer is a full-attention QSA layer, the rest are
linear-attention layers with a small fixed state. At q8 the KV cache costs
about 11 KB per token (10 layers x 2 KV heads x 256 head dims x 2 for K and
V x 1.0625 bytes). The QSA indexer keeps its own smaller per-token key cache
on top of that.

| Part | Size |
|---|---|
| Q4_K_M weights, resident | about 21 GB |
| PLE n-gram table, IQ4_NL | about 11.5 GB on disk, lazy-loaded, not resident |
| MTP Q4_0 draft sidecar | about 1.1 GB |
| KV cache, 128K tokens at q8, plus the indexer's key cache | about 1.5-2 GB |
| MTP draft context, 1 layer | about 0.15 GB |
| Linear-layer state, per slot | about 0.1 GB |
| llama.cpp compute buffers | about 1-2 GB |
| Total resident | about 25-26 GB |

That leaves 3-4 GB for macOS and other apps — the tightest of the local
configs, since Q4_K_M is the larger quant and the MTP sidecar adds its own
weight. If it doesn't fit, `Q2_K` (27.9 GB download, about 16 GB resident)
trades quality for room, or lower `CONTEXT`. 160K would add about 0.4 GB of
KV cache and 256K about 1.4 GB. The model natively supports 1,048,576 tokens
of context — far beyond this machine: at 11 KB per token the KV cache alone
would cost about 11 GB per million tokens.

Because there is no `PARALLEL` line, the server runs a single slot and queues
the rest. Subagents still work, but several running at once are served one
after another. The slot also holds the cached prompt of one conversation at a
time, so switching between the parent agent and a subagent can mean
reprocessing the parent's prompt.

## What the PARAMs do

- `hf` — model repository and quant tag, fetched from Hugging Face. The repo
  ships Q2_K, Q4_K, Q4_K_M and Q8_0; the launch blog's headline mentions a
  Q6_K, but no such file is in the repo.
- `no-mmproj` — skip the vision projector that `-hf` downloads automatically.
  This model is multimodal — the repo carries a 614 MB Q8_0 mmproj — but this
  config serves text only. Drop the line to enable vision.
- `ngl = 99` — offload all layers to the GPU. Lower it (or drop it) for
  CPU-only or limited VRAM.
- `fa = on` — flash attention, which also keeps the quantised KV cache an
  option.
- `jinja` — use the model's built-in chat template, written bare because the
  flag takes no value. Required for Qwen tool calling to work correctly.
- `temp = 1.0`, `top-p = 0.95`, `top-k = 20`, `min-p = 0.0`,
  `repeat-penalty = 1.0`, `presence-penalty = 0.0` — Qwen's recommended
  sampling parameters for *thinking* mode (the model's default). llama.cpp's
  own defaults differ, so they are set explicitly here rather than left
  implicit. Non-thinking mode wants a different set: `temp = 0.7`,
  `top-p = 0.80`, `top-k = 20`, `min-p = 0.0`, `presence-penalty = 1.5`,
  `repeat-penalty = 1.0`, with thinking disabled per request
  (`enable_thinking: false` is a chat-template kwarg, not a server flag).
  The model card also defaults `reasoning_effort` to "high" and keeps the
  reasoning trace across turns (`preserve_thinking`, on by default) — both
  are per-request chat-template kwargs the harness passes, not server
  settings.
- `spec-type = draft-mtp` — speculative decoding with the model's
  multi-token-prediction head. The Qwen4 blog reports +22% generation on
  Apple Silicon with the Q4 quant; `llama-server` logs the acceptance rate.
- `spec-draft-n-max = 3` — how many draft tokens the head proposes per step;
  the blog's setting.
- `cache-type-k = q8_0`, `cache-type-v = q8_0` — q8 KV cache. Only 1 layer in
  4 holds a growing KV cache in this model, so this is comparatively cheap.
- `CONTEXT 128K` — the context window in tokens, rendered as `--ctx-size`.
  The model natively supports 1048576, so raise it on a box with the memory.
- `OUTPUT 64K` — override the default 1/4 output allowance. Keep it in step
  with `CONTEXT`.

## Point opencode at it

`llama-server` speaks the OpenAI-compatible API, which is exactly what the
`llamacpp` provider targets. Apply the [`Spinloop`](Spinloop) in this
directory:

```sh
spinloop harness apply qwen4-35b-a3b/Spinloop
# or, from this directory:
spinloop harness apply
```

`ALIAS` is the name opencode shows for the model — for a single-model server
it's just a label, since `llama-server` serves whichever model it loaded
regardless of what's requested. `CONTEXT` matches opencode's context window
to the `--ctx-size` the server was launched with, so it doesn't overshoot
what `llama-server` will accept. `BASEURL` points the harness at this
instance (the provider's default is port 8080).

## Running it on AWS

The same Spinloop runs this model on a GPU in the cloud — provisioned by
`spinloop cloud` — rather than the machine in front of you, and terminates
itself once you stop using it. This is real, billed AWS infrastructure, so
each step shows you a plan and asks for confirmation before it creates
anything.

```sh
spinloop cloud bootstrap                     # once per AWS account: the control plane
spinloop cloud deploy --node qwen4-35b-a3b   # from this directory
eval "$(spinloop cloud start --node qwen4-35b-a3b --print-env)"   # boots (~10 min cold)
spinloop harness open --node qwen4-35b-a3b   # work
spinloop cloud stop --node qwen4-35b-a3b     # done — shut it down now
```

The deploy reads the PARAMs the same way `serve` does — `hf` names the
weights, the rest become the server's flags — and drops the settings the
cloud owns (the bind, `ctx-size`, …) from them, exactly as it would from a
preset.

## Other environments on the same machine

`qwen3.6-35b-a3b` (llama.cpp, 8083) and `qwen3.8-27b` (llama.cpp with MTP,
8081) are the nearest siblings — same 32 GiB box, one large config at a
time.