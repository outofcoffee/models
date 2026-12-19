# muse-glimmer-1.5

Muse Glimmer 1.5 — Meta's December 2026 refresh of the 30B dense agentic
model (29.6B params, gated attention, image + video input, 1M+ native
context) — served locally by llama.cpp on port 8087 at **256K context
with an 8-bit KV cache**, sized for the 32 GB MacBook Air M4. It runs
Unsloth's `UD-Q5_K_M` GGUF, the most precise quant that fits this box at
that context, with DFlash-2 speculative decoding on and the vision path
off. Everything lives in [`Spinloop`](Spinloop): each engine option is a
`PARAM` rendered into the `llama-server` command in llama.cpp's own
dialect, and `PARAM hf` names the model in place of a `MODEL`.

The architecture is unchanged from 1.0 at the block level: 52 layers as
\[Local, Local, Local, Global\] — 39 sliding-window layers on a 2048
token window and 13 full-attention layers sharing the growing KV (GQA,
2 KV heads, head_dim 128). What moved: better agentic/coding training
(4.4 → 74.1 on DeepSWE v1.1), the context ceiling up from 131K to
1,048,576, video input, quantization-aware-trained releases, and
DFlash-**2** drafters.

- Model: `unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q5_K_M` — 19.19 GB
  download, the highest quant that clears the budget below
- Context: 262144 tokens (`CONTEXT 262144`) — native max 1048576
- KV cache: `q8_0` keys and values, halving the global-layer cache
- Speculative decoding: DFlash-2 drafter (Q4_K_M sidecar, auto-fetched),
  15 draft tokens per step
- Sampling: temp 1.0 / top-p 0.95 / top-k 64 — Meta's settings, same as
  1.0; reasoning at `xhigh` via the template kwarg (renamed from 1.0 —
  see below)
- Vision projector (mmproj) off: text-only, to hold the context budget
- Needs a llama.cpp with 1.5 support (PRs #35153, #35154) — an older
  build fails with `unknown architecture muse_glimmer_1_5`

## Run

```sh
spinloop serve              # from this directory; reads ./Spinloop
spinloop serve --dry-run    # print the llama-server command without running it
```

First start downloads the weights (19.19 GB) plus the
`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` sidecar (1.88 GB) into the
llama.cpp cache (`~/.cache/llama.cpp`) — ~21 GB of disk. It runs
equivalently to:

```sh
llama-server \
  --hf-repo unsloth/Muse-Glimmer-1.5-30B-GGUF \
  --hf-file Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf \
  --no-mmproj --n-gpu-layers 99 --flash-attn on --jinja \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --chat-template-kwargs '{"reasoning_effort":"xhigh"}' \
  --spec-type draft-dflash --spec-draft-ngl 999 --spec-draft-n-max 15 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --parallel 1 \
  --alias muse-glimmer-1.5-30b --ctx-size 262144 \
  --host 127.0.0.1 --port 8087
```

In the startup log, confirm two things: `n_ctx_slot` is 262144 (a
generation that overruns its slot context returns an empty answer, not
an error), and the drafter is detected as **dflash2** — llama.cpp picks
that from the sidecar's `selector_top_k` metadata, and unlike 1.0's
drafter this one has it.

### Check it's up

```sh
curl http://127.0.0.1:8087/v1/models
```

## Memory

Sized for the 32 GB MacBook Air M4, whose Metal working set is about
24.96 GiB (`recommendedMaxWorkingSetSize`). Figures are estimates from
the file sizes and the layer layout, not measurements.

Only the 13 global layers keep a KV cache that grows with context. At
q8_0 that is about 6.6 KiB per token (13 layers x 2 KV heads x 128 dims
x 2 for K and V x 8.125 bits), so 256K costs ~1.6 GiB rather than the
~3.3 GiB FP16 would need. The 39 sliding layers stay capped at the 2048
window — ~40 MB combined.

| Part | Size |
|---|---|
| UD-Q5_K_M weights | ~17.9 GiB |
| DFlash-2 drafter, Q4_K_M sidecar | ~1.8 GiB |
| KV cache, 13 global layers, 256K @ q8_0 | ~1.6 GiB |
| KV cache, 39 sliding layers (2048 window) | ~0.05 GiB |
| Drafter attention state (5 layers) | ~0.2-0.5 GiB |
| llama.cpp compute buffers | ~1-1.5 GiB |
| Total | ~23-24 GiB |

That leaves ~1-2 GiB of headroom under the ~25 GiB working set —
deliberately the most quant you can run here, not a comfortable fit.
`UD-Q5_K_XL` (+1.9 GB download, +1.3 GiB resident) eats the headroom
whole for +0.2 points of top-1 accuracy, and `UD-Q6_K_XL` (24.4 GiB of
weights) doesn't fit with anything else loaded. If macOS pressure bites,
in rough order of preference:

- drop context (`--ctx-size 131072` halves the KV, -0.8 GiB)
- `UD-Q4_K_XL` (15.7 GB) — Unsloth's conversion of Meta's INT4 QAT
  checkpoint, 99.90% of weights bit-exact to the trained values;
  converts back +3.2 GiB of room. This is the quant for the cloud or an
  over-subscribed box
- `UD-IQ4_XS` (15.68 GB) — the BF16-converted sibling, 94.9% avg top-1

A `sysctl iogpu.wired_limit_mb` raise buys a couple more GiB but the Air
is fanless — sustained agentic load already sips bandwidth hard; expect
mid-single-digit decode tokens/s from Q5_K_M at this box's ~120 GB/s,
with the drafter lifting throughput on batched verification. Don't
raise the wired limit and enable vision at the same time.

## What the PARAMs do

- `hf` / `hff` — repo and file, fetched from Hugging Face. Note the
  `UD-` prefix on the filename; the 1.0 config's `KQuant` naming doesn't
  carry over and a near-miss dies with "file not found in repository".
- `no-mmproj` — skip the vision projector `-hf` would otherwise
  download. Repo carries `mmproj-Muse-Glimmer-1.5-30B-{BF16,Q8_0,Q4_K_M}.gguf`;
  drop this line for image/video input (Q4_K_M costs 1.66 GB, video
  needs ffmpeg + ffprobe on PATH).
- `jinja` — use the GGUF's embedded chat template; without it the server
  refuses to start.
- `chat-template-kwargs = {"reasoning_effort":"xhigh"}` — how much the
  model thinks before answering: low | medium | high | xhigh, default
  xhigh. Renamed from 1.0's `reasoning_strength`; the old key is ignored
  silently. Benchmarks ran at xhigh. Per-request overrides go in
  `chat_template_kwargs` as before.
- `fa = on` — flash attention; also the prerequisite for 8-bit KV on
  Metal.
- `cache-type-k = q8_0`, `cache-type-v = q8_0` — 8-bit KV, half the
  global-layer cache of FP16 for a small accuracy cost. PR #35154 adds
  a per-class split (`--cache-type-k-swa`) if you ever want the sliding
  layers kept in FP16 while the global layers go 4-bit.
- `spec-type = draft-dflash` — DFlash block-diffusion drafting, and it
  triggers the sidecar auto-fetch from the same repo. The sidecar is
  DFlash-2, auto-detected from its metadata (no flag exists for it).
- `spec-draft-n-max = 15` — one below the drafter's trained block size
  of 16; asking for 16 warns and clamps.
- `np = 1` — one slot at the full 256K. Subagents queue.
- `CONTEXT 262144` — matches what the harness is told the window is, so
  opencode doesn't overshoot the server.

## Point opencode at it

```sh
spinloop harness apply muse-glimmer-1.5/Spinloop
# or, from this directory:
spinloop harness apply
```

`ALIAS` labels the model in the harness; `BASEURL` points at port 8087
(the provider default is 8080); `CONTEXT` keeps the harness inside the
window the server was launched with.

## This box, and its 1.0 sibling

`glimmer/` is the Muse Glimmer 1.0 config — same box, port 8082, the
17 GB K-Quant build at 64K. Two things to know when moving between
them: the reasoning kwarg changed name (`reasoning_strength` →
`reasoning_effort`) and 1.0's 17 GB build has no direct successor
naming — 1.5's QAT lineage is at `UD-Q4_K_XL`, and this config runs the
BF16-derived `UD-Q5_K_M` above it. One large config at a time on the
Air; other local siblings are on 8081-8086.
