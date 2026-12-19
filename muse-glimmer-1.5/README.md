# muse-glimmer-1.5

Muse Glimmer 1.5 — Meta's December 2026 refresh of the 30B dense agentic
model (29.6B params, gated attention, image + video input, 1M+ native
context) — served locally by llama.cpp on port 8087 on the 32 GB
MacBook Air M4. It runs Unsloth's `UD-Q4_K_XL` GGUF — Meta's
quantisation-aware-trained 4-bit build — at **512K context with an
8-bit KV cache and vision on**, with DFlash-2 speculative decoding. The
deal this config makes: one quant step below Q5 buys double the context
and the multimodal path, at the same resident footprint as a Q5 build
run text-only at 256K. Everything lives in [`Spinloop`](Spinloop): each
engine option is a `PARAM` rendered into the `llama-server` command in
llama.cpp's own dialect, and `PARAM hf` names the model in place of a
`MODEL`.

The architecture is unchanged from 1.0 at the block level: 52 layers as
\[Local, Local, Local, Global\] — 39 sliding-window layers on a 2048
token window and 13 full-attention layers sharing the growing KV (GQA,
2 KV heads, head_dim 128). What moved: better agentic/coding training
(4.4 → 74.1 on DeepSWE v1.1), the context ceiling up from 131K to
1,048,576, video input, quantization-aware-trained releases, and
DFlash-**2** drafters.

- Model: `unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q4_K_XL` — 15.69 GB
  download; QAT lineage, converted from Meta's INT4 checkpoint with
  99.90% of trained weights bit-exact
- Context: 524288 tokens (`CONTEXT 524288`) — half the native
  1,048,576; 1M doesn't fit this box even at q8 KV (~6.5 GiB)
- KV cache: `q8_0` keys and values — 512K costs ~3.2 GiB instead of
  the ~6.5 GiB FP16 would need
- Vision: ON — the Q4_K_M projector (1.66 GB) is auto-fetched, images
  capped at 4096 visual tokens each; video needs ffmpeg + ffprobe
- Speculative decoding: DFlash-2 drafter (Q4_K_M sidecar,
  auto-fetched), 15 draft tokens per step
- Sampling: temp 1.0 / top-p 0.95 / top-k 64 — Meta's settings, same as
  1.0; reasoning at `xhigh` via the template kwarg (renamed from 1.0 —
  see below)
- Needs a llama.cpp with 1.5 support (PRs #35153, #35154) — an older
  build fails with `unknown architecture muse_glimmer_1_5`

## Run

```sh
spinloop serve              # from this directory; reads ./Spinloop
spinloop serve --dry-run    # print the llama-server command without running it
```

First start downloads the weights (15.69 GB), the
`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` sidecar (1.88 GB) and the
`mmproj-...-Q4_K_M` projector (1.66 GB) into the llama.cpp cache
(`~/.cache/llama.cpp`) — ~19 GB of disk. It runs equivalently to:

```sh
llama-server \
  --hf-repo unsloth/Muse-Glimmer-1.5-30B-GGUF \
  --hf-file Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  --n-gpu-layers 99 --flash-attn on --jinja \
  --temp 1.0 --top-p 0.95 --top-k 64 \
  --chat-template-kwargs '{"reasoning_effort":"xhigh"}' \
  --image-max-tokens 4096 \
  --spec-type draft-dflash --spec-draft-ngl 999 --spec-draft-n-max 15 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --parallel 1 \
  --alias muse-glimmer-1.5-30b --ctx-size 524288 \
  --host 127.0.0.1 --port 8087
```

In the startup log, confirm three things: `n_ctx_slot` is 524288 (a
generation that overruns its slot context returns an empty answer, not
an error), the drafter is detected as **dflash2** — llama.cpp picks
that from the sidecar's `selector_top_k` metadata, and unlike 1.0's
drafter this one has it — and the fetched projector is the **Q4_K_M**
one, not BF16 (which would add ~2 GiB and blow the budget; pin it via
`--mmproj <cache path>` if yours defaults differently).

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
x 2 for K and V x 8.125 bits), so 512K costs ~3.2 GiB rather than the
~6.5 GiB FP16 would need. The 39 sliding layers stay capped at the 2048
window — ~40 MB combined.

| Part | Size |
|---|---|
| UD-Q4_K_XL weights (QAT) | ~14.6 GiB |
| DFlash-2 drafter, Q4_K_M sidecar | ~1.8 GiB |
| KV cache, 13 global layers, 512K @ q8_0 | ~3.2 GiB |
| KV cache, 39 sliding layers (2048 window) | ~0.05 GiB |
| Vision projector, Q4_K_M (ViT-G/14) | ~1.55 GiB |
| Drafter attention state (5 layers) | ~0.4-0.8 GiB |
| llama.cpp compute buffers | ~1-1.5 GiB |
| Total | ~22.5-23.5 GiB |

That leaves ~1.5-2.5 GiB of headroom under the ~25 GiB working set.
Image *processing* (running the 1.8B encoder over a 4096-token
screenshot) adds a transient peak on top, which is what
`--image-max-tokens 4096` bounds. If macOS pressure bites, in order of
preference:

- drop context (`--ctx-size 262144` halves the KV, -1.6 GiB — this
  returns to the previous revision's footprint but with vision kept)
- drop vision (start with `--no-mmproj` where `--mmproj` was, or add
  `PARAM no-mmproj` here) — frees ~1.55 GiB
- raise `sysctl iogpu.wired_limit_mb` for a couple more GiB, but the
  Air is fanless — sustained agentic load already sips bandwidth hard
  (expect roughly Q5-at-256K decode speeds: this quant reads ~16 GB
  per token at the box's ~120 GB/s, with the drafter lifting throughput
  on batched verification). Don't combine the raise with vision-heavy
  sessions.

If fidelity matters more than the 512K window, `UD-Q5_K_M` (19.19 GB)
is the BF16-derived step up — but at this box's ceiling only as
256K + q8 KV + text-only, the previous revision of this config.

## What the PARAMs do

- `hf` / `hff` — repo and file, fetched from Hugging Face. Note the
  `UD-` prefix on the filename; the 1.0 config's `KQuant` naming doesn't
  carry over and a near-miss dies with "file not found in repository".
- `image-max-tokens = 4096` — per-image visual-token cap. 4096 is the
  model's native maximum, so this pins the default rather than
  restricting it; it bounds the encoder's transient memory and keeps one
  screenshot from chewing up the 512K slot.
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
- `np = 1` — one slot at the full 512K. Subagents queue.
- `CONTEXT 524288` — matches what the harness is told the window is, so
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

`muse-glimmer-1.0/` is the Muse Glimmer 1.0 config — same box, port 8082, the
17 GB K-Quant build at 64K, text-only. Two things to know when moving
between them: the reasoning kwarg changed name (`reasoning_strength` →
`reasoning_effort`) and 1.0's 17 GB build has no direct successor
naming — 1.5's QAT lineage is this `UD-Q4_K_XL`. One large config at a
time on the Air; other local siblings are on 8081-8086.
