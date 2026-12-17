# NemoChonk-Nano-95B-A7B-Preview

[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
served by vLLM on a cloud GPU.

## The model

- 95.2B parameters, 6.7B active per token: 512 routed experts with top-10
  routing plus a shared expert, and a linear-attention hybrid.
- 1M-token native context. Text and image in, text out.
- Mistral-format checkpoint: `consolidated-*.safetensors`, `params.json`
  and `tekken.json`, MXFP4, 63.3 GB in all. There is no `config.json`, which is
  why the Spinloop passes `--tokenizer-mode`, `--config-format` and
  `--load-format mistral`.
- Licence: Mistral 5 Ecosystem Open-Weight License (modified MIT). Running it
  as a hosted model service, or use by an organisation with over $1B annual
  revenue, needs a separate agreement with Mistral.

## Where it runs

Cloud. For the 128 GB Mac Studio, see [`../nemochonk-nano-95b-a7b-local`](../nemochonk-nano-95b-a7b-local/README.md). The weights are about twice the 32 GB on the laptop, and the
model card gives no llama.cpp, MLX or Ollama instructions. The community GGUFs
on the Hub come from unknown uploaders and are not covered by any llama.cpp
release this repo uses.

The model card asks for one H100 or H200, or a datacenter Blackwell (B200/B300).
The fleet entry uses `g7e.2xlarge` (RTX PRO 6000 Blackwell, 96 GB), the same type as
dev-1. That leaves about 30 GB for KV cache and activations after the weights,
which is why `CONTEXT` starts at 128K rather than the native 1M.

```sh
spinloop fleet deploy --node nemochonk-nano-95b-a7b
spinloop cloud start  --node nemochonk-nano-95b-a7b
spinloop code         --node nemochonk-nano-95b-a7b
spinloop cloud stop   --node nemochonk-nano-95b-a7b
```

The first deploy seeds the 63 GB of weights into S3.

## Known risks

- **vLLM build.** The model card serves the model from Mistral's vLLM fork
  ([mistral/Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview)),
  not upstream vLLM. The runner AMI has the vLLM that `spinloop cloud bake`
  installs, and bake has no option for a different build. Until upstream
  vLLM supports this model, startup fails with an unknown-architecture error.
  To check, look at the vLLM startup output with `spinloop logs`.
- **GPU generation.** The fork's Blackwell kernels are built for compute
  capability 10.0/10.3 (B200/B300). The RTX PRO 6000 is 12.0. A Hopper type
  (`p5.4xlarge`, one H100) matches the model card more closely if g7e fails.
- **Attention backend.** The vLLM runner's user-data pins
  `--attention-backend TRITON_ATTN` on fresh boots (see `vllm-1/Spinloop`).
  The model card mentions sparse-MQA FlashMLA kernels, which that pin could
  rule out. No override is set here; if the startup log shows an attention
  error, start looking there.

## Sampling and reasoning

Mistral recommends one sampling set for every reasoning level:
`temperature 1.0`, `top_p 1.0`, `min_p 0.005`. vLLM has no per-flag sampling
options, so the Spinloop sets them as server defaults through
`--override-generation-config`. A request that sends its own values overrides them.

Reasoning depth is set per request with `"reasoning_effort"`: `low`, `high`
(default) or `max`. The model card gives no way to turn reasoning off.
Reasoning text comes back in the `reasoning` field of each streamed delta.

## Speculative decoding

The checkpoint carries a 3-token MTP head, and the Spinloop enables all three
(`--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'`).
If the `spec_decode` acceptance counters in `/metrics` read poorly, lower
`num_speculative_tokens`.
