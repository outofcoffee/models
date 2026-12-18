# Mistral 5 Flash (Mistral API)

[Mistral 5 Flash](https://docs.mistral.ai/models/mistral-5-flash) on Mistral's
hosted API, as `mistral-5-flash`. Nothing runs locally. The Spinloop only
configures a harness to call `https://api.mistral.ai/v1`.

Needs spinloop v1.65.0 or later, which has the built-in `mistral` provider.
It works with opencode only: spinloop refuses it for Pi, lucinate and strands
(see [Response format](#response-format)).

## The model

- 422B parameters, 24B active. It is the hosted version of the open-weight
  [NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview),
  which is too large for the 128 GB Mac Studio. Its smaller sibling runs locally
  in [`../nemochonk-nano-95b-a7b-local`](../nemochonk-nano-95b-a7b-local/README.md).
- Public Preview. Mistral describes it as aimed at agentic and coding work.
- 1M-token context, up to 256K output tokens.
- Supports function calling and structured outputs.
- Price (Standard tier, per million tokens): $0.21 input, $0.025 cached
  input, $0.60 output. Regional (EU) inference costs 10% more.

## API key

The `mistral` provider reads its key from `MISTRAL_API_KEY`. This directory's
`.env` (gitignored) holds it, and spinloop reads the `.env` beside the
Spinloop it applies:

```sh
echo 'MISTRAL_API_KEY=<your Mistral key>' > .env
```

Create a key in the Mistral console under **API Keys**.

The opencode config refers to the key as `{env:MISTRAL_API_KEY}` and never
holds its value. `spinloop code` starts opencode with `--standalone`, so
opencode's server runs in the launched process, whose environment carries the
key. opencode's shared background service has its own environment, without the
key, and fails with "Missing or unsupported credentials".

## Run

From this directory, or anywhere through the alias:

```sh
spinloop code                    # from this directory
spinloop code mistral-5-flash    # through the alias
```

Running `opencode` directly, rather than through `spinloop code`, uses the
background service, so the key has to be in that service's environment.

## Access

The model needs a Mistral plan that includes it. Pro does. On a lower tier the
API accepts the model name but answers HTTP 403 `tier_not_allowed`: "This model
is not available in your subscription tier". It also leaves the model out of
`/v1/models`. An unknown name gets HTTP 400 `invalid_model` instead.

With access, `/v1/models` lists `mistral-5-flash` and `mistral-5-0-flash` as
aliases of each other, each with `max_context_length` 1048576.

## Reasoning

Reasoning is always on. `reasoning_effort` accepts `low`, `high` and `max`,
and the default is `high`. `none` returns HTTP 400 "reasoning_effort none is not
supported for this model".

## Response format

Responses do not follow the OpenAI shape exactly. `message.content` (and
`delta.content` when streaming) is a list of parts, not a string:

```json
[{"type": "thinking", "thinking": [{"type": "text", "text": "..."}]},
 {"type": "text", "text": "ok"}]
```

Because reasoning cannot be switched off, every response has this shape.
OpenAI-format clients cannot read it:

- opencode's OpenAI-compatible client (`@ai-sdk/openai-compatible`) fails with
  "Invalid openai-compatible/openai-compatible-chat stream event". This is why
  the Spinloop uses the `mistral` provider, which sets opencode up with
  Mistral's own client (`@ai-sdk/mistral`).
- The strands SDK's chat model (`@strands-agents/sdk` 1.29.0) returns
  `[object Object]` text. Pi and lucinate use the same kind of client, so
  spinloop refuses all three.

## Sampling

The model page gives no recommended settings, so requests use the API's
defaults. The NemoChonk model card recommends temperature 1.0, top_p 1.0 and
min_p 0.005.
