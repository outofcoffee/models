# NemoChonk-Nano-95B-A7B-Preview (local)

[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
on the 128 GB Mac Studio, served by llama.cpp as `nemochonk-nano-95b-a7b` on
`http://127.0.0.1:8086/v1`. For the model itself, licence and the cloud
version, see [`../nemochonk-nano-95b-a7b`](../nemochonk-nano-95b-a7b/README.md).

## Weights

[ox-ox/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/ox-ox/NemoChonk-Nano-95B-A7B-Preview-GGUF),
`BF16-MXFP4-MTP`: BF16 trunk, MXFP4 experts and the MTP head, 59.9 GB in two
shards. `-hf`/`-hff` downloads both on first run. Text only.

This is a community conversion, not a Mistral release. The uploader reports
23–29 tok/s generation on an M3 Max with 128 GB, without MTP.

## Prerequisite: a llama.cpp build with NemoChonk support

Upstream llama.cpp does not support this model yet. Support is in two open PRs,
both opened 2026-12-17:

- [#35028](https://github.com/ggml-org/llama.cpp/pull/35028) adds the architecture,
  but on its own caps sequences at 2,048 tokens.
- [#35025](https://github.com/ggml-org/llama.cpp/pull/35025) adds sparse attention,
  the MTP head and the chat template.

The GGUFs were made from the #35025 branch at `374b0e32`. Build that commit into
`../llama-nemochonk/` (gitignored):

```sh
git clone https://github.com/eauchs/llama.cpp ../llama-nemochonk
git -C ../llama-nemochonk checkout 374b0e32a84b8d34a7c839bdf9bc000312013628
cmake -S ../llama-nemochonk -B ../llama-nemochonk/build -DCMAKE_BUILD_TYPE=Release
cmake --build ../llama-nemochonk/build -j --target llama-server
../llama-nemochonk/build/bin/llama-server --version
```

Metal is enabled by default on macOS.

## Run

`spinloop serve` runs the `llama-server` it finds first on `PATH`, so put
the branch build ahead of Homebrew's:

```sh
export PATH="$PWD/../llama-nemochonk/build/bin:$PATH"
spinloop serve
```

## Memory

By default macOS lets the GPU use about 75% of RAM, roughly 96 GB on a 128 GB
machine. The weights take 60 GB, leaving room for the 64K context and compute
buffers. If the startup log shows the KV cache is small and you raise `CONTEXT`
far beyond that, you may need a larger GPU limit:
`sudo sysctl iogpu.wired_limit_mb=<MB>`. The setting resets on reboot.

## Once the PRs merge

When a llama.cpp release includes NemoChonk support, drop the custom build.
Check whether ox-ox has re-uploaded, since the GGUF layout can change before
the merge. Then consider an official `ggml-org` or `unsloth` GGUF.
