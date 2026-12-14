# lnet

Localnet is an inference engine for Apple Silicon Mac, It loads a model, runs it on the Mac's GPU through Metal and serves an OpenAI compatible HTTP endpoint.

## Benchmark

![lnet against llama.cpp and mlx-lm](assets/benchmark.png)

Bilge-9B-base at 4 bits on an Apple M4 with 16 GB, greedy decoding, 128 tokens per reply.

## Install

On a Mac with Apple Silicon and macOS 13 or later:

```bash
curl -fsSL https://raw.githubusercontent.com/antinet-ai/localnet/main/install.sh | sh
```

Releases are signed and notarized; the script checks each download's SHA-256 before it installs.

## Use

```bash
lnet pull tigin
```

```bash
lnet chat tigin
```

`lnet run tigin` does the same. To serve it as an OpenAI-compatible API at `http://127.0.0.1:8080/v1`:

```bash
lnet serve tigin
```

`lnet models` lists the models and which are downloaded:

| Name | Size | Model |
|---|---|---|
| `tigin` | 5.5 GB | Tigin-9B-Instruct: Turkish and English chat, built on Bilge-9B |
| `t1` | 5.0 GB | Trendyol-LLM-8B-T1: Turkish chat that reasons |

Each model comes under its own license, shown on its Hugging Face page. Any GGUF file works too: `lnet pull owner/repo:Q4_K_M`, then `lnet chat owner/repo:Q4_K_M`, or `lnet chat path/to/model.gguf`.

## Build from source

You need a Mac with Apple Silicon, Xcode with its Metal Toolchain and Zig 0.17.0.

```bash
xcodebuild -downloadComponent MetalToolchain
```

```bash
zig build native
```

The built command is `./zig-out/native/bin/lnet`.

## Repository

| Path | What it is |
|---|---|
| `zig/build/` | The build graph |
| `zig/src/` | The engine: loaders, tokenizers, model families, scheduler, HTTP server and CLI |
| `zig/kernels/` | The Metal GPU kernels |
| `engines/` | The MLX reference engine |
| `tools/` | Benchmarks & conformance checks |
| `release/` | How to build and check the release archive, its scripts and the runtime file shipped in it |
| `monitoring/` | A Grafana dashboard for `lnet`'s metrics |
| `assets/` | Images used by this README |
| `security/`,  | Threat model and security bug process |

## Documentation

- [agents.md](agents.md): the project rules and the command for each CI gate.
- [release/README.md](release/README.md): how to build, check and publish a release.
- [release/runtime.md](release/runtime.md): what the `lnet` binary needs at run time.
- [security/threat-model.md](security/threat-model.md): who could attack `lnet`, how, and what stops them.
- [security.md](security.md): how to report a security bug.
- Licence: MIT, in [LICENSE](LICENSE).
