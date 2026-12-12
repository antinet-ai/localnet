# lnet

LocalNet is Antinet's inference engine for Apple Silicon Macs that runs Metal kernels on the Mac's own GPU, It serves an OpenAI compatible HTTP endpoint and targets Turkish and Ghanaian language & speech  models


## Quick start

Needs a Mac with Apple Silicon, Xcode with its Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`) and exactly Zig 0.17.0.

```bash
zig build native
```

```bash
./zig-out/native/bin/lnet start --check
```

`start --check` picks a catalog model that fits the Mac, serves it, sends one test prompt, prints the reply and stops. To chat with a model in the terminal:

```bash
./zig-out/native/bin/lnet chat <model>
```

## Repository

| Path | Explanation |
|---|---|
| `zig/build/` | The build graph |
| `zig/src/` | The engine: loaders, tokenizers, model families, scheduler, HTTP server and CLI |
| `zig/kernels/` | The Metal GPU kernels |
| `engines/` | The MLX reference path |
| `tools/` | Benchmarks, conformance checks and release scripts |
| `security/` | Threat model and security bug process |



## Documentation

- `AGENTS.md`: the rules and the one command for each CI gate.
- `security/threat-model.md`: who could attack lnet, how, and what stops them.
- Licence: MIT, in [LICENSE](LICENSE).
