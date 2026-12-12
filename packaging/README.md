# Building the release archive

The release owner chooses `MAJOR.MINOR.PATCH`. No new release number is set here.
Use the pinned Zig in `.zig-version` and a Mac with the Xcode macOS SDK.
The release build also needs the [pinned XGrammar checkout](../zig/src/platform/grammar_library.zig) with its submodules.

```sh
git clone --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar /absolute/path/to/xgrammar
zig build dist -Dversion=MAJOR.MINOR.PATCH -Dxgrammar=/absolute/path/to/xgrammar -j2
zig build dist-smoke -Dversion=MAJOR.MINOR.PATCH -Dxgrammar=/absolute/path/to/xgrammar -j2
```

`dist` builds the macOS arm64 server and writes the archive and its SHA-256 file to `zig-out/dist/`.
The target is fixed to `aarch64-macos.13.0` with `apple_m1`, regardless of the builder's CPU or `-Dcpu`.
The backend runs with release optimization; the HTTP server keeps its safety checks.
The binary omits debug symbols, so the archive does not carry builder paths in debug metadata.
`-Ddist-macos-sdk=DIR` overrides the SDK found by `xcrun`.

```text
lnet-MAJOR.MINOR.PATCH-macos-arm64.tar.gz
lnet-MAJOR.MINOR.PATCH-macos-arm64.tar.gz.sha256
```

The archive has one top-level directory holding `bin/lnet`, `lib/`, `LICENSE`, `VERSION`, `RUNTIME.md`
and `SHA256SUMS`. Metal sources and the Nemotron draft vocabulary are embedded, so no adjacent metallib is needed.
The archive holds no test programs, source, build caches, Python packages or model weights.

## Smoke test

```sh
sh tools/release/smoke.sh /path/to/lnet-MAJOR.MINOR.PATCH-macos-arm64.tar.gz MAJOR.MINOR.PATCH
```

The script checks the archive and every shipped file, extracts into a fresh directory and runs version and help
from a different empty working directory with a clean environment. It needs neither the checkout nor a model.
It also checks the unpacked binary with `nm -m` and requires `memcpy` to import from libSystem.

```sh
zig build test-dist-package
```

This test packages the same version twice and checks the exact archive members and hashes.
It uses Python's standard library; the packager and smoke script are POSIX shell.
