# Release archive

This page shows how to build and check the `lnet` release archive. Run every command from the repository root.

## Needs

- A Mac with Apple Silicon and the Xcode macOS SDK.
- Zig 0.17.0, the version in `.zig-version`.
- An xgrammar v0.2.8 checkout with its submodules. The archive's grammar library is built from it.

```bash
git clone --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar <xgrammar-dir>
```

`<xgrammar-dir>` is an absolute path of your choice. `<version>` below is the release version, such as `1.0.0`.

## Build

```bash
zig build dist -Dversion=<version> -Dxgrammar=<xgrammar-dir>
```

The build writes two files to `zig-out/dist/`:

```text
lnet-<version>-macos-arm64.tar.gz
lnet-<version>-macos-arm64.tar.gz.sha256
```

The archive holds one folder with `bin/lnet`, `lib/`, `LICENSE`, `VERSION`, `runtime.md` and `SHA256SUMS`.
The binary targets the Apple M1 instruction set and macOS 13 or later, whatever Mac builds it.
The Metal kernels are built into the binary. The archive holds no tests, source, Python packages or model weights.
To use an SDK other than the one `xcrun` finds, add `-Ddist-macos-sdk=<sdk-dir>`.

## Check

Build the archive and run its smoke test in one step:

```bash
zig build dist-smoke -Dversion=<version> -Dxgrammar=<xgrammar-dir>
```

Or check an archive you already have:

```bash
sh release/smoke.sh zig-out/dist/lnet-<version>-macos-arm64.tar.gz <version>
```

The smoke test checks every file against `SHA256SUMS`. It unpacks the archive into an empty folder and runs `lnet --version` and `lnet --help` with a clean environment. It needs no checkout and no model.

To check that two builds of the same version give the same archive:

```bash
zig build test-dist-package
```
