# Release archive

This page shows how to build, check and publish the `lnet` release archive. Run every command from the repository root.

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

## Publish

`release/publish.sh` builds the archive, signs and notarizes it, checks it and publishes it as a GitHub release. Run it on a Mac that holds a Developer ID Application certificate.

Once, store the notarization login in the keychain. It needs an Apple ID in the certificate's team and an app-specific password from account.apple.com:

```bash
xcrun notarytool store-credentials lnet-notary --apple-id <apple-id> --team-id <team-id>
```

Then, from a clean checkout of `main` that is pushed:

```bash
LNET_SIGN_ID="Developer ID Application: <name> (<team-id>)" LNET_NOTARY_PROFILE=lnet-notary sh release/publish.sh <version>
```

The script refuses a dirty tree, an unpushed `main` or an existing tag. It clones xgrammar v0.2.8 into `~/.cache/lnet/` the first time.
It signs `bin/lnet` and `lib/*.dylib` with the hardened runtime and `release/entitlements.plist`, which only lets lnet load Homebrew's optional libraries.
It waits for Apple's notarization, rewrites `SHA256SUMS`, writes the archive to `zig-out/release/` and runs `smoke.sh` on it.
Last, it tags `v<version>`, pushes the tag and creates the GitHub release with the archive and its checksum.

People install the latest release with [install.sh](../install.sh); `LNET_VERSION=<version>` picks another.
