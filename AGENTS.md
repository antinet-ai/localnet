# lnet

lnet (LocalNet) is Antinet's inference engine for Apple Silicon Macs: one Zig binary that loads a model, runs it on the Mac's GPU through Metal and serves an OpenAI-compatible API on that machine. Its model work targets Turkish and Ghanaian language models. It runs only on Macs with Apple Silicon (M1 to M5). Antinet's other engines are anet (industrial edge) and cnet (compute platform); the commands are `anet`, `cnet` and `lnet`.

## Standard

This project conforms to **standardnet 1.3.0** (https://github.com/antinet-ai/standardnet). Read `core/foundations.md` there first, then the files for this project's profiles and languages. Where this file is stricter than standardnet, this file wins (FND-5). Where it is looser, it is wrong: say so instead of following it.

| Field | Value |
|---|---|
| Profiles | site, build |
| Languages | Zig, Metal Shading Language, TypeScript, Python, shell |
| Deviations | `DEVIATIONS.md` |

## Rules for every change

- Write the spec first and get it approved; then write code (`core/specs.md`). Specs live in `specs/NNNN-name/spec.md`.
- No fallbacks, mock data or swallowed errors; fail with a typed, descriptive error (`core/code.md`).
- No outbound connections, no code from data, signed models only (`core/principles.md`).
- No comments except non-obvious context; no summary documents (CODE-21, DOC-9).
- Commit messages: `add:`, `enhance:`, `fix:` or `remove:` plus two or three words; no attribution of any kind, trailer or credit line (REPO-7, REPO-9). Pull requests merge as `merge pr (#N)` (REPO-19).
- Record every failing thing you find in `TODO.md` (REPO-14).
- Never name where imported code came from, in code, comments, docs or commit messages (DOC-8).

## Commands

One command per CI gate (REPO-18), run from the repository root on an Apple Silicon Mac with Xcode and Zig 0.17. Gates marked "not wired" have no command yet; each is an open item in `TODO.md`.

| Gate | Command |
|---|---|
| Format | `zig fmt --check build.zig zig` |
| Lint | not wired |
| Build | `zig build` ; `zig build native` (the `lnet` command) |
| Test | `zig build test` |
| Dependencies | not wired |
| Secrets | `gitleaks git . --redact --no-banner` |
| Static analysis | not wired |
| Commit message | not wired |
| Generated files | not wired |
| Fuzz (short, per change) | not wired |

## Project-specific rules

- Apple Silicon only. Do not add code, kernels, build steps, CI jobs or docs for any other GPU, CPU or operating system (specs/0001).
- The engine command is `lnet`. Environment variables use the `LNET_` prefix.
- Quantized weight format names (`tfq3`, `tfq4`, `tfp6` and the like) are on-disk format identifiers: renaming one breaks every checkpoint already converted, so a rename needs its own spec.
- Writes in this folder from a sandboxed agent need the sandbox off, because `zig build` and `xcrun metal` write caches outside it.

## Handoff

Before calling a task done, report: what changed, what did not, which checks ran and their results, remaining risks and unknowns, research done on anything uncertain, that the work was checked twice, and the next recommended action.
