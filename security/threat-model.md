# lnet threat model

This is the threat model standardnet SEC-1 asks of a `site` project. It names what an attacker would want from lnet, every way in, who could try, and for each threat the control that stops it with the requirement IDs or tests that show it holds. Where nothing stops a threat yet, the row says so under a `TM-` number, and `todo.md` tracks that number. A spec that adds or changes an asset, an entry point, a trust boundary or a security control updates this file before it is marked Implemented (SPEC-11).

Last reviewed: 2026-12-12, against specs/0001. Started, not complete.

## What is protected

- The prompts, replies and cached prompt state of the people using the Mac.
- The model files on disk, and the Mac itself.

## Ways in

| Entry point | Trust |
|---|---|
| The HTTP API (`lnet serve`) | Untrusted requests; bound to loopback by default |
| Model files, tokenizer files and configs | Untrusted input read by the loaders |
| The Mac app | Runs as the user |
| The release archive and `install.sh` | Downloaded from GitHub over HTTPS; run as the user |

## Threats

| ID | Threat | STRIDE | Control | Shown by |
|---|---|---|---|---|
| TM-1 | A crafted checkpoint or tokenizer file corrupts memory in a loader | T, E | None recorded yet | Owed: fuzz targets for each loader (TEST-11) |
| TM-2 | A tampered model is loaded | T | None: lnet does not check model signatures | Owed: spec in `todo.md` |
| TM-3 | Another local process or a browser page calls the API | S, I | An API key (`LNET_API_KEY`) when set; loopback bind | Owed |
| TM-4 | A feature reaches the internet and leaks prompts or fetches untrusted content (model pull, web search) | I, T | None: the features exist | Owed: spec in `todo.md` |
| TM-5 | A tampered or swapped release archive is installed | T, E | `install.sh` checks the archive against its published SHA-256 and every file against `SHA256SUMS`; `bin/lnet` and `lib/*.dylib` are signed with a Developer ID and notarized by Apple (spec 0004) | `release/publish.sh` verifies signatures and runs `smoke.sh` before publishing |
