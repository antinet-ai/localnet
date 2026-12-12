# lnet runtime

This file ships in every `lnet` release archive. It says what `bin/lnet` needs to run.

## Needs

- A Mac with Apple Silicon (M1 to M5) and macOS 13 or later. macOS supplies Metal.
- A model folder, or a model already in the Hugging Face cache, with its config, tokenizer, chat template and weight files. `lnet` downloads nothing when it starts.

`lnet --version` and `lnet --help` need no model.

## What the archive holds

| Path | What it is |
|---|---|
| `bin/lnet` | The engine, with its Metal kernels built in |
| `lib/libtfgrammar.dylib` | The grammar library. Structured output and required tool calls load it at their first request. Without it, those requests get HTTP 400 and all other requests still work |

## Optional libraries

Some features load a library the first time a request needs it. The archive does not include these libraries.
When one is missing, only that feature refuses, and its error names the library and how to install it.

| Feature | Library file | How to provide it |
|---|---|---|
| JPEG images | `libturbojpeg.0.dylib` (libjpeg-turbo 3.1.4.1) | Homebrew `jpeg-turbo`, or set `LNET_LIBTURBOJPEG` to the file |
| WebP images | `libwebpdecoder.3.dylib` (libwebp 1.6.0) | Set `LNET_LIBWEBP` to the file |
| PDF input (`--vision --vision-pdf`) | `libpdfium.dylib` (PDFium chromium/7725) | Put it in `lib/`, or set `LNET_LIBPDFIUM` to the file |
| Video input | `libtfvideo.dylib` | Build it with `zig build video -Dffmpeg=<ffmpeg-dir>` and put it in `lib/` |
| MP3 speech replies | `libmp3lame.0.dylib` (LAME 3.100) | Set `LNET_LIBMP3LAME` to the file |
| Opus speech replies | `libopus.0.dylib` (libopus 1.x) | Set `LNET_LIBOPUS` to the file |
| AAC speech replies | `libfdk-aac.2.dylib` (FDK AAC 2.0) | Set `LNET_LIBFDKAAC` to the file |
| RDMA gathers between Macs | `/usr/lib/librdma.dylib` | Part of macOS releases with RDMA support |

PNG images need no extra library.

`lnet capabilities --json` lists each optional library under `optional_libraries`, with a `found` flag. `found` means the file exists; it does not prove the library is the right version.
