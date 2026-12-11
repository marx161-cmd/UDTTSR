# UDTTSR — Kokoro TTS engine for the Pixel 10 Pro Tensor G5 NPU

*(UdSSR with TTS wedged in. You know why.)*

Android system-TTS app (`TextToSpeechService`) that speaks with Kokoro-82M,
vocoder running on the Tensor G5 NPU. Consolidates everything that previously
lived across `~/homelab/iree-stack/GoogleBeta/kokoro-g5/` (research), host-side
PyTorch (predictor), and `/data/local/tmp` (models).

## Architecture (one picture)

```
text ──G2P (espeak-ng)──> phonemes ──ORT/XNNPACK in-app──> predictor (BERT+prosody)
                                                            asr, F0, N, style
                                                            bucket-fit via speed
                       │ stdin/stdout + files
                       ▼
        libkokoro_g5_worker.so  (subprocess; system sidecar or jniLibs)
        front_fN + generator_har_fN on the G5 NPU
                       ▼
                24 kHz PCM ──AudioTrack──> ears
```

Two ways in: the system `TextToSpeechService` (any app that calls Android TTS),
or `ShareReadActivity` — share any text to UDTTSR, or select text anywhere and
pick "UDTTSR" from the selection toolbar (`ACTION_PROCESS_TEXT`). Both hand off
to a foreground `ReadAloudService` that plays PCM straight through `AudioTrack`.

**Why a subprocess for the NPU:** untrusted apps SIGABRT on G5 firmware init
("Failed to initialize SB"). A native binary spawned from a stable executable
path bypasses it — pattern proven by SpectreBoard's `WhisperG5WorkerClient`,
Poll-E's `WorkerConnection`, and Agora's ROM-baked workers.

**Why buckets + duration scaling:** the G5 compiler only compiles the
generator at f20/f60/f100 frames (0.5/1.5/2.5 s; f≡20 mod 40 — f40/f80/f120
fail INTERNAL). The predictor's `speed` is fitted so each sentence lands
exactly on a bucket — no padding/windowing, AdaIN norm stats stay exact.
Text longer than one bucket is split adaptively: try the whole chunk first,
and only split (at a word boundary) if `fitToBucket()` reports it genuinely
doesn't fit f100 — not a fixed word count, so short chunks stay whole and
long ones split as few times as possible.
Details: `~/homelab/iree-stack/GoogleBeta/kokoro-g5/KOKORO_G5_HANDOFF.md`.

## Components

| Piece | Where | Runtime | Status |
|---|---|---|---|
| G2P (text→IPA) | `EspeakPhonemizer.kt` → `libespeak_ng_bin.so` subprocess | app | done |
| Predictor (PL-BERT + prosody + text enc) | `KokoroOnnxFrontend.kt`, `predictor/*.onnx` | ORT + XNNPACK in-process | done |
| Alignment + bucket fit | `KokoroOnnxFrontend.fitToBucket()` | app (Kotlin) | done, adaptive |
| front_f{20,60,100} | `/data/local/tmp/udttsr/kokoro_models/` (ADB push) | G5 NPU via worker | compiled ✓ |
| generator_har_f{20,60,100} | `/data/local/tmp/udttsr/kokoro_models/` (ADB push) | G5 NPU via worker | compiled ✓ |
| har precompute (f0→spectrum) | `KokoroOnnxFrontend.runHar()` (ONNX) | app | done |
| Worker binary | `worker/kokoro_g5_worker.cc` → `/system/bin/udttsr` or jniLibs | subprocess | done |
| Voice packs | `af_heart`, `af_alloy`, app assets | — | wired for A/B testing |
| TextToSpeechService + AudioTrack | `UdttsrTtsService.kt` | app | done |
| Share/select-text trigger | `ShareReadActivity.kt` + `ReadAloudService.kt` | app | done |

## Current state (2026-07-05)

Real bridge implemented and verified end-to-end on-device — not a stub.
`KokoroWorkerClient.synthesize()` runs the full chain: espeak-ng → vocab ids →
encoder/prosody/har ONNX → bucket-fit → G5 NPU worker → PCM. Confirmed on the
Pixel via `KOKORO_G5_OK` from real text input (not just replayed reference
tensors), through both the TTS service path and the share-target path.

Two fixes applied after initial bring-up:
- Removed a leftover fixed 2-word chunking layer that fought the bucket-fit
  logic and made speech choppy; replaced with the adaptive splitting described
  above.
- Added `ShareReadActivity` (`ACTION_SEND` + `ACTION_PROCESS_TEXT`) and
  `ReadAloudService` (foreground service, direct `AudioTrack` playback,
  notification with a Stop action) as a quick way to trigger a read without
  going through another app's TTS settings.

Remaining gaps: no runtime `POST_NOTIFICATIONS` request flow
(`tools/deploy_debug.sh` grants it via `adb` instead); German phonemization is
unverified beyond english.

## crDroid system-app runtime note

When UDTTSR ships as `/system/app/UDTTSR/UDTTSR.apk`, Android reports
`nativeLibraryDir=/system/app/UDTTSR/lib/arm64`, but the prebuilt import does not
populate that directory. The app therefore resolves subprocess executables from:

1. `applicationInfo.nativeLibraryDir` — normal updated-system-app/debug install when Android extracts native libs.
2. `/data/local/tmp/udttsr/bin` — adb smoke-test fallback, preferred over ROM sidecars for temporary tuning.
3. `/system/bin/udttsr` — OTA path.

The Kokoro worker requires the complete Google Tensor dispatch runtime, not just
`libLiteRtDispatch_GoogleTensor.so`. It prefers `/system/lib64/agora` in the OTA
and `/data/local/tmp/agora` on the current live device. Do not add `/vendor/lib64`
to child `LD_LIBRARY_PATH`; that was removed after the crDroid migration.

## Repo hygiene note

This repo is source only. `.gitignore` excludes:
- Build output (`build/`, `.gradle/`, `.kotlin/`, `dist/`).
- The Kokoro model weights (`predictor/*.onnx`, `app/src/main/assets/kokoro/`)
  — regenerate via the `predictor/` export scripts + `tools/collect_assets.py`
  (Kokoro-82M itself is Apache-2.0, from `hexgrad/Kokoro-82M` on HF).
- `libLiteRtDispatch_GoogleTensor.so` — **do not commit this.** It's a
  Google-internal build (its own strings show a `googleplex-android` bazel
  build path) that talks to proprietary Tensor G5 NPU firmware. Not something
  either of us wrote, not publicly redistributable. Source it yourself (e.g.
  extracted from a Pixel's own system image) and drop it into
  `app/src/main/jniLibs/arm64-v8a/` before building.
- `libkokoro_g5_worker.so` — its actual source lives outside this repo, in
  `~/LiteRT/litert/tools/kokoro_g5_worker.cc`; build it from there and copy
  the `.so` in.

## Source-of-truth pointers

- Model/pipeline research + compiler lore: `~/homelab/iree-stack/GoogleBeta/kokoro-g5/KOKORO_G5_HANDOFF.md`
- Working host-side reference pipeline: `kokoro-g5/chain_sentence.py` (this is the spec for the app pipeline)
- g5_runner (worker's ancestor): `~/LiteRT/litert/tools/g5_runner.cc`, runbook `GoogleBeta/G5_RUNNER_RUNBOOK.md`
- Subprocess-client pattern to copy: `~/homelab/SpectreBoard/.../spectre/WhisperG5WorkerClient.kt`
- Kokoro weights/voices: `~/homelab/models/hf/hexgrad/Kokoro-82M/`
- Build: on comrade, `./gradlew assembleRelease` (Android builds NEVER on-device)

## Credits & licence

- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) by hexgrad — model + voices, Apache-2.0.
- [espeak-ng](https://github.com/espeak-ng/espeak-ng) (GPL-3.0-or-later) for text-to-phonemes.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT) for the in-app predictor; Google LiteRT for the Tensor G5 NPU part.
- This app: GPL-3.0-or-later (see `LICENSE`). Personal proof of concept for one phone, not maintained.
