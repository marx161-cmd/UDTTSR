# Kokoro G5 worker protocol

The Android TTS service starts `libkokoro_g5_worker.so` from
the first executable path found in `/system/bin/udttsr`,
`/data/local/tmp/udttsr/bin`, or `nativeLibraryDir`, with:

```text
--model_dir=/data/local/tmp/udttsr/kokoro_models
--dispatch_lib_dir=/system/lib64/agora
```

On the live pre-OTA device the dispatch fallback is `/data/local/tmp/agora`.

Startup stdout:

```text
KOKORO_G5_READY
```

Low-level chain request stdin is one line:

```text
chain 60 /abs/input_dir /abs/output.s16le
```

`input_dir` contains the fitted tensors produced by the text frontend:

```text
input_0.bin  asr   float32 [1,512,F]
input_1.bin  F0    float32 [1,2F]
input_2.bin  N     float32 [1,2F]
input_3.bin  style float32 [1,128]
input_4.bin  har   float32 [1,22,120F+1]
```

Success stdout includes raw float audio stats before PCM quantization:

```text
KOKORO_G5_OK bucket=f60 run_ms=210 samples=36000 raw_peak=0.43 gain=2.1 pcm_peak=0.90 clipped=0
```

Failure stdout:

```text
KOKORO_G5_ERROR reason
```

`QUIT` exits cleanly.
