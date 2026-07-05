# Kokoro G5 worker protocol

The Android TTS service starts `libkokoro_g5_worker.so` from
`nativeLibraryDir` with:

```text
--model_dir=/data/data/com.termux.udttsr/files/kokoro_models
--work_dir=/data/data/com.termux.udttsr/files/kokoro
--dispatch_lib_dir=/data/app/.../lib/arm64
```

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

Success stdout:

```text
KOKORO_G5_OK bucket=f60 pcm_bytes=72000 elapsed_ms=210
```

Failure stdout:

```text
KOKORO_G5_ERROR reason
```

`QUIT` exits cleanly.
