#!/usr/bin/env python3
"""Collect the exact Kokoro G5 runtime artifacts for APK/device packaging."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


ROOT = Path("/home/comrade/homelab")
KOKORO = ROOT / "iree-stack/GoogleBeta/kokoro-g5"
MODELS = KOKORO / "out"
VOICE_SRC = ROOT / "models/hf/hexgrad/Kokoro-82M/voices"
VOICE_ASSETS = ROOT / "UDTTSR/app/src/main/assets/kokoro"
VOICES = ("af_heart", "af_alloy")

ARTIFACTS = {
    "kokoro_front_g5.tflite": MODELS / "aot_front_fixed/kokoro_front_fixed_g5.tflite",
    "kokoro_front_f60_g5.tflite": MODELS / "aot_front_f60/kokoro_front_f60_g5.tflite",
    "kokoro_front_f100_g5.tflite": MODELS / "aot_front_f100/kokoro_front_f100_g5.tflite",
    "kokoro_generator_har_g5.tflite": MODELS / "aot_generator_har/kokoro_generator_har_g5.tflite",
    "kokoro_generator_har_f60_g5.tflite": MODELS / "aot_generator_har_f60/kokoro_generator_har_f60_g5.tflite",
    "kokoro_generator_har_f100_g5.tflite": MODELS / "aot_generator_har_f100/kokoro_generator_har_f100_g5.tflite",
    "kokoro_pred_encoder.onnx": ROOT / "UDTTSR/predictor/kokoro_pred_encoder.onnx",
    "kokoro_pred_prosody.onnx": ROOT / "UDTTSR/predictor/kokoro_pred_prosody.onnx",
    "kokoro_har.onnx": ROOT / "UDTTSR/predictor/kokoro_har.onnx",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "UDTTSR/dist/kokoro_models")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for name, src in ARTIFACTS.items():
        if not src.exists() or src.stat().st_size == 0:
            raise SystemExit(f"missing artifact: {src}")
        dst = args.out / name
        shutil.copy2(src, dst)
        print(f"{dst} {dst.stat().st_size}")
    collect_voice_assets()


def collect_voice_assets() -> None:
    import torch

    VOICE_ASSETS.mkdir(parents=True, exist_ok=True)
    for name in VOICES:
        src = VOICE_SRC / f"{name}.pt"
        if not src.exists():
            raise SystemExit(f"missing voice pack: {src}")
        tensor = torch.load(src, map_location="cpu", weights_only=True).contiguous()
        shape = list(tensor.shape)
        if shape[1:] != [1, 256]:
            raise SystemExit(f"unexpected voice shape for {name}: {shape}")
        f32 = VOICE_ASSETS / f"voice_{name}.f32"
        meta = VOICE_ASSETS / f"voice_{name}.json"
        f32.write_bytes(tensor.numpy().astype("<f4", copy=False).tobytes())
        meta.write_text(json.dumps({"shape": shape}, indent=2) + "\n")
        print(f"{f32} {f32.stat().st_size}")


if __name__ == "__main__":
    main()
