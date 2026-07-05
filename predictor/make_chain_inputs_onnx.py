#!/usr/bin/env python3
"""Generate Kokoro G5 worker input tensors using the ONNX predictor graphs.

This is the host-side spec for the Android bridge:
  IPA phonemes -> input_ids -> ORT predictor -> bucket fit -> har -> input_*.bin

It intentionally avoids the PyTorch predictor path. PyTorch is only used here
for compute_har() until that small f0->harmonic-source step is ported to C++ or
Kotlin.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path("/home/comrade/homelab/iree-stack/GoogleBeta/kokoro-g5")))
from export_kokoro import install_import_stubs, load_kmodel, compute_har  # noqa: E402


ROOT = Path("/home/comrade/homelab")
MODEL_DIR = ROOT / "models/hf/hexgrad/Kokoro-82M"
PRED_DIR = ROOT / "UDTTSR/predictor"
BUCKETS = (20, 60, 100)
SLACK = 2


def ids_from_ipa(ipa: str) -> np.ndarray:
    vocab = json.loads((MODEL_DIR / "config.json").read_text())["vocab"]
    missing = [c for c in ipa if c not in vocab and c != " "]
    if missing:
        print(f"WARNING: dropping chars not in vocab: {missing}")
    ids = [0] + [vocab[c] for c in ipa if c in vocab] + [0]
    return np.asarray([ids], dtype=np.int64)


def alignment_from_duration(dur: np.ndarray, speed: float) -> np.ndarray:
    pred = np.rint(dur[0] / speed).clip(min=1).astype(np.int64)
    indices = np.repeat(np.arange(pred.shape[0]), pred)
    aln = np.zeros((1, pred.shape[0], indices.shape[0]), dtype=np.float32)
    aln[0, indices, np.arange(indices.shape[0])] = 1.0
    return aln


def fit_to_bucket(d: np.ndarray, t_en: np.ndarray, dur: np.ndarray, style_pred: np.ndarray,
                  prosody: ort.InferenceSession):
    base_aln = alignment_from_duration(dur, 1.0)
    base_t = base_aln.shape[-1]
    if base_t > BUCKETS[-1] * 1.15:
        raise SystemExit(f"utterance too long ({base_t} frames > {BUCKETS[-1]}); split the text")

    bucket = min(BUCKETS, key=lambda b: abs(math.log(base_t / b)))
    speed = base_t / bucket
    aln = base_aln
    t = base_t
    for _ in range(4):
        aln = alignment_from_duration(dur, speed)
        t = aln.shape[-1]
        if abs(t - bucket) <= SLACK:
            break
        speed *= t / bucket

    asr = t_en @ aln
    en = np.swapaxes(d, 1, 2) @ aln
    f0, n = prosody.run(None, {"en": en.astype(np.float32), "style_p": style_pred})

    if t > bucket:
        asr = asr[:, :, :bucket]
        f0 = f0[:, : 2 * bucket]
        n = n[:, : 2 * bucket]
    elif t < bucket:
        pad = bucket - t
        asr = np.pad(asr, ((0, 0), (0, 0), (0, pad)))
        f0 = np.pad(f0, ((0, 0), (0, 2 * pad)))
        n = np.pad(n, ((0, 0), (0, 2 * pad)))

    print(f"fit: {base_t} frames -> bucket f{bucket} (speed {speed:.3f}, final {t})")
    return bucket, asr.astype(np.float32), f0.astype(np.float32), n.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("ipa", nargs="?", default="həlˈoʊ wˈɜːld")
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--out", type=Path, default=ROOT / "UDTTSR/dist/onnx_chain_input")
    args = parser.parse_args()

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    encoder = ort.InferenceSession(str(PRED_DIR / "kokoro_pred_encoder.onnx"),
                                   sess_options, providers=["CPUExecutionProvider"])
    prosody = ort.InferenceSession(str(PRED_DIR / "kokoro_pred_prosody.onnx"),
                                   sess_options, providers=["CPUExecutionProvider"])

    ids = ids_from_ipa(args.ipa)
    pack = torch.load(MODEL_DIR / f"voices/{args.voice}.pt", weights_only=True)
    ref_s = pack[ids.shape[1] - 1].cpu().numpy().astype(np.float32)
    style_dec = np.ascontiguousarray(ref_s[:, :128])
    style_pred = np.ascontiguousarray(ref_s[:, 128:])

    d, t_en, dur = encoder.run(None, {"input_ids": ids, "style_p": style_pred})
    bucket, asr, f0, n = fit_to_bucket(d, t_en, dur, style_pred, prosody)

    install_import_stubs()
    m = load_kmodel(disable_complex=True)
    har = compute_har(m.decoder.generator, torch.from_numpy(f0)).cpu().numpy().astype(np.float32)

    args.out.mkdir(parents=True, exist_ok=True)
    for i, arr in enumerate([asr, f0, n, style_dec, har]):
        np.ascontiguousarray(arr, dtype=np.float32).tofile(args.out / f"input_{i}.bin")
    (args.out / "meta.json").write_text(json.dumps({
        "ipa": args.ipa,
        "voice": args.voice,
        "bucket": bucket,
        "ids": ids.tolist()[0],
        "shapes": {
            "asr": list(asr.shape),
            "f0": list(f0.shape),
            "n": list(n.shape),
            "style": list(style_dec.shape),
            "har": list(har.shape),
        },
    }, indent=2))
    print(f"wrote {args.out} bucket=f{bucket}")


if __name__ == "__main__":
    main()
