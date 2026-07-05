#!/usr/bin/env python3
"""Export Kokoro harmonic source spectrum (`har`) to ONNX.

Input:
  f0 [1, 2F]
Output:
  har [1, 22, 120F + 1]

This mirrors export_kokoro.compute_har(generator, f0), so Android can run the
last frontend-only step in ORT instead of hand-porting SineGen + STFT.
"""

from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path("/home/comrade/homelab/iree-stack/GoogleBeta/kokoro-g5")))
from export_kokoro import install_import_stubs, load_kmodel, compute_har  # noqa: E402

OUT = Path(__file__).resolve().parent


class HarWrapper(nn.Module):
    def __init__(self, generator: nn.Module):
        super().__init__()
        self.g = generator

    def forward(self, f0: torch.Tensor):
        f0u = self.g.f0_upsamp(f0[:, None]).transpose(1, 2)
        har_source, _, _ = self.g.m_source(f0u)
        har_source = har_source.transpose(1, 2).squeeze(1)
        har_spec, har_phase = self.g.stft.transform(har_source)
        return torch.cat([har_spec, har_phase], dim=1)


def main():
    install_import_stubs()
    torch.manual_seed(0)
    m = load_kmodel(disable_complex=True)
    wrapper = HarWrapper(m.decoder.generator).eval()

    f0 = torch.randn(1, 120).abs() * 80.0
    with torch.no_grad():
        ref = compute_har(m.decoder.generator, f0).numpy()
        got = wrapper(f0).numpy()
    print("eager max err", float(np.max(np.abs(ref - got))), ref.shape)

    torch.onnx.export(
        wrapper,
        (f0,),
        str(OUT / "kokoro_har.onnx"),
        input_names=["f0"],
        output_names=["har"],
        dynamic_axes={"f0": {1: "L2"}, "har": {2: "H"}},
        opset_version=17,
        dynamo=False,
    )

    import onnxruntime as ort
    sess = ort.InferenceSession(str(OUT / "kokoro_har.onnx"), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"f0": f0.numpy()})[0]
    print("ort max err", float(np.max(np.abs(ref - out))), out.shape)
    print("size", (OUT / "kokoro_har.onnx").stat().st_size)


if __name__ == "__main__":
    main()
