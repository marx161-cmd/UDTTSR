#!/usr/bin/env python3
"""Export the Kokoro predictor stage to ONNX for on-device ORT (UDTTSR).

Two graphs, split where data-dependent alignment happens (that math is pure
Kotlin at runtime):
  A kokoro_pred_encoder.onnx: input_ids [1,T], style_p [1,128]
      -> d [1,T,C], t_en [1,512,T], dur [1,T]  (sigmoid-summed durations, speed=1)
  B kokoro_pred_prosody.onnx: en [1,C,L], style_p [1,128]
      -> F0 [1,2L], N [1,2L]        (ProsodyPredictor.F0Ntrain)

Runtime recipe (port of chain_sentence.py):
  dur/speed -> round&clamp -> aln [T,L] -> en = d^T @ aln -> graph B
  asr = t_en @ aln; bucket-fit speed so L == bucket (f20/f60/f100).

Batch is fixed to 1; masks are all-false (no padding at batch 1), built inside
the wrapper. T and L are dynamic axes.

Run: /home/comrade/venv-litert/bin/python export_predictor_onnx.py
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path("/home/comrade/homelab/models/src/kokoro")))
sys.path.insert(0, str(Path("/home/comrade/homelab/iree-stack/GoogleBeta/kokoro-g5")))
from export_kokoro import install_import_stubs, load_kmodel  # noqa: E402

OUT = Path(__file__).resolve().parent


class OnnxDurationEncoder(nn.Module):
    """DurationEncoder without pack_padded_sequence.

    UDTTSR runs batch=1 with no padding inside these token buckets. Direct LSTM
    execution is equivalent for that path and avoids ONNX TopK/Sort export noise
    from pack_padded_sequence(enforce_sorted=False).
    """

    def __init__(self, enc):
        super().__init__()
        self.lstms = enc.lstms
        self.dropout = enc.dropout

    def forward(self, x, style, m):
        masks = m
        x = x.permute(2, 0, 1)
        s = style.expand(x.shape[0], x.shape[1], -1)
        x = torch.cat([x, s], axis=-1)
        x.masked_fill_(masks.unsqueeze(-1).transpose(0, 1), 0.0)
        x = x.transpose(0, 1)
        x = x.transpose(-1, -2)
        for block in self.lstms:
            if block.__class__.__name__ == "AdaLayerNorm":
                x = block(x.transpose(-1, -2), style).transpose(-1, -2)
                x = torch.cat([x, s.permute(1, 2, 0)], axis=1)
                x.masked_fill_(masks.unsqueeze(-1).transpose(-1, -2), 0.0)
            else:
                x = x.transpose(-1, -2)
                x, _ = block(x)
                x = F.dropout(x, p=self.dropout, training=False)
                x = x.transpose(-1, -2)
        return x.transpose(-1, -2)


class OnnxTextEncoder(nn.Module):
    """TextEncoder without pack_padded_sequence for batch=1/no-pad export."""

    def __init__(self, enc):
        super().__init__()
        self.embedding = enc.embedding
        self.cnn = enc.cnn
        self.lstm = enc.lstm

    def forward(self, x, m):
        x = self.embedding(x)
        x = x.transpose(1, 2)
        m = m.unsqueeze(1)
        x.masked_fill_(m, 0.0)
        for c in self.cnn:
            x = c(x)
            x.masked_fill_(m, 0.0)
        x = x.transpose(1, 2)
        x, _ = self.lstm(x)
        x = x.transpose(-1, -2)
        x.masked_fill_(m, 0.0)
        return x


class PredEncoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.bert = m.bert
        self.bert_encoder = m.bert_encoder
        self.pred_text_encoder = OnnxDurationEncoder(m.predictor.text_encoder)
        self.lstm = m.predictor.lstm
        self.duration_proj = m.predictor.duration_proj
        self.text_encoder = OnnxTextEncoder(m.text_encoder)

    def forward(self, input_ids, style_p):
        T = input_ids.shape[-1]
        lengths = torch.full((1,), T, dtype=torch.long)
        mask = torch.zeros((1, T), dtype=torch.bool)
        bert_dur = self.bert(input_ids, attention_mask=(~mask).int())
        d_en = self.bert_encoder(bert_dur).transpose(-1, -2)
        d = self.pred_text_encoder(d_en, style_p, mask)
        x, _ = self.lstm(d)
        dur = torch.sigmoid(self.duration_proj(x)).sum(axis=-1)
        t_en = self.text_encoder(input_ids, mask)
        return d, t_en, dur


class PredProsody(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.p = m.predictor

    def forward(self, en, style_p):
        return self.p.F0Ntrain(en, style_p)


def main():
    install_import_stubs()
    torch.manual_seed(0)
    m = load_kmodel(disable_complex=True)

    ids = torch.randint(1, 100, (1, 12), dtype=torch.long)
    ids[0, 0] = 0; ids[0, -1] = 0
    style_p = torch.randn(1, 128)

    enc = PredEncoder(m).eval()
    with torch.no_grad():
        d, t_en, dur = enc(ids, style_p)
    print(f"A ref: d{tuple(d.shape)} t_en{tuple(t_en.shape)} dur{tuple(dur.shape)}")
    torch.onnx.export(
        enc, (ids, style_p), str(OUT / "kokoro_pred_encoder.onnx"),
        input_names=["input_ids", "style_p"],
        output_names=["d", "t_en", "dur"],
        dynamic_axes={"input_ids": {1: "T"}, "d": {1: "T"}, "t_en": {2: "T"}, "dur": {1: "T"}},
        opset_version=17, dynamo=False)

    L = 60
    en = torch.randn(1, d.shape[-1], L)
    pro = PredProsody(m).eval()
    with torch.no_grad():
        F0, N = pro(en, style_p)
    print(f"B ref: F0{tuple(F0.shape)} N{tuple(N.shape)}")
    torch.onnx.export(
        pro, (en, style_p), str(OUT / "kokoro_pred_prosody.onnx"),
        input_names=["en", "style_p"], output_names=["F0", "N"],
        dynamic_axes={"en": {2: "L"}, "F0": {1: "L2"}, "N": {1: "L2"}},
        opset_version=17, dynamo=False)

    # --- verify with onnxruntime vs PyTorch, incl. a DIFFERENT seq len ---
    import onnxruntime as ort
    sa = ort.InferenceSession(str(OUT / "kokoro_pred_encoder.onnx"))
    sb = ort.InferenceSession(str(OUT / "kokoro_pred_prosody.onnx"))

    ids2 = torch.randint(1, 100, (1, 27), dtype=torch.long)
    ids2[0, 0] = 0; ids2[0, -1] = 0
    with torch.no_grad():
        d2, t2, dur2 = enc(ids2, style_p)
    ra = sa.run(None, {"input_ids": ids2.numpy(), "style_p": style_p.numpy()})
    for name, ref, got in [("d", d2, ra[0]), ("t_en", t2, ra[1]), ("dur", dur2, ra[2])]:
        err = float(np.abs(ref.numpy() - got).max())
        print(f"A {name}: max err {err:.2e}")

    en2 = torch.randn(1, d.shape[-1], 100)
    with torch.no_grad():
        F02, N2 = pro(en2, style_p)
    rb = sb.run(None, {"en": en2.numpy(), "style_p": style_p.numpy()})
    for name, ref, got in [("F0", F02, rb[0]), ("N", N2, rb[1])]:
        err = float(np.abs(ref.numpy() - got).max())
        print(f"B {name}: max err {err:.2e}")
    print("sizes:", {p.name: p.stat().st_size for p in OUT.glob('*.onnx')})


if __name__ == "__main__":
    main()
