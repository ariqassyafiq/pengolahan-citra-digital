#!/usr/bin/env python3
"""
Ekspor checkpoint hasil training (best.pt) ke ONNX untuk aplikasi Android.

    python ml/export_onnx.py --ckpt runs/convnext_tiny_tomato/best.pt

Hasil:
  app/src/main/assets/model.onnx.part00, part01, ...  (int8 dinamis ~28 MB, dipecah <=20 MB
                                   agar bisa di-upload lewat web GitHub yang membatasi 25 MB/file)
  app/src/main/assets/labels.txt   (urutan kelas)
  ml/build/model_fp32.onnx         (fp32 ~112 MB, TIDAK di-commit: batas GitHub 100 MB)
Opsi: --no-quantize (fp32, APK jadi >100 MB), --no-split (satu file model.onnx).
"""
import argparse
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_convnext_tomato import ConvNeXtTinyMT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--assets", default=str(HERE.parent / "app/src/main/assets"))
    ap.add_argument("--no-quantize", action="store_true")
    ap.add_argument("--no-split", action="store_true")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    classes, size = ck["classes"], ck["img_size"]
    model = ConvNeXtTinyMT(len(classes), pretrained=False)
    model.load_state_dict(ck["model"])
    model.eval()

    assets = Path(a.assets)
    assets.mkdir(parents=True, exist_ok=True)
    build = HERE / "build"
    build.mkdir(exist_ok=True)
    fp32 = build / "model_fp32.onnx"
    torch.onnx.export(model, torch.randn(1, 3, size, size), str(fp32),
                      input_names=["input"], output_names=["logits", "box"],
                      opset_version=17, dynamo=False)
    (assets / "labels.txt").write_text("\n".join(classes) + "\n")

    target = assets / "model.onnx"
    if a.no_quantize:
        shutil.copy(fp32, target)
    else:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(fp32), str(target), weight_type=QuantType.QInt8)
    import onnx
    m = onnx.load(str(target))
    if m.ir_version > 9:  # agar kompatibel dengan ONNX Runtime Android 1.19
        m.ir_version = 9
        onnx.save(m, str(target))
    for old in assets.glob("model.onnx.part*"):
        old.unlink()
    if not a.no_split:
        data = target.read_bytes()
        chunk = 20 * 1024 * 1024
        for i in range(0, len(data), chunk):
            (assets / f"model.onnx.part{i // chunk:02d}").write_bytes(data[i:i + chunk])
        target.unlink()
    print(f"Epoch checkpoint: {ck.get('epoch')} | input {size}x{size} | kelas: {classes}")
    total = sum(f.stat().st_size for f in assets.glob("model.onnx*"))
    print(f"model di assets: {total / 1e6:.1f} MB (ir_version={m.ir_version})")


if __name__ == "__main__":
    main()
