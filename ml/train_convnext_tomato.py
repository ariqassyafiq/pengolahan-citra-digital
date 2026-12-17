#!/usr/bin/env python3
"""
Klasifikasi penyakit daun tomat dengan ConvNeXt-Tiny + regresi bounding box.

Dataset : Roboflow "tomato-4" (Pascal VOC: train/valid/test, satu objek per gambar)
Model   : ConvNeXt-Tiny (torchvision, bobot ImageNet) -> head klasifikasi + head bounding box
Training: jumlah epoch tetap (default 100), TANPA early stopping.
          Checkpoint terbaik (val accuracy tertinggi) disimpan sebagai best.pt,
          tetapi training tetap berjalan sampai epoch terakhir.

Contoh:
    python train_convnext_tomato.py --data tomato-4.zip
    python train_convnext_tomato.py --data tomato-4.zip --resume      # lanjut bila terputus
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import time
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.ops import box_iou, generalized_box_iou_loss
from torchvision.transforms import v2

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from sklearn.metrics import classification_report, confusion_matrix

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# Argumen
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="ConvNeXt-Tiny - dataset daun tomat")
    p.add_argument("--data", required=True, help="folder dataset (berisi train/valid/test) atau file .zip")
    p.add_argument("--out", default="runs/convnext_tiny_tomato", help="folder output")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-4, help="learning rate backbone")
    p.add_argument("--head-lr", type=float, default=1e-3, help="learning rate head")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=5, help="epoch warmup linear")
    p.add_argument("--box-weight", type=float, default=2.0, help="bobot loss bounding box")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true", help="jangan pakai bobot ImageNet")
    p.add_argument("--subset", type=int, default=0, help="(uji cepat) ambil N sampel acak per split")
    p.add_argument("--resume", action="store_true", help="lanjutkan dari resume.pt di folder output")
    p.add_argument("--ckpt-every", type=int, default=5, help="simpan resume.pt tiap N epoch")
    p.add_argument("--max-seconds", type=float, default=0, help="hentikan rapi & simpan resume.pt bila waktu habis (0 = tanpa batas)")
    p.add_argument("--grid-n", type=int, default=16, help="jumlah foto pada grid bounding box")
    return p.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def resolve_data(path: str, out: Path) -> Path:
    p = Path(path)
    if p.suffix.lower() == ".zip":
        dest = out / "_data"
        if not dest.exists():
            print(f"Mengekstrak {p} -> {dest}")
            with zipfile.ZipFile(p) as z:
                z.extractall(dest)
        p = dest
    if not (p / "train").exists():
        subs = [d for d in p.iterdir() if d.is_dir() and (d / "train").exists()]
        if not subs:
            raise FileNotFoundError(f"Folder 'train' tidak ditemukan di {p}")
        p = subs[0]
    return p


def parse_split(split_dir: Path):
    """Baca anotasi Pascal VOC. Label diambil dari XML (bukan dari nama file)."""
    items = []
    for xml_path in sorted(split_dir.glob("*.xml")):
        root = ET.parse(xml_path).getroot()
        obj = root.find("object")
        name = obj.find("name").text.strip()
        bb = obj.find("bndbox")
        W = float(root.find("size/width").text)
        H = float(root.find("size/height").text)
        x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        items.append((xml_path.with_suffix(".jpg"), name, [x1 / W, y1 / H, x2 / W, y2 / H]))
    return items


class TomatoDS(Dataset):
    """Seluruh gambar di-resize & disimpan di RAM (uint8) agar training cepat."""

    def __init__(self, items, class_to_idx, img_size, train):
        self.paths = [p for p, _, _ in items]
        self.names = [n for _, n, _ in items]
        self.labels = torch.tensor([class_to_idx[n] for n in self.names], dtype=torch.long)
        self.boxes = torch.tensor([b for _, _, b in items], dtype=torch.float32)
        self.imgs = []
        for p in self.paths:
            im = Image.open(p).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
            self.imgs.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1))
        self.train = train
        self.color = v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02)
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        img, box = self.imgs[i], self.boxes[i].clone()
        if self.train:
            if torch.rand(1).item() < 0.5:  # flip horizontal
                img = img.flip(-1)
                box = torch.stack([1 - box[2], box[1], 1 - box[0], box[3]])
            if torch.rand(1).item() < 0.5:  # flip vertikal
                img = img.flip(-2)
                box = torch.stack([box[0], 1 - box[3], box[2], 1 - box[1]])
            img = self.color(img)
        img = (img.float() / 255.0 - self.mean) / self.std
        return img, self.labels[i], box, i


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class ConvNeXtTinyMT(nn.Module):
    """ConvNeXt-Tiny + head klasifikasi + head bounding box (xyxy ternormalisasi 0..1)."""

    def __init__(self, n_classes: int, pretrained: bool = True):
        super().__init__()
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            base = models.convnext_tiny(weights=weights)
        except Exception as e:  # biasanya gagal unduh bobot
            raise RuntimeError(
                f"Gagal memuat bobot pretrained ({e}). Periksa koneksi internet, "
                "atau jalankan dengan --no-pretrained."
            ) from e
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.norm = base.classifier[0]  # LayerNorm2d(768) bawaan ConvNeXt
        self.cls = nn.Sequential(nn.Dropout(0.2), nn.Linear(768, n_classes))
        self.box = nn.Sequential(nn.Linear(768, 256), nn.GELU(), nn.Linear(256, 4))
        # inisialisasi box awal: kotak di tengah dengan ukuran ~90% gambar
        nn.init.normal_(self.box[-1].weight, std=0.01)
        with torch.no_grad():
            self.box[-1].bias.copy_(torch.tensor([0.0, 0.0, 2.2, 2.2]))

    def backbone_params(self):
        return list(self.features.parameters()) + list(self.norm.parameters())

    def head_params(self):
        return list(self.cls.parameters()) + list(self.box.parameters())

    def forward(self, x):
        f = self.norm(self.pool(self.features(x))).flatten(1)
        logits = self.cls(f)
        cx, cy, w, h = torch.sigmoid(self.box(f)).unbind(1)
        box = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1)
        return logits, box


def compute_loss(logits, pbox, y, b, box_w):
    ce = F.cross_entropy(logits, y)
    l1 = F.l1_loss(pbox, b)
    giou = generalized_box_iou_loss(pbox, b, reduction="mean")
    return ce + box_w * (l1 + giou)


# --------------------------------------------------------------------------- #
# Training / evaluasi
# --------------------------------------------------------------------------- #
def train_one_epoch(model, loader, opt, scaler, device, use_amp, box_w):
    model.train()
    n = loss_sum = correct = iou_sum = 0
    for x, y, b, _ in loader:
        x, y, b = x.to(device), y.to(device), b.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits, pbox = model(x)
        logits, pbox = logits.float(), pbox.float()
        loss = compute_loss(logits, pbox, y, b, box_w)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        bs = x.size(0)
        n += bs
        loss_sum += loss.item() * bs
        correct += (logits.argmax(1) == y).sum().item()
        iou_sum += box_iou(pbox.detach(), b).diag().sum().item()
    return {"loss": loss_sum / n, "acc": correct / n, "iou": iou_sum / n}


@torch.no_grad()
def evaluate(model, loader, device, use_amp, box_w):
    model.eval()
    n = loss_sum = 0
    probs_all, pbox_all, iou_all, y_all, idx_all = [], [], [], [], []
    for x, y, b, idx in loader:
        x, y, b = x.to(device), y.to(device), b.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits, pbox = model(x)
        logits, pbox = logits.float(), pbox.float()
        loss = compute_loss(logits, pbox, y, b, box_w)
        bs = x.size(0)
        n += bs
        loss_sum += loss.item() * bs
        probs_all.append(logits.softmax(1).cpu())
        pbox_all.append(pbox.clamp(0, 1).cpu())
        iou_all.append(box_iou(pbox.clamp(0, 1), b).diag().cpu())
        y_all.append(y.cpu())
        idx_all.append(idx)
    probs = torch.cat(probs_all)
    y = torch.cat(y_all)
    conf, pred = probs.max(1)
    ious = torch.cat(iou_all)
    return {
        "loss": loss_sum / n,
        "acc": (pred == y).float().mean().item(),
        "iou": ious.mean().item(),
        "labels": y.numpy(),
        "preds": pred.numpy(),
        "conf": conf.numpy(),
        "pbox": torch.cat(pbox_all).numpy(),
        "ious": ious.numpy(),
        "idx": torch.cat(idx_all).numpy(),
    }


def make_scheduler(opt, epochs, warmup):
    def fn(e):
        if e < warmup:
            return (e + 1) / warmup
        t = (e - warmup) / max(1, epochs - warmup)
        return max(0.01, 0.5 * (1 + math.cos(math.pi * t)))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=fn)


# --------------------------------------------------------------------------- #
# Grafik, confusion matrix, bounding box
# --------------------------------------------------------------------------- #
def plot_curves(history, best_epoch, path):
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(19, 5))
    for ax, (k, title) in zip(axes, [("loss", "Loss"), ("acc", "Accuracy"), ("iou", "Mean IoU bounding box")]):
        ax.plot(ep, [h["train_" + k] for h in history], label="Train", lw=2)
        ax.plot(ep, [h["val_" + k] for h in history], label="Validation", lw=2)
        if best_epoch > 0:
            ax.axvline(best_epoch, ls="--", c="gray", label=f"Best epoch ({best_epoch})")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("ConvNeXt-Tiny - grafik training vs validation")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm, classes, path, title):
    n = len(classes)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(max(18, 1.9 * n), max(8, 0.9 * n)))
    for ax, mat, sub, fmt in [(axes[0], cm, "Jumlah sampel", "d"), (axes[1], cmn, "Dinormalisasi per kelas (recall)", ".2f")]:
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(classes, rotation=45, ha="right")
        ax.set_yticklabels(classes)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Label sebenarnya")
        ax.set_title(f"{title} - {sub}")
        thr = mat.max() / 2 if mat.max() > 0 else 1
        for i in range(n):
            for j in range(n):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center", fontsize=8,
                        color="white" if mat[i, j] > thr else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def get_font(size):
    try:
        fp = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
        return ImageFont.truetype(fp, size)
    except Exception:
        return ImageFont.load_default()


def draw_annotated(path, gt_box, pred_box, true_name, pred_name, conf, iou, save_path):
    im = Image.open(path).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)
    lw = max(2, W // 200)
    font = get_font(max(14, W // 32))
    g = [gt_box[0] * W, gt_box[1] * H, gt_box[2] * W, gt_box[3] * H]
    p = [pred_box[0] * W, pred_box[1] * H, pred_box[2] * W, pred_box[3] * H]
    d.rectangle(g, outline=(0, 200, 0), width=lw)
    d.rectangle(p, outline=(230, 30, 30), width=lw)

    def tag(text, x, y, color):
        tb = d.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        y = min(max(0, y), H - th - 8)
        d.rectangle([x, y, x + tw + 8, y + th + 8], fill=color)
        d.text((x + 4, y + 2), text, fill="white", font=font)

    tag(f"Pred: {pred_name} {conf:.0%} | IoU {iou:.2f}", p[0], p[1] - max(14, W // 32) - 10, (200, 30, 30))
    tag(f"GT: {true_name}", g[0], g[3] + 2, (0, 140, 0))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(save_path, quality=90)


def bbox_grid(ds, res, classes, path, n, seed, title):
    rng = np.random.RandomState(seed)
    pick = rng.choice(len(ds), min(n, len(ds)), replace=False)
    cols = 4
    rows = math.ceil(len(pick) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.6, rows * 5.3))
    axes = np.atleast_1d(axes).ravel()
    pos = {int(i): k for k, i in enumerate(res["idx"])}
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, pick):
        k = pos[int(i)]
        im = Image.open(ds.paths[i]).convert("RGB")
        W, H = im.size
        ax.imshow(im)
        gt = ds.boxes[i].numpy() * np.array([W, H, W, H])
        pb = res["pbox"][k] * np.array([W, H, W, H])
        ax.add_patch(Rectangle((gt[0], gt[1]), gt[2] - gt[0], gt[3] - gt[1], fill=False, ec="lime", lw=2.5))
        ax.add_patch(Rectangle((pb[0], pb[1]), pb[2] - pb[0], pb[3] - pb[1], fill=False, ec="red", lw=2.5, ls="--"))
        ok = res["preds"][k] == res["labels"][k]
        ax.set_title(
            f"GT: {classes[res['labels'][k]]}\nPred: {classes[res['preds'][k]]} ({res['conf'][k]:.0%}) IoU {res['ious'][k]:.2f}",
            fontsize=9, color="green" if ok else "red")
    fig.suptitle(f"{title}  (hijau = ground truth, merah putus-putus = prediksi)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97], h_pad=2.5)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def report_split(name, ds, res, classes, out: Path, grid_n, seed):
    """Simpan confusion matrix, laporan klasifikasi, prediksi per foto, dan foto ber-bounding-box."""
    n = len(classes)
    labels = list(range(n))
    cm = confusion_matrix(res["labels"], res["preds"], labels=labels)
    np.savetxt(out / f"confusion_matrix_{name}.csv", cm, fmt="%d", delimiter=",",
               header=",".join(classes), comments="")
    plot_confusion(cm, classes, out / f"confusion_matrix_{name}.png", f"Confusion matrix ({name})")

    rep_txt = classification_report(res["labels"], res["preds"], labels=labels, target_names=classes,
                                    zero_division=0, digits=4)
    rep_json = classification_report(res["labels"], res["preds"], labels=labels, target_names=classes,
                                     zero_division=0, output_dict=True)
    (out / f"classification_report_{name}.txt").write_text(rep_txt)
    (out / f"classification_report_{name}.json").write_text(json.dumps(rep_json, indent=2))

    bbox_grid(ds, res, classes, out / f"bbox_grid_{name}.png", grid_n, seed, f"Validasi bounding box - {name}")

    pred_dir = out / f"{name}_predictions"
    with open(out / f"predictions_{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "true", "pred", "correct", "confidence", "iou",
                    "gt_x1", "gt_y1", "gt_x2", "gt_y2", "pred_x1", "pred_y1", "pred_x2", "pred_y2"])
        for k, i in enumerate(res["idx"]):
            i = int(i)
            ok = res["preds"][k] == res["labels"][k]
            gt, pb = ds.boxes[i].tolist(), res["pbox"][k].tolist()
            w.writerow([ds.paths[i].name, classes[res["labels"][k]], classes[res["preds"][k]], int(ok),
                        f"{res['conf'][k]:.4f}", f"{res['ious'][k]:.4f}"]
                       + [f"{v:.4f}" for v in gt] + [f"{v:.4f}" for v in pb])
            draw_annotated(ds.paths[i], gt, pb, classes[res["labels"][k]], classes[res["preds"][k]],
                           res["conf"][k], res["ious"][k],
                           pred_dir / ("benar" if ok else "salah") / (ds.paths[i].stem + ".jpg"))
    print(f"\n=== {name.upper()}  acc={res['acc']:.4f}  mean IoU={res['iou']:.4f}  loss={res['loss']:.4f}")
    print(rep_txt)
    return {"loss": res["loss"], "accuracy": res["acc"], "mean_iou": res["iou"],
            "macro_f1": rep_json["macro avg"]["f1-score"], "weighted_f1": rep_json["weighted avg"]["f1-score"]}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def save_history(history, path):
    keys = ["epoch", "train_loss", "train_acc", "train_iou", "val_loss", "val_acc", "val_iou", "lr", "time_s"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for h in history:
            w.writerow({k: h[k] for k in keys})
    (path.with_suffix(".json")).write_text(json.dumps(history, indent=2))


def main():
    args = parse_args()
    t_start = time.time()
    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device} | torch {torch.__version__}")

    root = resolve_data(args.data, out)
    splits = {s: parse_split(root / s) for s in ("train", "valid", "test")}
    classes = sorted({n for items in splits.values() for _, n, _ in items})
    c2i = {c: i for i, c in enumerate(classes)}
    if args.subset:
        rng = random.Random(args.seed)
        splits = {s: rng.sample(v, min(args.subset, len(v))) for s, v in splits.items()}
    print(f"{len(classes)} kelas: {classes}")
    print({s: len(v) for s, v in splits.items()})
    (out / "class_names.json").write_text(json.dumps(classes, indent=2))

    ds = {s: TomatoDS(v, c2i, args.img_size, train=(s == "train")) for s, v in splits.items()}
    workers = args.workers
    kw = dict(num_workers=workers, persistent_workers=workers > 0, pin_memory=use_amp)
    train_loader = DataLoader(ds["train"], batch_size=args.batch_size, shuffle=True, **kw)
    eval_loaders = {s: DataLoader(ds[s], batch_size=64, shuffle=False, **kw) for s in ("valid", "test")}

    model = ConvNeXtTinyMT(len(classes), pretrained=not args.no_pretrained).to(device)
    print(f"Parameter: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    opt = torch.optim.AdamW(
        [{"params": model.backbone_params(), "lr": args.lr},
         {"params": model.head_params(), "lr": args.head_lr}],
        weight_decay=args.weight_decay)
    sched = make_scheduler(opt, args.epochs, args.warmup)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config = {**vars(args), "classes": classes, "device": str(device),
              "torch": torch.__version__, "python": platform.python_version(),
              "early_stopping": False}
    (out / "config.json").write_text(json.dumps(config, indent=2))

    history, start_epoch = [], 0
    best = {"val_acc": -1.0, "val_loss": float("inf"), "epoch": 0}
    resume_path = out / "resume.pt"
    if args.resume and resume_path.exists():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        history, best, start_epoch = ck["history"], ck["best"], ck["epoch"]
        print(f"Melanjutkan dari epoch {start_epoch}")

    # ---- loop training: selalu berjalan sampai args.epochs (tanpa early stopping) ----
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, opt, scaler, device, use_amp, args.box_weight)
        lr = opt.param_groups[0]["lr"]
        sched.step()
        va = evaluate(model, eval_loaders["valid"], device, use_amp, args.box_weight)
        rec = {"epoch": epoch + 1, "train_loss": tr["loss"], "train_acc": tr["acc"], "train_iou": tr["iou"],
               "val_loss": va["loss"], "val_acc": va["acc"], "val_iou": va["iou"],
               "lr": lr, "time_s": time.time() - t0}
        history.append(rec)

        if va["acc"] > best["val_acc"] or (va["acc"] == best["val_acc"] and va["loss"] < best["val_loss"]):
            best = {"val_acc": va["acc"], "val_loss": va["loss"], "epoch": epoch + 1}
            torch.save({"model": model.state_dict(), "classes": classes, "img_size": args.img_size,
                        "epoch": epoch + 1, "val_acc": va["acc"]}, out / "best.pt")
        print(f"Epoch {epoch + 1:03d}/{args.epochs} | train loss {tr['loss']:.4f} acc {tr['acc']:.4f} iou {tr['iou']:.3f}"
              f" | val loss {va['loss']:.4f} acc {va['acc']:.4f} iou {va['iou']:.3f}"
              f" | lr {lr:.2e} | {rec['time_s']:.1f}s" + ("  *best" if best["epoch"] == epoch + 1 else ""), flush=True)

        save_history(history, out / "history.csv")
        if (epoch + 1) % 10 == 0:
            plot_curves(history, best["epoch"], out / "training_curves.png")
        out_of_time = (args.max_seconds and epoch + 1 < args.epochs
                       and time.time() - t_start + rec["time_s"] * 1.15 > args.max_seconds)
        if ((epoch + 1) % args.ckpt_every == 0 or out_of_time) and epoch + 1 < args.epochs:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "history": history, "best": best, "epoch": epoch + 1}, resume_path)
        if out_of_time:
            print(f"[batas waktu potongan] berhenti setelah epoch {epoch + 1}; lanjutkan dengan --resume", flush=True)
            return

    # ---- simpan hasil akhir ----
    torch.save({"model": model.state_dict(), "classes": classes, "img_size": args.img_size,
                "epoch": len(history)}, out / "last.pt")
    plot_curves(history, best["epoch"], out / "training_curves.png")
    resume_path.unlink(missing_ok=True)

    # ---- evaluasi memakai checkpoint terbaik ----
    ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    summary = {"best_epoch": best["epoch"], "epochs_trained": len(history),
               "total_train_time_min": round(sum(h["time_s"] for h in history) / 60, 2)}
    for name in ("valid", "test"):
        res = evaluate(model, eval_loaders[name], device, use_amp, args.box_weight)
        summary[name] = report_split(name, ds[name], res, classes, out, args.grid_n, args.seed)
    (out / "metrics_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSemua hasil tersimpan di:", out.resolve())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
