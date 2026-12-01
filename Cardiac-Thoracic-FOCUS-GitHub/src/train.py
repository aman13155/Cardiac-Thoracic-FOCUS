"""
FOCUS fetal heart + thorax segmentation and cardiothoracic ratio (CTR), for Kaggle. VERSION 2.

New in v2 (compared with train_kaggle.py)
  * Wide U-Net and Wide Attention U-Net (base=64); parameter counts are recorded during training.
  * Saves binary test predictions for every run to /kaggle/working/preds, plus ground truth,
    so analyze.py can compute confidence intervals, paired tests, CTR baselines and plots.
  * Uses the non-deprecated torch.amp API.
  * Expect roughly 3 hours on a Kaggle T4 for all 5 models x 3 seeds. To shorten, lower
    CFG["seeds"] or CFG["epochs"], or remove models from CFG["models"].

Setup on Kaggle
  1. Upload the FOCUS-dataset folder (training/validation/testing) as a Kaggle Dataset.
  2. New Notebook -> Add Data -> pick it -> Settings: Accelerator = GPU (T4 / P100).
  3. Paste this whole file into one cell (or upload it and run: !python train_kaggle.py).

What it does
  * Trains 5 models: U-Net, Attention U-Net, Wide U-Net, Wide Attention U-Net, and FCN (ResNet-50), each with several seeds.
  * Two output channels (cardiac, thorax); they overlap, so each is its own sigmoid mask.
  * Loss = 0.5*Dice + 0.5*BCE (same as your report). Best epoch chosen on the validation split.
  * Final numbers come from the testing split only: Dice / IoU per class, and the CTR
    (cardiac area / thorax area) predicted vs ground truth.
  * Writes results.csv, summary.txt and overlay images to /kaggle/working.

Image and mask sizes differ by 2 px (961x663 vs 959x661), so both are resized to the same
fixed size (W x H below). Metrics are computed at that size.
"""
import csv
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

CFG = dict(
    W=512, H=352,            # both divisible by 16
    epochs=60,
    batch=8,
    lr=1e-3,
    seeds=[0, 1, 2],
    models=["unet", "attn_unet", "unet_w", "attn_unet_w", "fcn"],
    hflip=False,             # off by default: flipping mimics a mirrored heart position
    out="/kaggle/working",
)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEV.type == "cuda"


# ----------------------------------------------------------------------------- data
def find_root():
    for base in (Path("/kaggle/input"), Path(".")):
        if base.exists():
            for p in base.rglob("training"):
                if (p / "images").is_dir() and (p.parent / "testing").is_dir():
                    return p.parent
    raise SystemExit("FOCUS-dataset folder not found. Add the dataset to the notebook.")


class FocusSet(Dataset):
    def __init__(self, root, split, train):
        W, H = CFG["W"], CFG["H"]
        d = Path(root) / split
        self.train = train
        self.items = []
        for ip in sorted((d / "images").iterdir()):
            if ip.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                continue
            sid = ip.stem
            img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
            mc = cv2.imread(str(d / "annfiles_mask" / f"{sid}-cardiac.png"), cv2.IMREAD_GRAYSCALE)
            mt = cv2.imread(str(d / "annfiles_mask" / f"{sid}-thorax.png"), cv2.IMREAD_GRAYSCALE)
            if img is None or mc is None or mt is None:
                print(f"[{split}] skipping {sid}: missing image or mask")
                continue
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
            masks = []
            for m in (mc, mt):
                m = ((m > 0).astype(np.uint8)) * 255
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
                masks.append((m > 127).astype(np.float32))
            self.items.append((sid, img, np.stack(masks, 0)))
        print(f"[{split}] loaded {len(self.items)} samples")

    def __len__(self):
        return len(self.items)

    def _augment(self, img, m):
        W, H = CFG["W"], CFG["H"]
        if CFG["hflip"] and random.random() < 0.5:
            img, m = img[:, ::-1], m[:, :, ::-1]
        ang, sc = random.uniform(-10, 10), random.uniform(0.9, 1.1)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, sc)
        M[:, 2] += (random.uniform(-0.05, 0.05) * W, random.uniform(-0.05, 0.05) * H)
        img = cv2.warpAffine(np.ascontiguousarray(img), M, (W, H), flags=cv2.INTER_LINEAR)
        m = np.stack([cv2.warpAffine(np.ascontiguousarray(c), M, (W, H), flags=cv2.INTER_NEAREST) for c in m])
        img = img.astype(np.float32) / 255.0
        img = np.clip(img * random.uniform(0.8, 1.2) + random.uniform(-0.1, 0.1), 0, 1)
        return img, m

    def __getitem__(self, i):
        sid, img, m = self.items[i]
        if self.train:
            img, m = self._augment(img, m)
        else:
            img = img.astype(np.float32) / 255.0
        x = torch.from_numpy((img - 0.5) / 0.5).unsqueeze(0).float()
        return x, torch.from_numpy(np.ascontiguousarray(m)).float()


# ----------------------------------------------------------------------------- models
def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class AttnGate(nn.Module):
    """Gate on a skip connection: g = upsampled decoder features, x = encoder skip."""
    def __init__(self, c):
        super().__init__()
        mid = max(c // 2, 8)
        self.wg = nn.Sequential(nn.Conv2d(c, mid, 1), nn.BatchNorm2d(mid))
        self.wx = nn.Sequential(nn.Conv2d(c, mid, 1), nn.BatchNorm2d(mid))
        self.psi = nn.Sequential(nn.Conv2d(mid, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())

    def forward(self, g, x):
        return x * self.psi(F.relu(self.wg(g) + self.wx(x)))


class UNet(nn.Module):
    def __init__(self, attn=False, base=32, n_out=2):
        super().__init__()
        ch = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList([block(1, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(4)])
        self.gates = nn.ModuleList([AttnGate(ch[i]) if attn else nn.Identity() for i in range(4)])
        self.dec = nn.ModuleList([block(ch[i] * 2, ch[i]) for i in range(4)])
        self.attn = attn
        self.head = nn.Conv2d(ch[0], n_out, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips[-1]
        for i in range(3, -1, -1):
            g = self.up[i](x)
            s = self.gates[i](g, skips[i]) if self.attn else skips[i]
            x = self.dec[i](torch.cat([g, s], 1))
        return self.head(x)


class FCN(nn.Module):
    """torchvision FCN with a ResNet-50 backbone, trained from scratch (no downloads needed)."""
    def __init__(self, n_out=2):
        super().__init__()
        from torchvision.models.segmentation import fcn_resnet50
        self.net = fcn_resnet50(weights=None, weights_backbone=None, num_classes=n_out, aux_loss=False)

    def forward(self, x):
        return self.net(x.repeat(1, 3, 1, 1))["out"]


def build(name):
    return {
        "unet": lambda: UNet(False, 32),
        "attn_unet": lambda: UNet(True, 32),
        "unet_w": lambda: UNet(False, 64),
        "attn_unet_w": lambda: UNet(True, 64),
        "fcn": FCN,
    }[name]()


# ----------------------------------------------------------------------------- loss / metrics
def seg_loss(logits, y):
    p = torch.sigmoid(logits)
    inter = (p * y).sum((2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)
    return 0.5 * dice.mean() + 0.5 * F.binary_cross_entropy_with_logits(logits, y)


def dice_iou(p, g):
    inter, s, u = (p & g).sum(), p.sum() + g.sum(), (p | g).sum()
    return (1.0, 1.0) if s == 0 else (2 * inter / s, inter / u)


@torch.no_grad()
def predict(model, ds):
    model.eval()
    probs = []
    for x, _ in DataLoader(ds, batch_size=CFG["batch"], shuffle=False, num_workers=2):
        with torch.amp.autocast(device_type=DEV.type, enabled=AMP):
            out = model(x.to(DEV))
        probs.append(torch.sigmoid(out.float()).cpu().numpy())
    return np.concatenate(probs, 0)


def evaluate(probs, ds):
    res = {k: [] for k in ("dice_c", "iou_c", "dice_t", "iou_t")}
    ctr_p, ctr_g = [], []
    for pr, (_, _, gt) in zip(probs, ds.items):
        p, g = pr > 0.5, gt > 0.5
        for ci, tag in ((0, "c"), (1, "t")):
            d, i = dice_iou(p[ci], g[ci])
            res[f"dice_{tag}"].append(d)
            res[f"iou_{tag}"].append(i)
        ctr_p.append(p[0].sum() / max(1, p[1].sum()))
        ctr_g.append(g[0].sum() / max(1, g[1].sum()))
    out = {k: float(np.mean(v)) for k, v in res.items()}
    out["ctr_mae"] = float(np.mean(np.abs(np.array(ctr_p) - np.array(ctr_g))))
    out["ctr_r"] = float(np.corrcoef(ctr_p, ctr_g)[0, 1]) if len(ctr_p) > 2 else float("nan")
    return out


def save_overlays(probs, ds, folder, n=6):
    folder.mkdir(parents=True, exist_ok=True)
    for pr, (sid, img, gt) in list(zip(probs, ds.items))[:n]:
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for ci in (0, 1):
            for mask, colour in (((gt[ci] > 0.5), (0, 255, 0)), ((pr[ci] > 0.5), (0, 0, 255))):
                cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cs, -1, colour, 2)
        cv2.imwrite(str(folder / f"{sid}.png"), vis)  # green = ground truth, red = prediction


# ----------------------------------------------------------------------------- training
def run(name, seed, train_ds, val_ds, test_ds):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = build(name).to(DEV)
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    loader = DataLoader(train_ds, batch_size=CFG["batch"], shuffle=True, num_workers=2, drop_last=True)
    best, best_state, t0 = -1, None, time.time()
    for ep in range(CFG["epochs"]):
        model.train()
        for x, y in loader:
            x, y = x.to(DEV), y.to(DEV)
            with torch.amp.autocast(device_type=DEV.type, enabled=AMP):
                logits = model(x)
            loss = seg_loss(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        v = evaluate(predict(model, val_ds), val_ds)
        score = (v["dice_c"] + v["dice_t"]) / 2
        if score > best:
            best, best_state = score, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        if ep % 10 == 0 or ep == CFG["epochs"] - 1:
            print(f"  {name} seed{seed} ep{ep:3d} loss={loss.item():.3f} val_dice={score:.3f} best={best:.3f}")
    model.load_state_dict(best_state)
    probs = predict(model, test_ds)
    res = evaluate(probs, test_ds)
    res.update(model=name, seed=seed, val_dice=best, params_M=n_par, minutes=(time.time() - t0) / 60)
    pdir = Path(CFG["out"]) / "preds"
    pdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pdir / f"{name}_seed{seed}.npz", pred=(probs > 0.5))
    if seed == CFG["seeds"][0]:
        save_overlays(probs, test_ds, Path(CFG["out"]) / "overlays" / name)
    return res


def main():
    root = find_root()
    print("dataset:", root, "| device:", DEV)
    tr = FocusSet(root, "training", True)
    va = FocusSet(root, "validation", False)
    te = FocusSet(root, "testing", False)
    pdir = Path(CFG["out"]) / "preds"
    pdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pdir / "gt.npz", gt=np.stack([m for _, _, m in te.items]).astype(bool),
                        ids=np.array([sid for sid, _, _ in te.items]))
    rows = []
    for name in CFG["models"]:
        for seed in CFG["seeds"]:
            rows.append(run(name, seed, tr, va, te))
            print("   test:", {k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()})
    out = Path(CFG["out"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    lines = [f"{'model':10s} {'Dice cardiac':>14s} {'Dice thorax':>14s} {'IoU cardiac':>14s} {'IoU thorax':>14s} {'CTR MAE':>14s} {'CTR r':>12s}"]
    for name in CFG["models"]:
        r = [x for x in rows if x["model"] == name]
        def ms(k): return f"{np.mean([x[k] for x in r]):.3f}±{np.std([x[k] for x in r]):.3f}"
        lines.append(f"{name:10s} {ms('dice_c'):>14s} {ms('dice_t'):>14s} {ms('iou_c'):>14s} {ms('iou_t'):>14s} {ms('ctr_mae'):>14s} {ms('ctr_r'):>12s}")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text)
    print("\nTEST SET (mean±std over seeds)\n" + text)


if __name__ == "__main__":
    main()