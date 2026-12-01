"""
Analysis for the FOCUS CTR project. Run AFTER train_v2.py (needs its /kaggle/working/preds folder).

Kaggle cell:   !python analyze.py            (paths are auto-detected)
Elsewhere:     python analyze.py PREDS_DIR DATASET_ROOT OUT_DIR

Outputs (OUT_DIR): report.txt, bland_altman.png, ctr_scatter.png

What it computes
  1. Per-model Dice / IoU: mean +- std over seeds, and a 95% bootstrap CI over the test images.
  2. Selected paired comparisons between models (per-image, seed-averaged): mean difference with a 95%
     bootstrap CI and a Wilcoxon signed-rank p-value. P-values are unadjusted for multiple testing.
  3. CTR (cardiac area / thorax area): spread of the ground truth, error of a "predict the
     average for every image" baseline, and per-model MAE, RMSE, Pearson r, Bland-Altman bias
     and 95% limits of agreement, from (a) raw predicted-mask areas and (b) ellipse fits.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import wilcoxon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(0)
N_BOOT = 5000


# ----------------------------------------------------------------------------- helpers
def dice_iou(p, g):
    inter, s, u = (p & g).sum(), p.sum() + g.sum(), (p | g).sum()
    return (1.0, 1.0) if s == 0 else (2 * inter / s, inter / u)


def per_image_scores(pred, gt):
    """pred, gt: (N,2,H,W) bool -> dict of (N,) arrays."""
    out = {k: np.zeros(len(gt)) for k in ("dice_c", "iou_c", "dice_t", "iou_t")}
    for i in range(len(gt)):
        for ci, tag in ((0, "c"), (1, "t")):
            d, j = dice_iou(pred[i, ci], gt[i, ci])
            out[f"dice_{tag}"][i], out[f"iou_{tag}"][i] = d, j
    return out


def area_ctr(masks):
    return masks[:, 0].sum((1, 2)) / np.maximum(1, masks[:, 1].sum((1, 2)))


def ellipse_area(mask):
    """Area of the ellipse fitted to the largest connected region; falls back to pixel area."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return 0.0
    c = max(cs, key=cv2.contourArea)
    if len(c) < 5:
        return float(mask.sum())
    (_, _), (w, h), _ = cv2.fitEllipse(c)
    return float(np.pi * w * h / 4)


def ellipse_ctr(masks):
    return np.array([ellipse_area(m[0]) / max(1.0, ellipse_area(m[1])) for m in masks])


def read_gt_ellipse_ctr(dataset_root, ids):
    """CTR straight from the annotation files: (A*B cardiac) / (A*B thorax). Convention-free."""
    out = []
    for sid in ids:
        vals = {}
        for line in (Path(dataset_root) / "testing" / "annfiles_ellipse" / f"{sid}.txt").read_text().splitlines():
            p = line.split()
            if len(p) >= 6:
                vals[p[5].lower()] = float(p[2]) * float(p[3])
        out.append(vals["cardiac"] / vals["thorax"])
    return np.array(out)


def boot_ci(x, stat=np.mean):
    idx = RNG.integers(0, len(x), (N_BOOT, len(x)))
    b = np.array([stat(x[i]) for i in idx])
    return np.percentile(b, [2.5, 97.5])


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")


def ctr_metrics(pred, gt):
    d = pred - gt
    return dict(mae=np.mean(np.abs(d)), rmse=np.sqrt(np.mean(d ** 2)), r=pearson(pred, gt),
                bias=d.mean(), loa_lo=d.mean() - 1.96 * d.std(ddof=1), loa_hi=d.mean() + 1.96 * d.std(ddof=1))


def ms(v):
    return f"{np.mean(v):.3f}±{np.std(v):.3f}"


# ----------------------------------------------------------------------------- main
def main(preds_dir, dataset_root, out_dir):
    preds_dir, out_dir = Path(preds_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    g = np.load(preds_dir / "gt.npz")
    gt, ids = g["gt"], [str(x) for x in g["ids"]]
    n = len(gt)

    runs = {}
    for f in sorted(preds_dir.glob("*_seed*.npz")):
        model, seed = f.stem.rsplit("_seed", 1)
        runs.setdefault(model, {})[int(seed)] = np.load(f)["pred"]
    models = sorted(runs, key=lambda m: ("fcn" in m, "attn" in m, "_w" in m, m))
    L = []
    P = L.append

    # 1. segmentation scores
    scores = {m: {s: per_image_scores(p, gt) for s, p in runs[m].items()} for m in models}
    avg = {m: {k: np.mean([scores[m][s][k] for s in scores[m]], 0) for k in ("dice_c", "iou_c", "dice_t", "iou_t")}
           for m in models}
    P(f"Test images: {n}; models: {', '.join(models)}; seeds per model: "
      f"{', '.join(str(len(runs[m])) for m in models)}\n")
    P("SEGMENTATION (mean±std over seeds | 95% bootstrap CI over images of the seed-averaged score)")
    P(f"{'model':12s} {'Dice cardiac':>14s} {'CI':>16s} {'Dice thorax':>14s} {'CI':>16s} {'IoU c':>13s} {'IoU t':>13s}")
    for m in models:
        row = f"{m:12s}"
        for k in ("dice_c", "dice_t"):
            per_seed = [scores[m][s][k].mean() for s in scores[m]]
            lo, hi = boot_ci(avg[m][k])
            row += f" {ms(per_seed):>14s} {f'[{lo:.3f},{hi:.3f}]':>16s}"
        for k in ("iou_c", "iou_t"):
            row += f" {ms([scores[m][s][k].mean() for s in scores[m]]):>13s}"
        P(row)

    # 2. paired comparisons
    P("\nPAIRED COMPARISONS (A minus B, per-image, seed-averaged). Wilcoxon p; p<0.05 is NOT corrected for multiple tests.")
    pairs = [("attn_unet", "unet"), ("attn_unet_w", "unet_w"), ("fcn", "unet"), ("fcn", "attn_unet"),
             ("fcn", "unet_w"), ("fcn", "attn_unet_w"), ("unet_w", "unet")]
    P(f"{'A vs B':26s} {'class':8s} {'mean diff':>10s} {'95% CI':>18s} {'p':>8s}")
    for a, b in pairs:
        if a not in avg or b not in avg:
            continue
        for k, name in (("dice_c", "cardiac"), ("dice_t", "thorax")):
            d = avg[a][k] - avg[b][k]
            lo, hi = boot_ci(d)
            try:
                p = wilcoxon(d).pvalue
            except ValueError:
                p = float("nan")
            P(f"{a + ' vs ' + b:26s} {name:8s} {d.mean():+10.4f} {f'[{lo:+.4f},{hi:+.4f}]':>18s} {p:8.4f}")

    # 3. CTR
    gt_area = area_ctr(gt)
    gt_ell = read_gt_ellipse_ctr(dataset_root, ids) if dataset_root else None
    P("\nCTR = cardiac area / thorax area")
    P(f"ground truth from masks: mean={gt_area.mean():.3f} std={gt_area.std(ddof=1):.3f} "
      f"min={gt_area.min():.3f} max={gt_area.max():.3f}")
    if gt_ell is not None:
        P(f"ground truth from ellipse annotation files: mean={gt_ell.mean():.3f} std={gt_ell.std(ddof=1):.3f}; "
          f"correlation with mask-based CTR r={pearson(gt_area, gt_ell):.3f}")
    loo = (gt_area.sum() - gt_area) / (n - 1)  # leave-one-out mean: what a 'no-skill' predictor would say
    base = np.abs(loo - gt_area).mean()
    P(f"no-skill baseline (predict the mean CTR of the other images for every image): MAE={base:.4f}")
    P("A model is only useful for CTR if its MAE is clearly below that baseline and r is clearly above 0.\n")

    header = f"{'model':12s} {'MAE':>12s} {'RMSE':>12s} {'r':>12s} {'bias':>12s} {'LoA (mean of seeds)':>24s}"
    for title, fn, ref in (("(a) CTR from predicted-mask areas, vs mask-based ground truth", area_ctr, gt_area),
                           ("(b) CTR from ellipses fitted to predicted masks, vs ellipse-annotation ground truth",
                            ellipse_ctr, gt_ell)):
        if ref is None:
            continue
        P(title)
        P(header)
        store = {}
        for m in models:
            per_seed = [fn(runs[m][s]) for s in sorted(runs[m])]
            mets = [ctr_metrics(c, ref) for c in per_seed]
            store[m] = np.mean(per_seed, 0)
            lo = np.mean([x["loa_lo"] for x in mets]); hi = np.mean([x["loa_hi"] for x in mets])
            P(f"{m:12s} {ms([x['mae'] for x in mets]):>12s} {ms([x['rmse'] for x in mets]):>12s} "
              f"{ms([x['r'] for x in mets]):>12s} {ms([x['bias'] for x in mets]):>12s} {f'[{lo:+.3f},{hi:+.3f}]':>24s}")
        P("")
        tag = "area" if fn is area_ctr else "ellipse"
        fig, ax = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.6), sharey=True)
        fig2, ax2 = plt.subplots(1, len(models), figsize=(3.6 * len(models), 3.6), sharey=True)
        ax, ax2 = np.atleast_1d(ax), np.atleast_1d(ax2)
        for a, a2, m in zip(ax, ax2, models):
            avg_pred = store[m]
            mean_, diff = (avg_pred + ref) / 2, avg_pred - ref
            for axis in (a,):
                axis.scatter(mean_, diff, s=12)
                axis.axhline(diff.mean(), color="k")
                for sgn in (-1, 1):
                    axis.axhline(diff.mean() + sgn * 1.96 * diff.std(ddof=1), color="r", ls="--")
                axis.set_title(m); axis.set_xlabel("mean of predicted and true CTR")
            a2.scatter(ref, avg_pred, s=12)
            lim = [min(ref.min(), avg_pred.min()), max(ref.max(), avg_pred.max())]
            a2.plot(lim, lim, "k--", lw=1)
            a2.set_title(m); a2.set_xlabel("true CTR")
        ax[0].set_ylabel("predicted − true CTR"); ax2[0].set_ylabel("predicted CTR")
        fig.tight_layout(); fig.savefig(out_dir / f"bland_altman_{tag}.png", dpi=150)
        fig2.tight_layout(); fig2.savefig(out_dir / f"ctr_scatter_{tag}.png", dpi=150)
        plt.close("all")

    text = "\n".join(L)
    (out_dir / "report.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3:
        main(*a)
    else:
        work = Path("/kaggle/working")
        root = None
        for p in Path("/kaggle/input").rglob("testing"):
            if (p / "annfiles_ellipse").is_dir():
                root = p.parent
                break
        main(work / "preds", root, work / "analysis")