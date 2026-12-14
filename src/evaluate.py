"""
evaluate.py  —  3. Kişi
Piksel IoU, Dice, piksel AUROC, alan farkı medyanı, kusur türüne göre recall
ve en çok kaçan türden örnek görseller.

Girdi (results/): scores.csv (1. Kişi), maps.npy + map_paths.csv + pixel_threshold.txt (2. Kişi)

python -m src.evaluate
python -m src.evaluate --random-maps
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

from src.data import IMG_SIZE, PROJECT_ROOT, RESULTS_DIR, load_mask

FIG_DIR = RESULTS_DIR / "figures"


def load_inputs(random_maps: bool = False, seed: int = 42):
    df = pd.read_csv(RESULTS_DIR / "scores.csv")
    if random_maps:
        rng = np.random.default_rng(seed)
        maps = rng.random((len(df), IMG_SIZE, IMG_SIZE), dtype=np.float32)
        thr = float(np.percentile(maps[df.label.values == 0], 99.5))
        return df, maps, thr
    maps = np.load(RESULTS_DIR / "maps.npy")
    order = pd.read_csv(RESULTS_DIR / "map_paths.csv")["path"].tolist()
    if order != df["path"].tolist():
        raise ValueError("maps.npy sırası scores.csv ile aynı değil")
    thr = float((RESULTS_DIR / "pixel_threshold.txt").read_text().strip())
    return df, maps, thr


def pixel_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    inter = int((pred & gt).sum())
    union = int((pred | gt).sum())
    return {
        "iou": inter / max(union, 1),
        "dice": 2 * inter / max(int(pred.sum()) + int(gt.sum()), 1),
        "pred_area": int(pred.sum()),
        "gt_area": int(gt.sum()),
        "area_diff": int(pred.sum()) - int(gt.sum()),
    }


def evaluate(df: pd.DataFrame, maps: np.ndarray, thr: float):
    rows, all_maps, all_gt = [], [], []
    for i in np.flatnonzero(df.label.values == 1):
        gt = load_mask(PROJECT_ROOT / df.path[i])
        rows.append({"path": df.path[i], "defect_type": df.defect_type[i],
                     **pixel_scores(maps[i] > thr, gt)})
        all_maps.append(maps[i].ravel())
        all_gt.append(gt.ravel())
    per_image = pd.DataFrame(rows)
    pixel_auroc = roc_auc_score(np.concatenate(all_gt), np.concatenate(all_maps))

    by_type = df[df.label == 1].groupby("defect_type").agg(
        n=("pred", "size"), yakalanan=("pred", "sum"), recall=("pred", "mean"))
    by_type = by_type.join(per_image.groupby("defect_type")[["iou", "dice"]].mean())
    by_type = by_type.join(per_image.groupby("defect_type")["area_diff"].median())

    good = df.label == 0
    summary = {
        "pixel_auroc": pixel_auroc,
        "iou": per_image.iou.mean(),
        "dice": per_image.dice.mean(),
        "area_diff_median": per_image.area_diff.median(),
        "pixel_threshold": thr,
        "image_recall": df.pred[~good].mean(),
        "false_alarm": df.pred[good].mean(),
        "n_defect": int((~good).sum()),
    }
    return summary, per_image, by_type


def save_missed(df: pd.DataFrame, maps: np.ndarray, thr: float, by_type: pd.DataFrame, k: int = 2):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    worst = by_type.recall.idxmin()
    missed = df[(df.defect_type == worst) & (df.pred == 0)].sort_values("score")
    saved = []
    for _, r in missed.head(k).iterrows():
        i = df.index[df.path == r.path][0]
        img = np.asarray(Image.open(PROJECT_ROOT / r.path).convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
        gt = load_mask(PROJECT_ROOT / r.path)
        fig, ax = plt.subplots(1, 4, figsize=(12, 3.4))
        ax[0].imshow(img)
        ax[0].set_title("görüntü")
        ax[1].imshow(img)
        ax[1].contour(gt, levels=[0.5], colors="cyan", linewidths=1.2)
        ax[1].set_title("gerçek maske")
        h = ax[2].imshow(maps[i], cmap="jet")
        fig.colorbar(h, ax=ax[2], fraction=0.046)
        ax[2].set_title("ısı haritası")
        ax[3].imshow(img)
        ax[3].imshow(np.ma.masked_where(maps[i] <= thr, maps[i]), cmap="autumn", alpha=0.6)
        ax[3].contour(gt, levels=[0.5], colors="cyan", linewidths=1.2)
        ax[3].set_title(f"eşik üstü (>{thr:.2f})")
        for a in ax:
            a.axis("off")
        name = r.path.split("/")[-2] + "_" + r.path.split("/")[-1].split(".")[0]
        fig.suptitle(f"{name} · kaçtı · görüntü skoru {r.score:.2f}")
        fig.tight_layout()
        out = FIG_DIR / f"missed_{name}.png"
        fig.savefig(out, dpi=130)
        plt.close(fig)
        saved.append(out)
    return worst, saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random-maps", action="store_true")
    ap.add_argument("--k", type=int, default=2)
    a = ap.parse_args()

    df, maps, thr = load_inputs(a.random_maps)
    summary, per_image, by_type = evaluate(df, maps, thr)
    worst, saved = save_missed(df, maps, thr, by_type, a.k)
    if not a.random_maps:
        pd.DataFrame([summary]).to_csv(RESULTS_DIR / "pixel_metrics.csv", index=False)
        per_image.to_csv(RESULTS_DIR / "per_image_pixel.csv", index=False)
        by_type.to_csv(RESULTS_DIR / "recall_by_type.csv")

    for key, v in summary.items():
        print(f"{key:18s} {v:.4f}" if isinstance(v, float) else f"{key:18s} {v}")
    print(by_type.round(3).to_string())
    print("en çok kaçan:", worst, [p.name for p in saved])


if __name__ == "__main__":
    main()
