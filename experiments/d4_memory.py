"""
d4_memory.py  —  3. Kişi
Deney D4: yama belleğinin rastgele %10, %50, %100'ü (seed 42).
Her oran için piksel AUROC ve görüntü başına ortalama sorgu süresi.

python -m experiments.d4_memory
"""
from __future__ import annotations

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.data import RESULTS_DIR, SEED, load_image, load_mask, split
from src.pixel_level import (ResNet18FeatureExtractor, build_patch_memory,
                             compute_pixel_threshold, get_device, postprocess_anomaly_maps)

RATIOS = (0.10, 0.50, 1.00)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def query(extractor, x, memory, chunk=128):
    f = extractor.extract_features(x)
    _, c, h, w = f.shape
    patches = f.permute(0, 2, 3, 1).reshape(h * w, c)
    d = torch.cat([torch.cdist(p, memory).min(1).values for p in patches.split(chunk)])
    return d.reshape(h, w)


def run_ratio(extractor, full_memory, ratio, dev_x, test_x, device):
    n = full_memory.shape[0]
    g = torch.Generator().manual_seed(SEED)
    idx = torch.randperm(n, generator=g)[: int(round(n * ratio))]
    memory = full_memory[idx].to(device)

    for x in test_x[:3]:
        query(extractor, x, memory)

    dev_maps = postprocess_anomaly_maps(torch.stack([query(extractor, x, memory) for x in dev_x]))
    times, raw = [], []
    for x in test_x:
        sync(device)
        t0 = time.perf_counter()
        raw.append(query(extractor, x, memory))
        sync(device)
        times.append(time.perf_counter() - t0)
    test_maps = postprocess_anomaly_maps(torch.stack(raw))
    del memory
    return len(idx), compute_pixel_threshold(dev_maps), test_maps, 1000 * float(np.mean(times))


def main():
    device = get_device()
    bellek, gelistirme, kontrol = split()
    defect = [i for i, p in enumerate(kontrol) if p.parent.name != "good"]
    gt = np.stack([load_mask(kontrol[i]) for i in defect]).ravel()
    dev_x = [load_image(p).unsqueeze(0) for p in gelistirme]
    test_x = [load_image(p).unsqueeze(0) for p in kontrol]

    rows = []
    with ResNet18FeatureExtractor(layers=("layer2", "layer3"), device=device) as ex:
        full_memory, _ = build_patch_memory(bellek, ex)
        for r in RATIOS:
            n, thr, maps, ms = run_ratio(ex, full_memory, r, dev_x, test_x, device)
            auroc = roc_auc_score(gt, maps[defect].ravel())
            rows.append({"oran": r, "bellek_yama": n, "piksel_auroc": auroc,
                         "piksel_esik": thr, "sorgu_ms": ms})
            print(f"%{int(r * 100):3d}  yama={n:6d}  AUROC={auroc:.4f}  sorgu={ms:.1f} ms")

    df = pd.DataFrame(rows)
    df["cihaz"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    df.to_csv(RESULTS_DIR / "d4_memory.csv", index=False)

    fig, ax1 = plt.subplots(figsize=(6, 3.8))
    x = [f"%{int(r * 100)}" for r in df.oran]
    ax1.bar(x, df.sorgu_ms, color="#9db4c0", width=0.5)
    ax1.set_ylabel("sorgu süresi (ms / görüntü)")
    ax2 = ax1.twinx()
    ax2.plot(x, df.piksel_auroc, "o-", color="#c0392b")
    ax2.set_ylabel("piksel AUROC", color="#c0392b")
    lo = df.piksel_auroc.min()
    ax2.set_ylim(lo - 0.005, max(df.piksel_auroc.max() + 0.003, lo + 0.01))
    for xi, v in zip(x, df.piksel_auroc):
        ax2.annotate(f"{v:.4f}", (xi, v), textcoords="offset points", xytext=(0, 8),
                     ha="center", color="#c0392b")
    ax1.set_xlabel("bellek oranı")
    ax1.set_title("D4: bellek boyutu")
    fig.tight_layout()
    (RESULTS_DIR / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / "figures" / "d4_memory.png", dpi=150)
    print("-> results/d4_memory.csv, results/figures/d4_memory.png")


if __name__ == "__main__":
    main()
