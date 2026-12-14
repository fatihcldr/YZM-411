"""
Deney D3 — Komşu sayısı  (1. Kişi)

Tek değişken: k  (1, 5, 20; en yakın k komşuya ORTALAMA uzaklık).
Sabit kalanlar: ResNet-18 IMAGENET1K_V1 512'lik özet vektör, 224x224, SEED=42,
80/20 ayrım, eşik = geliştirme skorlarının 99. yüzdeliği (her k için yalnız
geliştirme normallerinden yeniden hesaplanır, kontrole bakılmaz).

Ana ölçüt: görüntü AUROC (eşiksiz). Recall / yanlış alarm ek bilgi olarak yazılır.
Önceden tahmin README'de "D3 ön tahmini" başlığında; çalıştırmadan önce commit edilmeli.

Çalıştırma (proje kökünden):
  python experiments/d3_knn.py
Çıktı: results/d3_knn.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.data import RESULTS_DIR, SEED  # noqa: E402
from src.image_level import (compute_all, image_metrics, image_threshold,  # noqa: E402
                             knn_score, log_run)

K_VALUES = [1, 5, 20]


def main() -> None:
    ap = argparse.ArgumentParser(description="D3: komşu sayısı k = 1, 5, 20")
    ap.add_argument("--data", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--no-pretrained", action="store_true", help="Yalnız kod testi")
    a = ap.parse_args()

    t0 = time.perf_counter()
    D = compute_all(a.data, a.batch, pretrained=not a.no_pretrained)   # özellikler bir kez
    n_mem = len(D["f_mem"])
    rows = []
    for k in K_VALUES:
        if k > n_mem:
            raise ValueError(f"k={k} bellek boyutundan ({n_mem}) büyük")
        dev = knn_score(D["f_dev"], D["f_mem"], k).numpy()
        ctl = knn_score(D["f_ctl"], D["f_mem"], k).numpy()
        thr = image_threshold(dev)
        m = image_metrics(ctl, D["labels"], thr)
        rows.append({"deney": "D3", "k": k, "goruntu_auroc": round(m["auroc"], 4),
                     "recall": round(m["recall"], 4), "yanlis_alarm": round(m["false_alarm"], 4),
                     "esik": round(thr, 4)})
        print(f"k={k:>2}  AUROC={m['auroc']:.4f}  recall={m['recall']:.4f}  "
              f"yanlış alarm={m['false_alarm']:.4f}  eşik={thr:.4f}")
    secs = time.perf_counter() - t0

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "d3_knn.csv", index=False)
    best = df.loc[df.goruntu_auroc.idxmax()]
    log_run("experiments/d3_knn.py", {"k": K_VALUES, "seed": SEED,
                                     "pretrained": not a.no_pretrained},
            "; ".join(f"k={r.k}:AUROC={r.goruntu_auroc}" for r in df.itertuples()),
            secs, f"en iyi k={int(best.k)}" + ("" if not a.no_pretrained else " | KOD TESTİ"))
    print(f"\n-> results/d3_knn.csv   ({secs:.1f} s)")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
