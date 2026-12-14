"""
image_level.py  —  1. Kişi
Görüntü düzeyi "kusurlu mu?" kararı (H1, H2).

  1. ImageNet ön eğitimli ResNet-18, son katman (fc) çıkarılır -> 512'lik özet vektör.
     Eğitim YOK; model.eval() + torch.no_grad().
  2. Skor = bellekteki en yakın komşuya (k=1) Öklid uzaklığı.
  3. Eşik = geliştirme (yalnız normal) skorlarının 99. yüzdeliği.  Kontrolde DEĞİŞMEZ.
  4. Kontrolde: AUROC (eşiksiz), recall ve yanlış alarm oranı (eşikli).

Çıktılar (results/):
  scores.csv            path, defect_type, label, score, pred   (kontrol sırasıyla)
  image_threshold.txt   tek sayı
  image_metrics.csv     auroc, recall, false_alarm, threshold, k, ...
  run_log.csv           kayıt biçimi satırı (girdi + model + ağırlık + parametre + çıktı + süre)
  cache/                özellik önbelleği (depoya yüklenmez)

Çalıştırma (proje kökünden):
  python -m src.image_level            # k=1 temel sistem
  python -m src.image_level --data D:/mvtec_ad
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from src.data import (CATEGORY, RESULTS_DIR, SEED, MVTecDataset, defect_type,
                      get_device, label_of, rel_path, set_seed, split)

WEIGHTS_NAME = "IMAGENET1K_V1"
IMAGE_PERCENTILE = 99.0
CACHE_DIR = RESULTS_DIR / "cache"


# --------------------------------------------------------------------------
# Model ve özellik çıkarımı
# --------------------------------------------------------------------------
def build_model(device: torch.device | None = None, pretrained: bool = True) -> torch.nn.Module:
    """ResNet-18, fc = Identity -> çıktı (B, 512). pretrained=False yalnız kod testi içindir."""
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device or get_device())


@torch.no_grad()
def extract_features(model: torch.nn.Module, paths: list, batch_size: int = 32,
                     num_workers: int = 0) -> torch.Tensor:
    """Yol listesini SIRASIYLA işler, (N, 512) float32 CPU tensörü döndürür."""
    device = next(model.parameters()).device
    loader = DataLoader(MVTecDataset(paths), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers)
    feats = [model(b["image"].to(device)).float().cpu() for b in loader]
    return torch.cat(feats) if feats else torch.empty(0, 512)


def cached_features(model, name: str, paths: list, category=CATEGORY,
                    batch_size: int = 32, use_cache: bool = True) -> torch.Tensor:
    """Özellikleri results/cache/ altına kaydeder; yol listesi aynıysa yeniden hesaplamaz."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    f = CACHE_DIR / f"resnet18_{WEIGHTS_NAME}_{category}_{name}.npz"
    if use_cache and f.exists():
        z = np.load(f, allow_pickle=False)
        if list(z["paths"]) == [rel_path(p) for p in paths]:
            return torch.from_numpy(z["feats"])
    feats = extract_features(model, paths, batch_size)
    if use_cache:
        np.savez(f, feats=feats.numpy(), paths=np.array([rel_path(p) for p in paths]))
    return feats


# --------------------------------------------------------------------------
# Skor, eşik, metrikler
# --------------------------------------------------------------------------
def knn_score(query: torch.Tensor, memory: torch.Tensor, k: int = 1,
              exclude_self: bool = False, chunk: int = 256) -> torch.Tensor:
    """
    Her sorgu için bellekteki en yakın k komşuya ortalama Öklid uzaklığı.
    exclude_self=True: sorgu belleğin kendisiyse sıfır uzaklıklı kendini atlar.
    """
    out = []
    kk = k + 1 if exclude_self else k
    for q in query.split(chunk):
        d = torch.cdist(q, memory)
        v = d.topk(kk, largest=False).values
        out.append((v[:, 1:] if exclude_self else v).mean(dim=1))
    return torch.cat(out)


def image_threshold(dev_scores, percentile: float = IMAGE_PERCENTILE) -> float:
    return float(np.percentile(np.asarray(dev_scores), percentile))


def image_metrics(scores, labels, thr: float) -> dict:
    scores, labels = np.asarray(scores), np.asarray(labels)
    pred = scores > thr
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "recall": float(pred[labels == 1].mean()),
        "false_alarm": float(pred[labels == 0].mean()),
        "n_defect": int((labels == 1).sum()),
        "n_good": int((labels == 0).sum()),
    }


# --------------------------------------------------------------------------
# Kayıt
# --------------------------------------------------------------------------
def hardware_str() -> str:
    if torch.cuda.is_available():
        return f"GPU: {torch.cuda.get_device_name(0)}"
    return f"CPU: {platform.processor() or platform.machine()}"


def log_run(script: str, params: dict, outputs: str, seconds: float, note: str = "") -> None:
    """Ortak kural 3: girdi + model ve ağırlık sürümü + parametre + çıktı + yorum + donanım + süre."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    f = RESULTS_DIR / "run_log.csv"
    new = not f.exists()
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["zaman", "betik", "girdi", "model", "agirlik", "torch",
                        "parametreler", "cikti", "donanim", "sure_s", "yorum"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), script,
                    f"MVTec AD/{CATEGORY}", "torchvision resnet18 (fc=Identity, 512)",
                    WEIGHTS_NAME, torch.__version__, json.dumps(params, ensure_ascii=False),
                    outputs, hardware_str(), f"{seconds:.1f}", note])


# --------------------------------------------------------------------------
# Ana akış
# --------------------------------------------------------------------------
def compute_all(root=None, batch_size: int = 32, pretrained: bool = True,
                use_cache: bool = True) -> dict:
    """Özellikleri çıkarır ve bellek/geliştirme/kontrol için her şeyi döndürür (D3 de kullanır)."""
    set_seed(SEED)
    bellek, gelistirme, kontrol = split(root)
    model = build_model(pretrained=pretrained)
    tag = "" if pretrained else "_random"
    f_mem = cached_features(model, "bellek" + tag, bellek, batch_size=batch_size, use_cache=use_cache)
    f_dev = cached_features(model, "gelistirme" + tag, gelistirme, batch_size=batch_size, use_cache=use_cache)
    f_ctl = cached_features(model, "kontrol" + tag, kontrol, batch_size=batch_size, use_cache=use_cache)
    return dict(bellek=bellek, gelistirme=gelistirme, kontrol=kontrol,
                f_mem=f_mem, f_dev=f_dev, f_ctl=f_ctl,
                labels=np.array([label_of(p) for p in kontrol]),
                types=[defect_type(p) for p in kontrol])


def run(root=None, k: int = 1, batch_size: int = 32, pretrained: bool = True,
        out_dir: Path = RESULTS_DIR, write: bool = True) -> dict:
    t0 = time.perf_counter()
    D = compute_all(root, batch_size, pretrained)
    dev_scores = knn_score(D["f_dev"], D["f_mem"], k).numpy()
    ctl_scores = knn_score(D["f_ctl"], D["f_mem"], k).numpy()
    thr = image_threshold(dev_scores)                 # yalnız geliştirme normallerinden
    m = image_metrics(ctl_scores, D["labels"], thr)
    m.update(threshold=thr, k=k, percentile=IMAGE_PERCENTILE,
             n_bellek=len(D["bellek"]), n_gelistirme=len(D["gelistirme"]),
             dev_false_alarm=float((dev_scores > thr).mean()))
    secs = time.perf_counter() - t0

    if write:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "path": [rel_path(p) for p in D["kontrol"]], "defect_type": D["types"], "label": D["labels"],
            "score": ctl_scores, "pred": (ctl_scores > thr).astype(int),
        }).to_csv(out_dir / "scores.csv", index=False)
        (out_dir / "image_threshold.txt").write_text(f"{thr:.6f}\n", encoding="utf-8")
        pd.DataFrame([m]).to_csv(out_dir / "image_metrics.csv", index=False)
        log_run("src/image_level.py", {"k": k, "percentile": IMAGE_PERCENTILE, "seed": SEED,
                                       "pretrained": pretrained},
                f"AUROC={m['auroc']:.4f} recall={m['recall']:.4f} FA={m['false_alarm']:.4f}",
                secs, "temel sistem" if pretrained else "KOD TESTİ (rastgele ağırlık)")
    m["seconds"] = secs
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description="Görüntü düzeyi kusur kararı (1. Kişi)")
    ap.add_argument("--data", default=None, help="veri klasörü (varsayılan data/, içinde hazelnut/)")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--no-pretrained", action="store_true",
                    help="Yalnız kod testi: ağırlık indirmeden rastgele ResNet-18")
    a = ap.parse_args()
    m = run(a.data, a.k, a.batch, pretrained=not a.no_pretrained)
    print(f"Bellek={m['n_bellek']}  Geliştirme={m['n_gelistirme']}  "
          f"Kontrol={m['n_good']} good + {m['n_defect']} kusurlu")
    print(f"Eşik (gel. %99)   : {m['threshold']:.4f}")
    print(f"Görüntü AUROC     : {m['auroc']:.4f}")
    print(f"Recall            : {m['recall']:.4f}")
    print(f"Yanlış alarm oranı: {m['false_alarm']:.4f}")
    print(f"Süre              : {m['seconds']:.1f} s ({hardware_str()})")
    print("-> results/scores.csv, image_threshold.txt, image_metrics.csv")


if __name__ == "__main__":
    main()
