"""D2 Katman Karşılaştırma Deneyi (2. kişi sorumluluğu).

Yalnızca ResNet-18 katman seçimi değiştirilir; veri bölümü (SEED=42), ön işleme,
tam yama belleği (örnekleme yok), k=1 Öklid en yakın komşu, 224x224 bilinear
büyütme ve sigma=4 Gauss yumuşatma sabit tutulur.

Karşılaştırılan ayarlar:
- layer1 (64 kanal, 56x56 yama ızgarası)
- layer2 (128 kanal, 28x28 yama ızgarası)
- layer3 (256 kanal, 14x14 yama ızgarası)
- layer2+layer3 (referans: 384 kanal, 28x28 yama ızgarası)

Ölçü: Kusurlu kontrol görüntülerinde (test/ altındaki good dışı sınıflar) piksel AUROC.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.pixel_level import (
    GAUSSIAN_SIGMA,
    IMAGE_SIZE,
    SEED,
    ResNet18FeatureExtractor,
    build_patch_memory,
    get_device,
    get_project_root,
    is_defective_path,
    load_mask,
    load_splits,
    predict_anomaly_maps,
)

# D2 deneyinde kıyaslanacak sabit katman yapılandırmaları
D2_LAYER_CONFIGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("layer1", ("layer1",)),
    ("layer2", ("layer2",)),
    ("layer3", ("layer3",)),
    ("layer2+layer3", ("layer2", "layer3")),
)


def select_defective_paths(test_paths: Sequence[Path]) -> list[Path]:
    """Kontrol (test) yollarından yalnızca kusurlu olanları (good hariç) seçer."""
    return [Path(p) for p in test_paths if is_defective_path(p)]


def binary_roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """İkili etiketler (0/1) için kesin ROC-AUC (trapez kuralı + eşitlik/tie düzeltmesi).

    scikit-learn'ün roc_auc_score fonksiyonuyla matematiksel olarak özdeştir;
    Windows Uygulama Denetimi (Smart App Control) kaynaklı sklearn DLL
    engellemelerinden etkilenmemesi için saf NumPy ile hesaplanır.
    """
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_score = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if y_true.shape != y_score.shape:
        raise ValueError("y_true ve y_score aynı uzunlukta olmalıdır.")

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0 or (n_pos + n_neg) != y_true.size:
        raise ValueError("Piksel AUROC hesabı için maskelerde yalnızca ve en az birer 0 ve 1 bulunmalıdır.")

    # Skorları büyükten küçüğe sırala
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    # Eşit skorlu (tie) pikselleri tek eşik adımında gruplayarak kesin ROC eğrisini çıkar
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.concatenate([distinct_idx, np.array([y_sorted.size - 1], dtype=np.int64)])

    tps = np.cumsum(y_sorted, dtype=np.float64)[threshold_idxs]
    fps = (threshold_idxs + 1).astype(np.float64) - tps

    # Eğriyi (0, 0) başlangıç noktasından başlat
    tpr = np.concatenate([np.array([0.0]), tps / float(n_pos)])
    fpr = np.concatenate([np.array([0.0]), fps / float(n_neg)])

    # Trapez integrali: sum(dfpr * ortalama_tpr)
    return float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) * 0.5))


def compute_defective_pixel_auroc(
    defective_paths: Sequence[Path],
    anomaly_maps: np.ndarray,
    data_root: Path,
    image_size: int = IMAGE_SIZE,
) -> float:
    """Kusurlu kontrol görüntülerinin tüm pikselleri üzerinden piksel AUROC hesaplar."""
    if len(defective_paths) == 0:
        raise ValueError("Piksel AUROC hesabı için en az bir kusurlu görüntü gereklidir.")
    if len(defective_paths) != anomaly_maps.shape[0]:
        raise ValueError(
            f"Görüntü sayısı ({len(defective_paths)}) ile harita sayısı ({anomaly_maps.shape[0]}) uyuşmuyor."
        )

    masks = np.stack(
        [load_mask(p, data_root=data_root, image_size=image_size) for p in defective_paths],
        axis=0,
    )
    y_true = masks.reshape(-1)
    y_score = anomaly_maps.reshape(-1).astype(np.float64)

    return binary_roc_auc_score(y_true, y_score)


def _chunk_settings_for_layers(layers: Sequence[str], device: torch.device) -> tuple[int, int, int]:
    """Katman uzamsal çözünürlüğüne göre güvenli (batch_size, query_chunk, memory_chunk) döner.

    layer1 56x56 (görüntü başına 3136 yama) ürettiği için yığın ve sorgu parçası
    bellek taşmasını önleyecek şekilde daha küçük tutulur; bellekten alt örnekleme yapılmaz.
    """
    if "layer1" in layers:
        if device.type == "cuda":
            return 16, 1024, 32768
        return 8, 512, 16384
    if device.type == "cuda":
        return 32, 1568, 32768
    return 16, 512, 16384


def save_d2_csv(rows: Sequence[dict], csv_path: Path) -> None:
    """D2 katman karşılaştırma sonuçlarını CSV dosyasına yazar."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "layer_config",
        "layers",
        "grid_size",
        "channels",
        "memory_patches",
        "n_defective_images",
        "pixel_auroc",
        "elapsed_sec",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_d2_bar_chart(rows: Sequence[dict], fig_path: Path) -> Path:
    """D2 katman karşılaştırma piksel AUROC çubuk grafiğini kaydeder."""
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [r["layer_config"] for r in rows]
    scores = [float(r["pixel_auroc"]) for r in rows]

    # Referans (layer2+layer3) çubuğunu farklı renkle vurgula
    colors = [
        "#d95f02" if lbl == "layer2+layer3" else "#386cb0"
        for lbl in labels
    ]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(labels, scores, color=colors, width=0.55, edgecolor="#222222", linewidth=0.8)

    y_min = max(0.0, min(scores) - 0.1) if scores else 0.0
    ax.set_ylim(y_min, 1.03)
    ax.set_ylabel("Piksel AUROC (Kusurlu Kontrol Görüntüleri)", fontsize=11)
    ax.set_xlabel("ResNet-18 Katman Seçimi", fontsize=11)
    ax.set_title("D2 Deneyi: Katman Seçiminin Piksel Düzeyi Kusur Tespitine Etkisi", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            score + 0.008,
            f"{score:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig_path


def run_d2_experiment(
    data_root: Path,
    output_dir: Optional[Path] = None,
    configs: Sequence[tuple[str, tuple[str, ...]]] = D2_LAYER_CONFIGS,
    seed: int = SEED,
    sigma: float = GAUSSIAN_SIGMA,
    prefer_cuda: bool = True,
    pretrained: bool = True,
    max_memory: Optional[int] = None,
    max_defective: Optional[int] = None,
    verbose: bool = True,
) -> list[dict]:
    """D2 katman deneyini tüm ayarlar için çalıştırır, CSV ve çubuk grafik üretir."""
    data_root = Path(data_root)
    if output_dir is None:
        output_dir = get_project_root() / "results"
    output_dir = Path(output_dir)

    memory_paths, _, test_paths = load_splits(data_root=data_root, seed=seed)
    defective_paths = select_defective_paths(test_paths)

    if max_memory is not None:
        memory_paths = memory_paths[:max_memory]
    if max_defective is not None:
        defective_paths = defective_paths[:max_defective]

    device = get_device(prefer_cuda=prefer_cuda)
    if verbose:
        print(
            f"D2 Deneyi başlıyor | Cihaz: {device} | "
            f"Bellek: {len(memory_paths)} normal | Değerlendirme: {len(defective_paths)} kusurlu"
        )

    rows: list[dict] = []
    for config_name, layers in configs:
        t0 = time.perf_counter()
        batch_size, q_chunk, m_chunk = _chunk_settings_for_layers(layers, device)

        if verbose:
            print(
                f"\n[{config_name}] katmanlar={list(layers)} | "
                f"batch={batch_size}, q_chunk={q_chunk}, m_chunk={m_chunk}"
            )

        with ResNet18FeatureExtractor(layers=layers, device=device, pretrained=pretrained) as extractor:
            memory_bank, grid_size = build_patch_memory(
                image_paths=memory_paths,
                extractor=extractor,
                batch_size=batch_size,
                image_size=IMAGE_SIZE,
            )
            defect_maps = predict_anomaly_maps(
                image_paths=defective_paths,
                extractor=extractor,
                memory_bank=memory_bank,
                batch_size=batch_size,
                query_chunk_size=q_chunk,
                memory_chunk_size=m_chunk,
                image_size=IMAGE_SIZE,
                sigma=sigma,
            )

        auroc = compute_defective_pixel_auroc(
            defective_paths=defective_paths,
            anomaly_maps=defect_maps,
            data_root=data_root,
            image_size=IMAGE_SIZE,
        )
        elapsed = time.perf_counter() - t0

        row = {
            "layer_config": config_name,
            "layers": "+".join(layers),
            "grid_size": f"{grid_size[0]}x{grid_size[1]}",
            "channels": int(memory_bank.shape[1]),
            "memory_patches": int(memory_bank.shape[0]),
            "n_defective_images": len(defective_paths),
            "pixel_auroc": round(auroc, 6),
            "elapsed_sec": round(elapsed, 2),
        }
        rows.append(row)

        if verbose:
            print(
                f"[{config_name}] bellek={tuple(memory_bank.shape)} | "
                f"ızgara={grid_size} | piksel AUROC={auroc:.6f} | süre={elapsed:.2f}s"
            )

        # Katmanlar arasında GPU belleğini temizle
        del memory_bank, defect_maps
        if device.type == "cuda":
            torch.cuda.empty_cache()

    csv_path = output_dir / "d2_layers.csv"
    fig_path = output_dir / "figures" / "d2_layers.png"
    save_d2_csv(rows, csv_path)
    save_d2_bar_chart(rows, fig_path)

    if verbose:
        print(f"\nD2 sonuçları kaydedildi: {csv_path} ve {fig_path}")
    return rows


def _parse_args() -> argparse.Namespace:
    root = get_project_root()
    parser = argparse.ArgumentParser(
        description="D2 Deneyi: ResNet-18 katman seçiminin piksel AUROC üzerindeki etkisi."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=root / "data" / "hazelnut",
        help="hazelnut veri seti kök klasörü",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "results",
        help="Çıktı klasörü (varsayılan: results)",
    )
    parser.add_argument("--cpu", action="store_true", help="GPU olsa bile CPU kullan")
    parser.add_argument("--max-memory", type=int, default=None, help="Hızlı test için bellek sınırı")
    parser.add_argument("--max-defective", type=int, default=None, help="Hızlı test için kusurlu görüntü sınırı")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_d2_experiment(
        data_root=args.data_root,
        output_dir=args.output_dir,
        prefer_cuda=not args.cpu,
        max_memory=args.max_memory,
        max_defective=args.max_defective,
        verbose=True,
    )


if __name__ == "__main__":
    main()
