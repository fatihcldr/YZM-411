"""experiments/d2_layers.py için birim ve uçtan uca küçük alt küme testleri."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from experiments.d2_layers import (
    D2_LAYER_CONFIGS,
    binary_roc_auc_score,
    compute_defective_pixel_auroc,
    run_d2_experiment,
    select_defective_paths,
)
from src.pixel_level import IMAGE_SIZE, SEED, get_project_root, load_mask, split_paths

DATA_ROOT = get_project_root() / "data" / "hazelnut"


def test_binary_roc_auc_score_with_ties_and_extremes() -> None:
    # Eşit skorlu (tie) elle hesaplanmış örnek:
    # pozitifler: [0.5, 0.8], negatifler: [0.2, 0.5] -> (1 + 1 + 0.5 + 1) / 4 = 0.875
    y_true = np.array([0, 1, 0, 1])
    y_score = np.array([0.2, 0.5, 0.5, 0.8])
    assert binary_roc_auc_score(y_true, y_score) == pytest.approx(0.875)

    # Sabit skor -> 0.5
    assert binary_roc_auc_score(y_true, np.ones(4)) == pytest.approx(0.5)


def test_select_defective_paths_excludes_good() -> None:
    _, _, test_paths = split_paths(DATA_ROOT, seed=SEED)
    defective = select_defective_paths(test_paths)
    # hazelnut: 110 test - 40 good = 70 kusurlu
    assert len(defective) == 70
    assert all(p.parent.name != "good" for p in defective)


def test_compute_defective_pixel_auroc_exact_and_inverted() -> None:
    _, _, test_paths = split_paths(DATA_ROOT, seed=SEED)
    defective = select_defective_paths(test_paths)[:2]
    masks = np.stack([load_mask(p, DATA_ROOT) for p in defective], axis=0).astype(np.float32)

    # Maskenin kendisi skor olarak verilirse AUROC 1.0 olmalı
    perfect = compute_defective_pixel_auroc(defective, masks, DATA_ROOT)
    assert perfect == pytest.approx(1.0)

    # Ters çevrilmiş maske verilirse AUROC 0.0 olmalı
    inverted = compute_defective_pixel_auroc(defective, 1.0 - masks, DATA_ROOT)
    assert inverted == pytest.approx(0.0)


def test_run_d2_experiment_small_subset_creates_csv_and_chart(tmp_path: Path) -> None:
    rows = run_d2_experiment(
        data_root=DATA_ROOT,
        output_dir=tmp_path,
        configs=D2_LAYER_CONFIGS,
        prefer_cuda=False,
        pretrained=False,
        max_memory=2,
        max_defective=2,
        verbose=False,
    )

    assert len(rows) == 4
    assert [r["layer_config"] for r in rows] == ["layer1", "layer2", "layer3", "layer2+layer3"]
    assert [r["grid_size"] for r in rows] == ["56x56", "28x28", "14x14", "28x28"]
    assert [r["channels"] for r in rows] == [64, 128, 256, 384]

    for row in rows:
        assert 0.0 <= row["pixel_auroc"] <= 1.0
        assert row["n_defective_images"] == 2

    csv_path = tmp_path / "d2_layers.csv"
    fig_path = tmp_path / "figures" / "d2_layers.png"
    assert csv_path.is_file()
    assert fig_path.is_file() and fig_path.stat().st_size > 0

    with csv_path.open("r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
    assert len(reader) == 4
    assert reader[0]["layer_config"] == "layer1"
    assert reader[3]["layer_config"] == "layer2+layer3"
