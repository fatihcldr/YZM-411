"""Birleştirilmiş proje (1., 2. ve 3. kişi modülleri) için entegrasyon testleri."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data import (
    IMG_SIZE,
    SEED,
    MVTecDataset,
    defect_type,
    load_image,
    load_mask,
    rel_path,
    split,
)
from src.evaluate import evaluate, pixel_scores
from src.image_level import build_model, image_metrics, image_threshold, knn_score
from src.pixel_level import ResNet18FeatureExtractor, get_project_root, load_splits
from experiments.d4_memory import query as d4_query

DATA_ROOT = get_project_root() / "data" / "hazelnut"


def test_split_and_pixel_level_load_splits_are_identical() -> None:
    b1, g1, k1 = split(DATA_ROOT)
    b2, g2, k2 = load_splits(DATA_ROOT, seed=SEED)
    assert b1 == b2
    assert g1 == g2
    assert k1 == k2
    assert len(b1) == 312
    assert len(g1) == 79
    assert len(k1) == 110


def test_mvtec_dataset_and_mask_contract() -> None:
    _, _, kontrol = split(DATA_ROOT)
    ds = MVTecDataset([kontrol[0], next(p for p in kontrol if defect_type(p) == "good")], with_mask=True)

    defect_item = ds[0]
    assert defect_item["image"].shape == (3, IMG_SIZE, IMG_SIZE)
    assert defect_item["mask"].shape == (IMG_SIZE, IMG_SIZE)
    assert defect_item["mask"].dtype == torch.bool
    assert defect_item["label"] == 1
    assert defect_item["mask"].any()
    assert defect_item["path"].startswith("data/hazelnut/test/")

    good_item = ds[1]
    assert good_item["label"] == 0
    assert not good_item["mask"].any()


def test_image_level_model_knn_and_metrics() -> None:
    model = build_model(device=torch.device("cpu"), pretrained=False)
    assert not model.training
    assert all(not p.requires_grad for p in model.parameters())
    out = model(torch.randn(2, 3, IMG_SIZE, IMG_SIZE))
    assert out.shape == (2, 512)

    mem = torch.zeros(10, 512)
    dev = torch.ones(5, 512)
    ctl = torch.cat([torch.zeros(2, 512), torch.full((3, 512), 5.0)], dim=0)
    s_dev = knn_score(dev, mem, k=1).numpy()
    s_ctl = knn_score(ctl, mem, k=1).numpy()
    thr = image_threshold(s_dev, percentile=99.0)
    m = image_metrics(s_ctl, [0, 0, 1, 1, 1], thr)
    assert m["auroc"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(1.0)
    assert m["false_alarm"] == pytest.approx(0.0)


def test_evaluate_pipeline_with_synthetic_outputs() -> None:
    _, _, kontrol = split(DATA_ROOT)
    subset = [
        next(p for p in kontrol if defect_type(p) == "crack"),
        next(p for p in kontrol if defect_type(p) == "print"),
        next(p for p in kontrol if defect_type(p) == "good"),
    ]
    df = pd.DataFrame({
        "path": [rel_path(p) for p in subset],
        "defect_type": ["crack", "print", "good"],
        "label": [1, 1, 0],
        "score": [12.0, 5.0, 3.0],
        "pred": [1, 0, 0],
    })
    maps = np.stack([load_mask(p).astype(np.float32) for p in subset], axis=0)

    summary, per_image, by_type = evaluate(df, maps, thr=0.5)
    assert summary["pixel_auroc"] == pytest.approx(1.0)
    assert summary["iou"] == pytest.approx(1.0)
    assert summary["dice"] == pytest.approx(1.0)
    assert summary["image_recall"] == pytest.approx(0.5)
    assert summary["false_alarm"] == pytest.approx(0.0)
    assert len(per_image) == 2
    assert set(by_type.index) == {"crack", "print"}
    assert by_type.loc["print", "recall"] == pytest.approx(0.0)
    assert by_type.loc["crack", "recall"] == pytest.approx(1.0)


def test_pixel_scores_values() -> None:
    pred = np.array([[True, True], [False, False]])
    gt = np.array([[True, False], [True, False]])
    sc = pixel_scores(pred, gt)
    assert sc["iou"] == pytest.approx(1.0 / 3.0)
    assert sc["dice"] == pytest.approx(0.5)
    assert sc["area_diff"] == 0


def test_d4_query_shape() -> None:
    _, _, kontrol = split(DATA_ROOT)
    x = load_image(kontrol[0]).unsqueeze(0)
    with ResNet18FeatureExtractor(layers=("layer2", "layer3"), device=torch.device("cpu"), pretrained=False) as ex:
        mem = torch.randn(16, 384)
        out = d4_query(ex, x, mem, chunk=64)
        assert out.shape == (28, 28)
        assert torch.all(torch.isfinite(out))
