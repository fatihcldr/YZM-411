"""src/pixel_level.py için birim ve tensör boyutu testleri."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from src.pixel_level import (
    DEFAULT_LAYERS,
    IMAGE_SIZE,
    SEED,
    ResNet18FeatureExtractor,
    build_patch_memory,
    compute_nearest_distances,
    compute_pixel_threshold,
    get_device,
    get_project_root,
    load_image_tensor,
    load_mask,
    load_splits,
    postprocess_anomaly_maps,
    predict_anomaly_maps,
    save_map_paths_csv,
    split_paths,
)

DATA_ROOT = get_project_root() / "data" / "hazelnut"


def test_split_paths_deterministic_and_80_20() -> None:
    mem1, dev1, test1 = split_paths(DATA_ROOT, seed=SEED)
    mem2, dev2, test2 = split_paths(DATA_ROOT, seed=SEED)

    assert mem1 == mem2
    assert dev1 == dev2
    assert test1 == test2

    # hazelnut train/good: 391 -> 312 bellek (%80), 79 geliştirme (%20), 110 test
    assert len(mem1) == int(0.8 * 391) == 312
    assert len(dev1) == 391 - 312 == 79
    assert len(test1) == 110

    # Bellek ve geliştirme kesişmemeli
    assert set(mem1).isdisjoint(set(dev1))
    # Test yolları deterministik sıralı olmalı
    rel_test = [p.relative_to(DATA_ROOT / "test").as_posix() for p in test1]
    assert rel_test == sorted(rel_test)


def test_load_splits_matches_fallback_when_no_data_py() -> None:
    mem_a, dev_a, test_a = load_splits(DATA_ROOT, seed=SEED)
    mem_b, dev_b, test_b = split_paths(DATA_ROOT, seed=SEED)
    assert mem_a == mem_b
    assert dev_a == dev_b
    assert test_a == test_b


def test_image_and_mask_loading_shapes_and_values() -> None:
    _, _, test_paths = split_paths(DATA_ROOT, seed=SEED)
    defect_path = next(p for p in test_paths if p.parent.name == "crack")
    good_path = next(p for p in test_paths if p.parent.name == "good")

    img_tensor = load_image_tensor(defect_path)
    assert img_tensor.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert img_tensor.dtype == torch.float32

    defect_mask = load_mask(defect_path, DATA_ROOT)
    assert defect_mask.shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert set(np.unique(defect_mask)).issubset({0, 1})
    assert defect_mask.sum() > 0

    good_mask = load_mask(good_path, DATA_ROOT)
    assert good_mask.shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert good_mask.sum() == 0


@pytest.mark.parametrize(
    "layers,expected_shape",
    [
        (("layer1",), (2, 64, 56, 56)),
        (("layer2",), (2, 128, 28, 28)),
        (("layer3",), (2, 256, 14, 14)),
        (("layer2", "layer3"), (2, 384, 28, 28)),
    ],
)
def test_feature_extractor_shapes_and_hooks(
    layers: tuple[str, ...],
    expected_shape: tuple[int, int, int, int],
) -> None:
    dummy = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    with ResNet18FeatureExtractor(layers=layers, device=torch.device("cpu"), pretrained=False) as ext:
        assert not ext.model.training
        assert all(not p.requires_grad for p in ext.model.parameters())
        feats = ext.extract_features(dummy)
        assert tuple(feats.shape) == expected_shape
    assert len(ext._handles) == 0


def test_compute_nearest_distances_matches_bruteforce_cpu_and_device() -> None:
    rng = torch.Generator().manual_seed(SEED)
    memory = torch.randn(73, 32, generator=rng)
    queries = torch.randn(29, 32, generator=rng)
    # İlk sorguyu bellekteki bir vektörle birebir aynı yap -> uzaklık 0 olmalı
    queries[0] = memory[17].clone()

    ref = torch.cdist(
        queries, memory, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
    ).min(dim=1).values

    # Küçük parça boyutlarıyla CPU kontrolü
    got_cpu = compute_nearest_distances(
        query_patches=queries,
        memory_bank=memory,
        query_chunk_size=7,
        memory_chunk_size=19,
        device=torch.device("cpu"),
    )
    assert got_cpu.shape == (29,)
    assert got_cpu.dtype == torch.float32
    assert torch.allclose(got_cpu, ref, atol=1e-5, rtol=1e-5)
    assert got_cpu[0].item() == 0.0

    # GPU varsa aynı doğrulamayı GPU'da da yap
    device = get_device(prefer_cuda=True)
    if device.type == "cuda":
        got_gpu = compute_nearest_distances(
            query_patches=queries,
            memory_bank=memory,
            query_chunk_size=7,
            memory_chunk_size=19,
            device=device,
        )
        assert torch.allclose(got_gpu, ref, atol=1e-5, rtol=1e-5)
        assert got_gpu[0].item() == 0.0


def test_postprocess_anomaly_maps_upsample_and_gaussian() -> None:
    patch_maps = np.zeros((3, 28, 28), dtype=np.float32)
    patch_maps[0, 14, 14] = 10.0

    out = postprocess_anomaly_maps(patch_maps, target_size=IMAGE_SIZE, sigma=4.0)
    assert out.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert out.dtype == np.float32
    # Gauss yumuşatma merkezi tepe değerini komşulara yaymış olmalı
    assert 0.0 < out[0].max() < 10.0
    assert out[1].max() == 0.0


def test_compute_pixel_threshold_percentile_99_5() -> None:
    arr = np.arange(1000, dtype=np.float32).reshape(1, 25, 40)
    th = compute_pixel_threshold(arr, percentile=99.5)
    expected = float(np.percentile(arr, 99.5))
    assert th == pytest.approx(expected)


def test_build_memory_and_predict_small_subset() -> None:
    mem_paths, _, test_paths = split_paths(DATA_ROOT, seed=SEED)
    small_mem = mem_paths[:3]
    small_test = test_paths[:2]

    device = get_device(prefer_cuda=True)
    with ResNet18FeatureExtractor(layers=DEFAULT_LAYERS, device=device, pretrained=False) as ext:
        memory_bank, grid_size = build_patch_memory(small_mem, ext, batch_size=2)
        assert grid_size == (28, 28)
        assert memory_bank.shape == (3 * 28 * 28, 384)

        maps = predict_anomaly_maps(
            small_test,
            extractor=ext,
            memory_bank=memory_bank,
            batch_size=2,
            query_chunk_size=256,
            memory_chunk_size=512,
        )
        assert maps.shape == (2, IMAGE_SIZE, IMAGE_SIZE)
        assert maps.dtype == np.float32
        assert np.all(np.isfinite(maps))
        assert maps.min() >= 0.0


def test_save_map_paths_csv_relative_posix(tmp_path: Path) -> None:
    root = get_project_root()
    _, _, test_paths = split_paths(DATA_ROOT, seed=SEED)
    csv_file = tmp_path / "map_paths.csv"
    save_map_paths_csv(test_paths[:3], csv_file, project_root=root)

    with csv_file.open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["path"]
    assert len(rows) == 4
    assert rows[1][0].startswith("data/hazelnut/test/")
    assert "\\" not in rows[1][0]
