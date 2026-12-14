"""
data.py  —  1. Kişi
Veri ayrımı (bellek / geliştirme / kontrol), etiketler ve ortak dönüşümler.

Ortak kurallar (README):
  * SEED = 42, herkes aynı 80/20 ayrımını kullanır.
  * Giriş 224x224, ImageNet normalizasyonu.
  * Maskeler 224x224'e NEAREST ile küçültülür.
  * Kontrol kümesi karıştırılmaz: sıralı yol listesi = scores.csv sırası = maps.npy sırası.

Veri klasörü (depoya yüklenmez):
  data/hazelnut/
      train/good/*.png
      test/{good,crack,cut,hole,print}/*.png
      ground_truth/{crack,cut,hole,print}/*_mask.png

Klasör yeri değişikse:  MVTEC_ROOT ortam değişkeni ya da split(root=...) ile verilir.
root hem "data" (içinde hazelnut/) hem doğrudan "data/hazelnut" olabilir.

split() açılabilir (mutlak) Path listeleri döndürür. CSV'lere yazarken rel_path()
ile proje köküne göre "/" ayraçlı yol kullanılır (ör. "data/hazelnut/test/crack/000.png");
böylece Windows, Linux ve Colab'da aynı CSV çıkar ve 2. Kişinin map_paths.csv'siyle eşleşir.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# --------------------------------------------------------------------------
# Ortak sabitler (herkes buradan import eder)
# --------------------------------------------------------------------------
SEED = 42
CATEGORY = "hazelnut"
IMG_SIZE = 224
MEMORY_RATIO = 0.80                     # train/good'un %80'i bellek, %20'si geliştirme
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"


def set_seed(seed: int = SEED) -> None:
    """Python, NumPy ve PyTorch tohumlarını sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def category_root(root: str | Path | None = None, category: str = CATEGORY) -> Path:
    """Kategori klasörünün mutlak yolu (ör. .../mvtec_ad/hazelnut)."""
    root = Path(root or os.environ.get("MVTEC_ROOT", DEFAULT_DATA_ROOT))
    cat = root if (root / "train" / "good").is_dir() else root / category
    if not (cat / "train" / "good").is_dir():
        raise FileNotFoundError(
            f"'{cat}/train/good' bulunamadı. MVTec AD '{category}' klasörünü "
            f"'{DEFAULT_DATA_ROOT}' altına çıkarın ya da MVTEC_ROOT ayarlayın."
        )
    return cat


def _list_images(folder: Path) -> list[Path]:
    """Klasördeki görüntüleri dosya adına göre SIRALI döndürür."""
    return sorted((p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS),
                  key=lambda p: p.name)


def rel_path(p: str | Path) -> str:
    """CSV için proje köküne göre '/' ayraçlı yol (kök dışındaysa mutlak yol)."""
    p = Path(p).resolve()
    try:
        return p.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()


# --------------------------------------------------------------------------
# Ayrım
# --------------------------------------------------------------------------
def split(root: str | Path | None = None, category: str = CATEGORY,
          seed: int = SEED, ratio: float = MEMORY_RATIO
          ) -> tuple[list[Path], list[Path], list[Path]]:
    """
    Dosyalar arası anlaşma: bellek, gelistirme, kontrol dosya yollarını (Path) döndürür.

    * train/good yolları dosya adına göre sıralanır, random.Random(seed) ile
      karıştırılır; ilk int(0.8 * n) bellek, kalanı geliştirme (hazelnut: 312 / 79).
    * kontrol = test/ altındaki tüm görüntüler; (tür klasörü, dosya adı) sırasıyla.
      Karıştırılmaz: bu sıra = scores.csv sırası = maps.npy sırası.
    """
    base = category_root(root, category)
    good = _list_images(base / "train" / "good")
    rng = random.Random(seed)              # global durumdan bağımsız, her yerde aynı sonuç
    rng.shuffle(good)
    n_mem = int(len(good) * ratio)         # aşağı yuvarlama (2. Kişi ile aynı kural)
    bellek = sorted(good[:n_mem], key=lambda p: p.name)
    gelistirme = sorted(good[n_mem:], key=lambda p: p.name)

    kontrol: list[Path] = []
    for d in sorted((p for p in (base / "test").iterdir() if p.is_dir()), key=lambda p: p.name):
        kontrol += _list_images(d)
    return bellek, gelistirme, kontrol


def defect_type(rel: str | Path) -> str:
    """'test/crack/000.png' -> 'crack' (kusur türü klasör adından)."""
    return Path(rel).parent.name


def label_of(rel: str | Path) -> int:
    """good = 0, diğer bütün türler = 1."""
    return 0 if defect_type(rel) == "good" else 1


def mask_path(img: str | Path) -> Path | None:
    """.../test/crack/000.png -> .../ground_truth/crack/000_mask.png (good için None)."""
    if label_of(img) == 0:
        return None
    p = Path(img)
    return p.parents[2] / "ground_truth" / p.parent.name / f"{p.stem}_mask.png"


# --------------------------------------------------------------------------
# Ortak dönüşümler
# --------------------------------------------------------------------------
# Not: torchvision'ın IMAGENET1K_V1 ön işlemi Resize(256)+CenterCrop(224)'tür.
# Kırpma kusuru kesebileceği ve maske ile hizayı bozacağı için doğrudan
# 224x224'e yeniden boyutluyoruz (README > "Hazır model kontrolü").
image_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE),
                      interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

mask_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE),
                      interpolation=transforms.InterpolationMode.NEAREST),
])


def load_image(path: str | Path) -> torch.Tensor:
    """(3, 224, 224) normalize edilmiş tensör."""
    with Image.open(path) as im:
        return image_transform(im.convert("RGB"))


def load_mask(path: str | Path) -> np.ndarray:
    """(224, 224) bool maske; good görüntüler için tamamen False."""
    m_path = mask_path(path)
    if m_path is None:
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=bool)
    with Image.open(m_path) as im:
        m = mask_transform(im.convert("L"))
    return np.asarray(m) > 0


class MVTecDataset(Dataset):
    """
    Bir yol listesini (split() çıktısı) sırası bozulmadan sunar.
    Döndürür: dict(image, mask, label, defect_type, path)
    """

    def __init__(self, paths: list, with_mask: bool = False):
        self.paths = [Path(p) for p in paths]
        self.with_mask = with_mask

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        p = self.paths[i]
        item = {
            "image": load_image(p),
            "label": label_of(p),
            "defect_type": defect_type(p),
            "path": rel_path(p),
        }
        if self.with_mask:
            item["mask"] = torch.from_numpy(load_mask(p))
        return item


if __name__ == "__main__":
    bellek, gelistirme, kontrol = split()
    print(f"bellek={len(bellek)}  gelistirme={len(gelistirme)}  kontrol={len(kontrol)}")
    from collections import Counter
    print("kontrol türleri:", dict(Counter(defect_type(p) for p in kontrol)))
    print("örnek:", rel_path(kontrol[-1]), "->", rel_path(mask_path(kontrol[-1])))
