"""Piksel düzeyinde kusur tespiti modülü (2. kişi sorumluluğu).

YZM 411 - "Üretimde Kusur Kontrolü: Yalnız Normal Örneklerle" (MVTec AD / hazelnut).
Model eğitimi yapılmaz: ImageNet ön eğitimli ResNet-18 ara katman özellikleri
forward hook ile alınır, normal eğitim görüntülerinden yama belleği kurulur ve
her test yaması için belleğe en yakın komşu (k=1, Öklid) uzaklığı ölçülür.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import random
from pathlib import Path
from typing import Iterable, Optional, Sequence

import matplotlib
matplotlib.use("Agg")  # Ekransız (headless) ortamlarda grafik kaydedebilmek için
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

# ---------------------------------------------------------------------------
# Sabit proje kuralları
# ---------------------------------------------------------------------------
SEED = 42
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_LAYERS = ("layer2", "layer3")
SUPPORTED_LAYERS = ("layer1", "layer2", "layer3", "layer4")
GAUSSIAN_SIGMA = 4.0
THRESHOLD_PERCENTILE = 99.5
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def get_project_root() -> Path:
    """Proje kök klasörünü (src/ klasörünün bir üstü) döndürür."""
    return Path(__file__).resolve().parent.parent


def get_device(prefer_cuda: bool = True) -> torch.device:
    """CUDA destekli GPU varsa onu, yoksa CPU'yu seçer."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Veri bölme ve ön işleme yardımcıları (data.py gelince kolayca devredilebilir)
# ---------------------------------------------------------------------------
def _list_images_sorted(directory: Path) -> list[Path]:
    """Bir klasör altındaki tüm görüntü dosyalarını deterministik sırada listeler."""
    paths = [
        p for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(paths, key=lambda p: p.relative_to(directory).as_posix())


def split_paths(
    data_root: Path,
    seed: int = SEED,
    memory_ratio: float = 0.8,
) -> tuple[list[Path], list[Path], list[Path]]:
    """Geçici deterministik veri bölme yardımcısı (data.py henüz yoksa kullanılır).

    Kurallar:
    - train/good yolları sıralanır, random.Random(seed).shuffle ile karıştırılır.
    - İlk int(memory_ratio * n) görüntü bellek (%80), kalanı geliştirme (%20) olur.
    - test/ altındaki tüm kontrol görüntüleri (good dahil) sıralı tutulur.
    """
    data_root = Path(data_root)
    train_good_dir = data_root / "train" / "good"
    test_dir = data_root / "test"

    if not train_good_dir.is_dir():
        raise FileNotFoundError(f"Normal eğitim klasörü bulunamadı: {train_good_dir}")
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Kontrol (test) klasörü bulunamadı: {test_dir}")

    # 1) Normal eğitim yollarını sırala ve sabit tohumla karıştır
    good_paths = _list_images_sorted(train_good_dir)
    shuffled = list(good_paths)
    random.Random(seed).shuffle(shuffled)

    # 2) %80 bellek, %20 geliştirme olarak ayır (src/data.py ile birebir aynı sıralama)
    n_memory = int(memory_ratio * len(shuffled))
    memory_paths = sorted(shuffled[:n_memory], key=lambda p: p.name)
    dev_paths = sorted(shuffled[n_memory:], key=lambda p: p.name)

    # 3) Kontrol (test) yollarını sıralı tut
    test_paths = _list_images_sorted(test_dir)
    return memory_paths, dev_paths, test_paths


def load_splits(
    data_root: Path,
    seed: int = SEED,
    memory_ratio: float = 0.8,
) -> tuple[list[Path], list[Path], list[Path]]:
    """Önce ekip arkadaşının data.py içindeki split() fonksiyonunu arar; yoksa geçici yardımcıyı kullanır."""
    data_root = Path(data_root)
    for module_name in ("src.data", "data"):
        try:
            data_mod = importlib.import_module(module_name)
        except ImportError:
            continue
        split_fn = getattr(data_mod, "split", None)
        if callable(split_fn):
            try:
                mem, dev, test = split_fn(data_root, seed=seed, ratio=memory_ratio)
            except TypeError:
                try:
                    mem, dev, test = split_fn(data_root)
                except TypeError:
                    mem, dev, test = split_fn()
            return [Path(p) for p in mem], [Path(p) for p in dev], [Path(p) for p in test]

    return split_paths(data_root=data_root, seed=seed, memory_ratio=memory_ratio)


def build_image_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """224x224 yeniden boyutlandırma ve ImageNet normalizasyonu oluşturur."""
    return transforms.Compose([
        transforms.Resize(
            (image_size, image_size),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_image_tensor(path: Path, transform: Optional[transforms.Compose] = None) -> torch.Tensor:
    """Görüntüyü Pillow ile açar (Türkçe klasör yollarıyla uyumlu) ve tensöre çevirir."""
    if transform is None:
        transform = build_image_transform()
    with Image.open(Path(path)) as img:
        rgb = img.convert("RGB")
        return transform(rgb)


def load_image_rgb_resized(path: Path, image_size: int = IMAGE_SIZE) -> np.ndarray:
    """Görselleştirme için normalize edilmemiş 224x224 RGB görüntüyü numpy dizisi olarak döner."""
    with Image.open(Path(path)) as img:
        rgb = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.uint8)


def get_mask_path(image_path: Path, data_root: Path) -> Optional[Path]:
    """Bir test görüntüsünün karşılık gelen ground_truth maske yolunu döndürür (good için None)."""
    image_path = Path(image_path)
    data_root = Path(data_root)
    defect_type = image_path.parent.name
    if defect_type == "good":
        return None
    mask_path = data_root / "ground_truth" / defect_type / f"{image_path.stem}_mask.png"
    if not mask_path.is_file():
        raise FileNotFoundError(f"Kusur maskesi bulunamadı: {mask_path}")
    return mask_path


def load_mask(
    image_path: Path,
    data_root: Path,
    image_size: int = IMAGE_SIZE,
) -> np.ndarray:
    """Gerçek maskeyi nearest komşu ile 224x224 boyutuna küçültüp ikili (0/1) dizi olarak döndürür."""
    mask_path = get_mask_path(image_path, data_root)
    if mask_path is None:
        return np.zeros((image_size, image_size), dtype=np.uint8)

    with Image.open(mask_path) as m:
        gray = m.convert("L").resize((image_size, image_size), Image.Resampling.NEAREST)
        arr = np.asarray(gray, dtype=np.uint8)
    return (arr > 0).astype(np.uint8)


def is_defective_path(image_path: Path) -> bool:
    """Test görüntüsünün kusurlu sınıfta olup olmadığını klasör adından belirler."""
    return Path(image_path).parent.name != "good"


# ---------------------------------------------------------------------------
# ResNet-18 forward hook ile katman özellik çıkarımı
# ---------------------------------------------------------------------------
class ResNet18FeatureExtractor:
    """Ön eğitimli ResNet-18'den forward hook ile seçili katman özelliklerini çıkarır.

    - Model ağırlıkları dondurulur (eğitim yok, eval modu).
    - Birden fazla katman verilirse, tüm haritalar aralarındaki en büyük uzamsal
      çözünürlüğe bilinear ile büyütülür ve kanal boyutunda birleştirilir.
      Örnek: layer2 (128x28x28) + layer3 (256x14x14) -> (384x28x28).
    """

    def __init__(
        self,
        layers: Sequence[str] = DEFAULT_LAYERS,
        device: Optional[torch.device] = None,
        pretrained: bool = True,
    ) -> None:
        self.layers = tuple(layers)
        if not self.layers:
            raise ValueError("En az bir katman belirtilmelidir.")
        for name in self.layers:
            if name not in SUPPORTED_LAYERS:
                raise ValueError(
                    f"Desteklenmeyen katman '{name}'. Geçerli seçenekler: {SUPPORTED_LAYERS}"
                )

        self.device = device if device is not None else get_device()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = models.resnet18(weights=weights)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.model.to(self.device)

        self._activations: dict[str, torch.Tensor] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Seçili ResNet-18 katmanlarına forward hook bağlar."""
        for layer_name in self.layers:
            module = getattr(self.model, layer_name)

            def _make_hook(name: str):
                def _hook(_module, _inputs, output: torch.Tensor) -> None:
                    self._activations[name] = output
                return _hook

            handle = module.register_forward_hook(_make_hook(layer_name))
            self._handles.append(handle)

    @torch.no_grad()
    def extract_features(self, batch: torch.Tensor) -> torch.Tensor:
        """Görüntü yığını (B, 3, 224, 224) için birleştirilmiş özellik haritası (B, C, H, W) döndürür."""
        self._activations.clear()
        x = batch.to(self.device, non_blocking=True)
        _ = self.model(x)

        # Seçili katman çıktıları arasındaki en büyük uzamsal boyutu (H, W) hedef al
        outputs = [self._activations[name] for name in self.layers]
        target_h = max(feat.shape[2] for feat in outputs)
        target_w = max(feat.shape[3] for feat in outputs)

        aligned: list[torch.Tensor] = []
        for feat in outputs:
            if feat.shape[2] != target_h or feat.shape[3] != target_w:
                # Daha küçük haritayı (örn. layer3: 14x14) bilinear ile hedef boyuta (28x28) büyüt
                feat = F.interpolate(
                    feat,
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                )
            aligned.append(feat)

        # Kanal boyutunda (dim=1) birleştir -> (B, C_toplam, H, W)
        fused = torch.cat(aligned, dim=1)
        self._activations.clear()
        return fused

    def close(self) -> None:
        """Bağlanan forward hook'ları temizler."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._activations.clear()

    def __enter__(self) -> "ResNet18FeatureExtractor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Yama belleği kurulumu (ayrı fonksiyon: 3. kişi D4 deneyinde kullanacak)
# ---------------------------------------------------------------------------
def _iter_image_batches(
    image_paths: Sequence[Path],
    batch_size: int,
    transform: transforms.Compose,
) -> Iterable[torch.Tensor]:
    """Görüntü yollarını yığınlar (batch) halinde okuyup (B, 3, H, W) tensörü üretir."""
    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start : start + batch_size]
        tensors = [load_image_tensor(p, transform=transform) for p in batch_paths]
        yield torch.stack(tensors, dim=0)


@torch.no_grad()
def build_patch_memory(
    image_paths: Sequence[Path],
    extractor: ResNet18FeatureExtractor,
    batch_size: int = 32,
    image_size: int = IMAGE_SIZE,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Normal bellek görüntülerinin tüm yamalarından yama belleği kurar.

    Dönüş:
    - memory_bank: (N_bellek * H * W, C) boyutunda float32 CPU tensörü.
    - grid_size: (H, W) yama ızgarası boyutu (örn. layer2+layer3 için (28, 28)).

    Not: Bu fonksiyon 3. kişinin D4 (bellek boyutu / örnekleme) deneyinde doğrudan
    kullanılabilmesi için akıştan bağımsız tutulmuştur.
    """
    if not image_paths:
        raise ValueError("Bellek kurmak için en az bir normal görüntü yolu gereklidir.")

    transform = build_image_transform(image_size=image_size)
    patch_chunks: list[torch.Tensor] = []
    grid_size: Optional[tuple[int, int]] = None

    for batch in _iter_image_batches(image_paths, batch_size=batch_size, transform=transform):
        feats = extractor.extract_features(batch)  # (B, C, H, W)
        b, c, h, w = feats.shape
        grid_size = (h, w)
        # (B, C, H, W) -> (B, H, W, C) -> (B * H * W, C)
        patches = feats.permute(0, 2, 3, 1).reshape(b * h * w, c).to("cpu", dtype=torch.float32)
        patch_chunks.append(patches)

    memory_bank = torch.cat(patch_chunks, dim=0).contiguous()
    assert grid_size is not None
    return memory_bank, grid_size


# ---------------------------------------------------------------------------
# Parça parça en yakın komşu (k=1, Öklid) ve anomali haritası son işleme
# ---------------------------------------------------------------------------
def default_chunk_sizes(grid_size: tuple[int, int], device: torch.device) -> tuple[int, int]:
    """Yama ızgarasına ve cihaza göre bellek taşmasını önleyen parça boyutlarını seçer."""
    h, w = grid_size
    patches_per_img = h * w
    if device.type == "cuda":
        # 56x56 (3136 yama/görüntü) gibi büyük ızgaralarda sorgu parçasını güvenli tut
        if patches_per_img >= 2000:
            return 1024, 32768
        return 1568, 32768
    # CPU için daha küçük parçalar önbellek dostudur
    return 512, 16384


@torch.no_grad()
def compute_nearest_distances(
    query_patches: torch.Tensor,
    memory_bank: torch.Tensor,
    query_chunk_size: int = 1024,
    memory_chunk_size: int = 32768,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Her sorgu yaması için bellekteki en yakın komşuya (k=1) Öklid uzaklığını parça parça hesaplar.

    Öklid karesi özdeşliği: ||q - m||^2 = ||q||^2 + ||m||^2 - 2 (q . m)
    Bu yöntem GPU matris çarpımı ile hem yüksek hız sağlar hem de tam (örneklemesiz)
    bellekte bellek taşmasını önlemek için sorgu ve bellek eksenlerinde parça parça çalışır.
    """
    if query_patches.ndim != 2 or memory_bank.ndim != 2:
        raise ValueError("query_patches ve memory_bank 2 boyutlu (N, C) olmalıdır.")
    if query_patches.shape[1] != memory_bank.shape[1]:
        raise ValueError(
            f"Kanal boyutları uyuşmuyor: sorgu={query_patches.shape[1]}, bellek={memory_bank.shape[1]}"
        )

    run_device = device if device is not None else get_device()
    n_queries = query_patches.shape[0]
    n_memory = memory_bank.shape[0]

    # Tüm sorgu yamalarının en küçük Öklid kare uzaklığını ve en yakın bellek indisini tut
    min_dist_sq = torch.full((n_queries,), float("inf"), dtype=torch.float32, device=run_device)
    best_indices = torch.zeros((n_queries,), dtype=torch.long, device=run_device)

    # Bellek normlarını bir kez hesapla
    mem_norms_cpu = (memory_bank * memory_bank).sum(dim=1)

    for m_start in range(0, n_memory, memory_chunk_size):
        m_end = min(m_start + memory_chunk_size, n_memory)
        m_chunk = memory_bank[m_start:m_end].to(run_device, dtype=torch.float32, non_blocking=True)
        m_norm = mem_norms_cpu[m_start:m_end].to(run_device, dtype=torch.float32, non_blocking=True).unsqueeze(0)

        for q_start in range(0, n_queries, query_chunk_size):
            q_end = min(q_start + query_chunk_size, n_queries)
            q_chunk = query_patches[q_start:q_end].to(run_device, dtype=torch.float32, non_blocking=True)
            q_norm = (q_chunk * q_chunk).sum(dim=1, keepdim=True)

            # Matris çarpımı ile kare Öklid uzaklıkları: (Q_parça, M_parça)
            dist_sq = q_norm + m_norm - 2.0 * torch.matmul(q_chunk, m_chunk.t())

            chunk_min, chunk_arg = dist_sq.min(dim=1)
            better = chunk_min < min_dist_sq[q_start:q_end]
            min_dist_sq[q_start:q_end] = torch.where(better, chunk_min, min_dist_sq[q_start:q_end])
            best_indices[q_start:q_end] = torch.where(
                better, chunk_arg + m_start, best_indices[q_start:q_end]
            )

    # Kayan nokta yuvarlama hatasını (özellikle uzaklık ~0 iken) gidermek için
    # bulunan en yakın bellek yamasıyla doğrudan kesin Öklid uzaklığını hesapla
    best_idx_cpu = best_indices.to("cpu")
    exact_distances = torch.empty((n_queries,), dtype=torch.float32)
    for q_start in range(0, n_queries, query_chunk_size):
        q_end = min(q_start + query_chunk_size, n_queries)
        q_sub = query_patches[q_start:q_end].to(dtype=torch.float32)
        m_sub = memory_bank[best_idx_cpu[q_start:q_end]].to(dtype=torch.float32)
        exact_distances[q_start:q_end] = torch.linalg.vector_norm(q_sub - m_sub, ord=2, dim=1)

    return exact_distances


def postprocess_anomaly_maps(
    patch_maps: np.ndarray | torch.Tensor,
    target_size: int = IMAGE_SIZE,
    sigma: float = GAUSSIAN_SIGMA,
) -> np.ndarray:
    """(N, H, W) yama uzaklık haritalarını 224x224'e bilinear büyütür ve Gauss (sigma=4) uygular."""
    if isinstance(patch_maps, np.ndarray):
        tensor = torch.from_numpy(patch_maps).to(dtype=torch.float32)
    else:
        tensor = patch_maps.to("cpu", dtype=torch.float32)

    single = False
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
        single = True
    if tensor.ndim != 3:
        raise ValueError(f"Beklenen boyut (H, W) veya (N, H, W), gelen: {tuple(tensor.shape)}")

    # Bilinear büyütme: (N, 1, H, W) -> (N, 1, 224, 224)
    upsampled = F.interpolate(
        tensor.unsqueeze(1),
        size=(target_size, target_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(1).numpy()

    # Her haritaya ayrı ayrı sigma=4 piksel Gauss yumuşatma uygula
    smoothed = np.empty_like(upsampled, dtype=np.float32)
    for i in range(upsampled.shape[0]):
        smoothed[i] = gaussian_filter(upsampled[i], sigma=sigma).astype(np.float32)

    return smoothed[0] if single else smoothed


@torch.no_grad()
def predict_anomaly_maps(
    image_paths: Sequence[Path],
    extractor: ResNet18FeatureExtractor,
    memory_bank: torch.Tensor,
    batch_size: int = 32,
    query_chunk_size: Optional[int] = None,
    memory_chunk_size: Optional[int] = None,
    image_size: int = IMAGE_SIZE,
    sigma: float = GAUSSIAN_SIGMA,
) -> np.ndarray:
    """Verilen görüntüler için (N, 224, 224) float32 piksel anomali haritalarını üretir."""
    if not image_paths:
        return np.empty((0, image_size, image_size), dtype=np.float32)

    transform = build_image_transform(image_size=image_size)
    all_maps: list[np.ndarray] = []

    for batch in _iter_image_batches(image_paths, batch_size=batch_size, transform=transform):
        feats = extractor.extract_features(batch)  # (B, C, H, W)
        b, c, h, w = feats.shape

        q_chunk, m_chunk = default_chunk_sizes((h, w), extractor.device)
        if query_chunk_size is not None:
            q_chunk = query_chunk_size
        if memory_chunk_size is not None:
            m_chunk = memory_chunk_size

        query_patches = feats.permute(0, 2, 3, 1).reshape(b * h * w, c).to("cpu", dtype=torch.float32)
        distances = compute_nearest_distances(
            query_patches=query_patches,
            memory_bank=memory_bank,
            query_chunk_size=q_chunk,
            memory_chunk_size=m_chunk,
            device=extractor.device,
        )
        patch_maps = distances.reshape(b, h, w)
        batch_maps = postprocess_anomaly_maps(patch_maps, target_size=image_size, sigma=sigma)
        all_maps.append(batch_maps)

    return np.concatenate(all_maps, axis=0).astype(np.float32)


def compute_pixel_threshold(
    dev_maps: np.ndarray,
    percentile: float = THRESHOLD_PERCENTILE,
) -> float:
    """Geliştirme normallerindeki tüm piksellerin belirtilen yüzdeliğini (varsayılan 99.5) döndürür."""
    if dev_maps.size == 0:
        raise ValueError("Eşik hesabı için geliştirme haritaları boş olamaz.")
    return float(np.percentile(dev_maps, percentile))


# ---------------------------------------------------------------------------
# Çıktı kaydetme ve görselleştirme yardımcıları
# ---------------------------------------------------------------------------
def to_project_relative_posix(path: Path, project_root: Path) -> str:
    """Dosya yolunu proje köküne göre ileri eğik çizgili (POSIX) göreli yola çevirir."""
    resolved_path = Path(path).resolve()
    resolved_root = Path(project_root).resolve()
    try:
        return resolved_path.relative_to(resolved_root).as_posix()
    except ValueError:
        return resolved_path.as_posix()


def save_map_paths_csv(
    test_paths: Sequence[Path],
    csv_path: Path,
    project_root: Path,
) -> None:
    """Haritaların sırasındaki dosya yollarını proje köküne göre CSV'ye yazar."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path"])
        for p in test_paths:
            writer.writerow([to_project_relative_posix(p, project_root)])


def save_example_figures(
    test_paths: Sequence[Path],
    test_maps: np.ndarray,
    threshold: float,
    data_root: Path,
    figures_dir: Path,
    image_size: int = IMAGE_SIZE,
) -> list[Path]:
    """Her kusur sınıfından birer ve normal (good) sınıftan bir örnek için 4 panelli şekil kaydeder.

    Paneller: [Orijinal Görüntü | Gerçek Maske | Anomali Isı Haritası | Eşiklenmiş Tahmin]
    """
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Her sınıftan (crack, cut, hole, print, good) ilk örneği seç
    chosen_indices: list[int] = []
    seen_classes: set[str] = set()
    for idx, path in enumerate(test_paths):
        cls_name = Path(path).parent.name
        if cls_name not in seen_classes:
            seen_classes.add(cls_name)
            chosen_indices.append(idx)

    # Isı haritalarının birbirleriyle kıyaslanabilmesi için ortak renk aralığı belirle
    vmin = float(np.min(test_maps))
    vmax = float(np.max(test_maps))
    if vmax <= vmin:
        vmax = vmin + 1e-6

    saved_paths: list[Path] = []
    for idx in chosen_indices:
        img_path = Path(test_paths[idx])
        cls_name = img_path.parent.name
        rgb = load_image_rgb_resized(img_path, image_size=image_size)
        gt_mask = load_mask(img_path, data_root=data_root, image_size=image_size)
        amap = test_maps[idx]
        pred_mask = (amap >= threshold).astype(np.uint8)

        fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
        axes[0].imshow(rgb)
        axes[0].set_title(f"Görüntü ({cls_name}/{img_path.name})")
        axes[0].axis("off")

        axes[1].imshow(gt_mask, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Gerçek Maske (224x224)")
        axes[1].axis("off")

        im = axes[2].imshow(amap, cmap="jet", vmin=vmin, vmax=vmax)
        axes[2].set_title(f"Isı Haritası (maks={amap.max():.2f})")
        axes[2].axis("off")
        fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

        axes[3].imshow(pred_mask, cmap="gray", vmin=0, vmax=1)
        axes[3].set_title(f"Eşiklenmiş Tahmin (>= {threshold:.2f})")
        axes[3].axis("off")

        fig.suptitle(
            f"Piksel Düzeyi Kusur Tespiti — Sınıf: {cls_name}",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout()

        out_path = figures_dir / f"example_{cls_name}_{img_path.stem}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)

    return saved_paths


# ---------------------------------------------------------------------------
# Ana uçtan uca akış (temel akış ve D2 deneyi aynı çekirdek fonksiyonları kullanır)
# ---------------------------------------------------------------------------
def run_pixel_level_pipeline(
    data_root: Path,
    layers: Sequence[str] = DEFAULT_LAYERS,
    output_dir: Optional[Path] = None,
    project_root: Optional[Path] = None,
    batch_size: int = 32,
    query_chunk_size: Optional[int] = None,
    memory_chunk_size: Optional[int] = None,
    seed: int = SEED,
    sigma: float = GAUSSIAN_SIGMA,
    percentile: float = THRESHOLD_PERCENTILE,
    prefer_cuda: bool = True,
    pretrained: bool = True,
    max_memory: Optional[int] = None,
    max_dev: Optional[int] = None,
    max_test: Optional[int] = None,
    save_outputs: bool = True,
    verbose: bool = True,
) -> dict:
    """Piksel düzeyi anomali tespiti akışını çalıştırır ve tüm sonuçları döndürür."""
    data_root = Path(data_root)
    if project_root is None:
        project_root = get_project_root()
    if output_dir is None:
        output_dir = project_root / "results"
    output_dir = Path(output_dir)

    # 1) Veri yollarını böl (%80 bellek, %20 geliştirme, sıralı test)
    memory_paths, dev_paths, test_paths = load_splits(data_root=data_root, seed=seed)
    if max_memory is not None:
        memory_paths = memory_paths[:max_memory]
    if max_dev is not None:
        dev_paths = dev_paths[:max_dev]
    if max_test is not None:
        test_paths = test_paths[:max_test]

    device = get_device(prefer_cuda=prefer_cuda)
    if verbose:
        print(f"Cihaz: {device} | Katmanlar: {list(layers)}")
        print(
            f"Veri bölümü -> bellek: {len(memory_paths)}, "
            f"geliştirme: {len(dev_paths)}, kontrol: {len(test_paths)}"
        )

    with ResNet18FeatureExtractor(layers=layers, device=device, pretrained=pretrained) as extractor:
        # 2) Yama belleğini yalnızca bellek normallerinden kur
        memory_bank, grid_size = build_patch_memory(
            image_paths=memory_paths,
            extractor=extractor,
            batch_size=batch_size,
            image_size=IMAGE_SIZE,
        )
        if verbose:
            print(f"Yama belleği boyutu: {tuple(memory_bank.shape)} | Izgara: {grid_size}")

        # 3) Geliştirme normallerinden piksel eşiğini belirle (test verisine bakılmaz)
        dev_maps = predict_anomaly_maps(
            image_paths=dev_paths,
            extractor=extractor,
            memory_bank=memory_bank,
            batch_size=batch_size,
            query_chunk_size=query_chunk_size,
            memory_chunk_size=memory_chunk_size,
            image_size=IMAGE_SIZE,
            sigma=sigma,
        )
        threshold = compute_pixel_threshold(dev_maps, percentile=percentile)
        if verbose:
            print(
                f"Geliştirme haritaları: {dev_maps.shape} | "
                f"Piksel eşiği (p{percentile}): {threshold:.6f}"
            )

        # 4) Kontrol (test) görüntüleri için anomali haritalarını üret
        test_maps = predict_anomaly_maps(
            image_paths=test_paths,
            extractor=extractor,
            memory_bank=memory_bank,
            batch_size=batch_size,
            query_chunk_size=query_chunk_size,
            memory_chunk_size=memory_chunk_size,
            image_size=IMAGE_SIZE,
            sigma=sigma,
        )
        if verbose:
            print(
                f"Kontrol haritaları: {test_maps.shape}, dtype={test_maps.dtype}, "
                f"aralık=[{test_maps.min():.4f}, {test_maps.max():.4f}]"
            )

    saved_figures: list[Path] = []
    if save_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "maps.npy", test_maps.astype(np.float32))
        save_map_paths_csv(test_paths, output_dir / "map_paths.csv", project_root=project_root)
        (output_dir / "pixel_threshold.txt").write_text(f"{threshold:.6f}\n", encoding="utf-8")
        saved_figures = save_example_figures(
            test_paths=test_paths,
            test_maps=test_maps,
            threshold=threshold,
            data_root=data_root,
            figures_dir=output_dir / "figures",
            image_size=IMAGE_SIZE,
        )
        if verbose:
            print(f"Çıktılar kaydedildi: {output_dir} ({len(saved_figures)} örnek görsel)")

    return {
        "device": str(device),
        "layers": tuple(layers),
        "grid_size": grid_size,
        "memory_shape": tuple(memory_bank.shape),
        "dev_maps": dev_maps,
        "test_maps": test_maps,
        "test_paths": test_paths,
        "threshold": threshold,
        "saved_figures": saved_figures,
    }


def _parse_args() -> argparse.Namespace:
    root = get_project_root()
    parser = argparse.ArgumentParser(
        description="MVTec AD hazelnut için ResNet-18 tabanlı piksel düzeyi kusur tespiti."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=root / "data" / "hazelnut",
        help="hazelnut veri seti kök klasörü (varsayılan: data/hazelnut)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "results",
        help="Çıktı klasörü (varsayılan: results)",
    )
    parser.add_argument(
        "--layers",
        nargs="+",
        default=list(DEFAULT_LAYERS),
        choices=list(SUPPORTED_LAYERS),
        help="Kullanılacak ResNet-18 katmanları (varsayılan: layer2 layer3)",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Görüntü yığın boyutu")
    parser.add_argument("--query-chunk-size", type=int, default=None, help="Sorgu yama parça boyutu")
    parser.add_argument("--memory-chunk-size", type=int, default=None, help="Bellek yama parça boyutu")
    parser.add_argument("--cpu", action="store_true", help="GPU olsa bile CPU kullan")
    parser.add_argument("--max-memory", type=int, default=None, help="Hızlı test için bellek görüntü sınırı")
    parser.add_argument("--max-dev", type=int, default=None, help="Hızlı test için geliştirme görüntü sınırı")
    parser.add_argument("--max-test", type=int, default=None, help="Hızlı test için kontrol görüntü sınırı")
    parser.add_argument("--no-save", action="store_true", help="Çıktı dosyalarını diske yazma")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_pixel_level_pipeline(
        data_root=args.data_root,
        layers=args.layers,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        query_chunk_size=args.query_chunk_size,
        memory_chunk_size=args.memory_chunk_size,
        prefer_cuda=not args.cpu,
        max_memory=args.max_memory,
        max_dev=args.max_dev,
        max_test=args.max_test,
        save_outputs=not args.no_save,
        verbose=True,
    )


if __name__ == "__main__":
    main()
