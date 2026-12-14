# Üretimde Kusur Kontrolü: Yalnız Normal Örneklerle

## Amaç

- **H1:** "Kusurlu mu?" kararını normal örneklerden öğrenilen uzaklıkla vermek.
- **H2:** Eşiği yalnız normal örneklerden belirleyip kontrolde sabit tutmak.
- **H3:** Kusurun yerini yama özellikleriyle bulup IoU ve Dice ile ölçmek.
- **H4:** Hangi kusur türünün kaçtığını incelemek.

## Veri

MVTec AD (CC BY-NC-SA 4.0), kategori: **`hazelnut`**. Veri depoya **yüklenmez** (`.gitignore`).

| Küme | Kaynak | Adet | Kullanım |
|---|---|---|---|
| Bellek | `train/good` %80 (aşağı yuvarlanır) | 312 | Normal bellek |
| Geliştirme | `train/good` %20 | 79 | Yalnız eşik belirleme |
| Kontrol | `test/` (good, crack, cut, hole, print) + `ground_truth/` | 110 | Yalnız ölçüm |


Kurulum: <https://www.mvtec.com/company/research/datasets/mvtec-ad> adresinden `hazelnut` arşivini indirip şu yapıya çıkarın:

##### ÖNEMLİ!!!
data/hazelnut/
├── train/good/*.png
├── test/{good,crack,cut,hole,print}/*.png
└── ground_truth/{crack,cut,hole,print}/*_mask.png


Veri başka bir yerdeyse `--data <klasör>` argümanını verin ya da `MVTEC_ROOT` ortam değişkenini ayarlayın.

## Ortak kurallar

- `SEED = 42`, herkes aynı 80/20 ayrımını kullanır (`src/data.py > split()`).
- Gövde: ImageNet ön eğitimli ResNet-18 (`IMAGENET1K_V1`), **eğitim yapılmaz**.
- Giriş 224×224 ve ImageNet normalizasyonu. Maskeler de 224×224'e **nearest** ile küçültülür.
- Eşikler kontrol verisine bakılarak değiştirilmez.
- Her deneyde yalnız bir ayar değişir.
- Ortak sabitler ve dönüşümler `src/data.py` içindedir. Herkes buradan `import` eder, kopyalamaz.

## Klasör yapısı

```
├── README.md
├── requirements.txt
├── src/
│   ├── data.py          # 1. Kişi: ayrım, etiket, dönüşümler
│   ├── image_level.py   # 1. Kişi: 512'lik vektör, k-NN skoru, %99 eşik, metrikler
│   ├── pixel_level.py   # 2. Kişi
│   └── evaluate.py      # 3. Kişi
├── experiments/         # d2_layers.py, d3_knn.py, d4_memory.py
├── data/                # (depoda yok) MVTec AD
└── results/             # scores.csv, maps.npy, tablolar, şekiller, run_log.csv
```

## Kurulum ve çalıştırma

Komutlar proje kökünden çalıştırılır:

```bash
pip install -r requirements.txt

python -m src.data                 # ayrımı kontrol et: bellek=312, gelistirme=79, kontrol=110
python -m src.image_level          # temel sistem (k=1) → results/scores.csv
python experiments/d3_knn.py       # Deney D3 → results/d3_knn.csv
```

İlk çalıştırmada ResNet-18 ağırlıkları indirilir. Özellikler `results/cache/` altına kaydedilir, D3 bunları yeniden kullanır. CPU'da birkaç dakika sürer.

## Dosyalar arası anlaşma

| Çıktı | Üreten | İçerik |
|---|---|---|
| `split()` | 1. Kişi | `bellek, gelistirme, kontrol` açılabilir `Path` listeleri |
| `results/scores.csv` | 1. Kişi | `path, defect_type, label, score, pred` (kontrol sırasıyla; `path` = `data/hazelnut/test/...`, `map_paths.csv` ile aynı biçim) |
| `results/image_threshold.txt` | 1. Kişi | Tek sayı (görüntü eşiği) |
| `results/maps.npy` | 2. Kişi | `(N, 224, 224)`, `scores.csv` ile aynı sırada |
| `results/pixel_threshold.txt` | 2. Kişi | Tek sayı |

**Sıra kuralı:** `kontrol` listesi karıştırılmaz. Sıra, (tür klasörü, dosya adı) şeklinde alfabetiktir. 2. ve 3. Kişi aynı sırayı `split()` çağrısından alır.

2. ve 3. Kişi için `src/data.py` yardımcıları:

```python
from src.data import split, MVTecDataset, load_image, load_mask, label_of, defect_type, \
                     mask_path, rel_path, set_seed, get_device, SEED, IMG_SIZE, RESULTS_DIR

bellek, gelistirme, kontrol = split()
ds = MVTecDataset(kontrol, with_mask=True)   # item: image (3,224,224), mask (224,224) bool, label, defect_type, path
gt = load_mask(kontrol[0])                   # good için tamamen False
```

---

## 1. Kişi: Veri, görüntü düzeyi, D3

### `data.py`
- `train/good` yolları sıralanır, `random.Random(42)` ile karıştırılır, 80/20 ayrılır.
- Kontrol kümesinde kusur türü klasör adından alınır: `good = 0`, diğerleri `1`.
- Ortak dönüşümler: görüntü `Resize(224,224, bilinear) → ToTensor → Normalize(ImageNet)`, maske `Resize(224,224, nearest)`.

### `image_level.py`
- ResNet-18'in `fc` katmanı `Identity` yapılır → global ortalama havuzlama sonrası **512'lik vektör**.
- Skor: bellekteki en yakın komşuya Öklid uzaklığı (`torch.cdist`, k=1).
- Eşik: geliştirme skorlarının **99. yüzdeliği**. Kontrolde değiştirilmez.
- Kontrolde **AUROC** (eşiksiz), **recall** (kusurlularda `pred=1` oranı) ve **yanlış alarm oranı** (good'larda `pred=1` oranı) hesaplanır.
- Her çalıştırma `results/run_log.csv` dosyasına bir satır ekler: girdi, model ve ağırlık sürümü, parametreler, çıktı, donanım, süre.

### Deney D3: komşu sayısı
k = 1, 5, 20 (en yakın k komşuya **ortalama** uzaklık) için görüntü AUROC hesaplanır. Diğer her şey temel sistemle aynıdır. Eşik her k için yine yalnız geliştirme skorlarından alınır.

**D3 ön tahmini** (çalıştırmadan önce yazıldı, ortak kural 2):
> k=1 ile k=5 arasında görüntü AUROC farkı küçük kalacak (≤ 0,01). k=20'de uzak normal komşular ortalamaya girdiği için AUROC biraz düşecek. En iyi sonucu k=1 ya da k=5 verecek.

### Hazır model kontrolü (ders slaytı 69)

| Soru | Cevap |
|---|---|
| Ön işleme seçilen ağırlıkla uyumlu mu? | Kısmen. `IMAGENET1K_V1` için ImageNet ortalama/std normalizasyonu aynen kullanılıyor. Resmî ön işlem `Resize(256)+CenterCrop(224)` olduğu hâlde biz doğrudan 224×224'e boyutluyoruz. Kırpma kenardaki kusuru kesebilir ve piksel maskesiyle hizayı bozabilir. Bu bilinçli bir sapmadır ve tüm üyeler aynısını kullanır. |
| Çıktıdaki sınıf kimliği hangi etikete ait? | Sınıf çıktısı kullanılmıyor: `fc = Identity`. ImageNet'in 1000 sınıfı yerine 512'lik özellik vektörü alınıyor. "Kusurlu" kararını sınıflandırıcı değil, belleğe uzaklık veriyor. |
| `eval` / `inference_mode` doğru yerde mi? | `model.eval()` model kurulurken çağrılıyor (BatchNorm sabit), çıkarım `@torch.no_grad()` altında, tüm parametreler `requires_grad=False`. |
| Hangi görüntü ölçeğinde? | 224×224 RGB, [0,1] → ImageNet normalizasyonu. Orijinal hazelnut görüntüleri 1024×1024. |
| Model kimliği ve lisans? | `torchvision.models.resnet18`, `ResNet18_Weights.IMAGENET1K_V1` (He vd., 2016). torchvision kodu BSD-3-Clause lisanslıdır. Ağırlıklar ImageNet üzerinde eğitilmiştir ve ImageNet kullanım koşullarına (ticari olmayan araştırma) tabidir. |

## Kaynaklar ve lisanslar

- **Veri:** Bergmann, P. vd., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019. Lisans: CC BY-NC-SA 4.0. Veri depoya yüklenmez.
- **Model:** He, K. vd., *Deep Residual Learning for Image Recognition*, CVPR 2016. Ağırlıklar: torchvision `ResNet18_Weights.IMAGENET1K_V1` (torchvision BSD-3-Clause).
- **Yöntem fikri:** Görüntü düzeyi k-NN uzaklığı: Bergman vd., *Deep Nearest Neighbor Anomaly Detection*, 2020. Yama belleği: Roth vd., *Towards Total Recall in Industrial Anomaly Detection (PatchCore)*, CVPR 2022. Makalede ya da model sayfasında bildirilen sayılar kendi sonucumuz olarak gösterilmez.




## Sonuçlar (doldurulacak)

### Temel sistem

| Görüntü AUROC | Recall | Yanlış alarm | Piksel AUROC | IoU | Dice | Alan farkı medyanı |
|---|---|---|---|---|---|---|
| 0,959 | 0,771 (54/70) | 0,025 (1/40) | | | | |

### Kusur türüne göre recall

| crack | cut | hole | print |
|---|---|---|---|
| | | | |

### Deneyler

| Deney | Ayar | AUROC | Sorgu süresi |
|---|---|---|---|
| D2 | layer1 / layer2 / layer3 | | – |
| D3 | k = 1 / 5 / 20 | 0,959 / **0,962** / 0,955 | – |
| D4 | %10 / %50 / %100 | | |

## Sonuç tablosu (ortak kural 7)

| Adım | Yöntem ve ayar | Ölçüt | Tahmin | Geliştirme | Kontrol | Not |
|---|---|---|---|---|---|---|
| 1 | ResNet-18 512'lik vektör + 1-NN, eşik gel. %99 | Görüntü AUROC / recall / yanlış alarm | | Yanlış alarm 0,013 (1/79) | AUROC 0,959, recall 0,771, yanlış alarm 0,025 | Eşik 10,43. CPU'da 29,9 s |
| D3 | k = 1 / 5 / 20 | Görüntü AUROC | k=1≈k=5 > k=20 | – | 0,959 / 0,962 / 0,955 | Tahmin tuttu: k=1–k=5 farkı 0,003; k=20 en düşük. Recall: 0,771 / 0,843 / 0,700. Temel sistem k=1'de kalır (kontrole bakıp ayar değiştirilmez). |

