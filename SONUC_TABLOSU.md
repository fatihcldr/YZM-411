# Birleşik Sonuç Tablosu (Ortak Kural 7)

**Grup 8 — YZM 411 Bilgisayarlı Görü (2026–2027 Güz)**
**Veri:** MVTec AD / `hazelnut` (`SEED = 42`, Bellek = 312 normal, Geliştirme = 79 normal, Kontrol = 110 [40 good + 70 kusurlu])
**Gövde:** `torchvision.models.resnet18` (`ResNet18_Weights.IMAGENET1K_V1`, eğitim yok)

---

## Ana Sonuç Tablosu

| Adım | Yöntem ve ayar | Ölçüt | Tahmin | Geliştirme | Kontrol | Not |
|---|---|---|---|---|---|---|
| 2 (Temel görüntü) | ResNet-18 512-d (`fc=Identity`) + 1-NN, eşik gel. %99 | Görüntü AUROC / recall / yanlış alarm | AUROC > 0,90; yanlış alarm < %5; küçük kusurlarda recall düşer | Yanlış alarm 0,013 (1/79), eşik **10,43** | AUROC **0,959**, recall **0,771** (54/70), yanlış alarm **0,025** (1/40) | CPU'da 29,9 s (`src/image_level.py` — Mustafa) |
| 3–4 (Temel piksel) | ResNet-18 `layer2+layer3` (384×28×28) + 1-NN tam bellek (244.608 yama), 224×224 bilinear, Gauss `σ=4`, eşik gel. %99,5 | Piksel AUROC / IoU / Dice / alan farkı medyanı | Piksel AUROC > 0,95; `σ=4` nedeniyle tahmin alanı büyük, IoU/Dice düşük | Eşik **3,3588** (p99,5) | Piksel AUROC **0,9819**, IoU **0,3243**, Dice **0,4659**, alan farkı medyanı **+1835 px** | GPU'da 31,3 s (`src/pixel_level.py`, `src/evaluate.py` — Fatih & Gökçe) |
| 5 (Tür bazında) | Temel görüntü sistemi (`k=1`, sabit eşik 10,43) kusur türü kırılımı | Tür bazında görüntü recall | `crack`/`hole` yüksek, `print` düşük | Eşik 10,43 sabit | `crack` **0,833** (15/18), `hole` **0,778** (14/18), `cut` **0,765** (13/17), `print` **0,706** (12/17) | En çok kaçan tür `print` (`missed_print_003.png`, `missed_print_013.png` — Gökçe) |
| D2 (Katman) | Tek değişken katman: `layer1` / `layer2` / `layer3` / `layer2+layer3` (`σ=4`, tam bellek) | Piksel AUROC (70 kusurlu) | `layer2+layer3` > `layer2` > `layer3`; `layer1` 56×56 maliyetli | – | **0,9826** / **0,9797** / **0,9744** / **0,9819** | `layer2+layer3` hız/doğruluk dengesinde en iyi (19,8 s vs `layer1` 48,9 s) (`experiments/d2_layers.py` — Fatih) |
| D3 (Komşu sayısı) | Tek değişken `k = 1 / 5 / 20` (en yakın `k` ortalama Öklid uzaklığı) | Görüntü AUROC | `k=1 ≈ k=5 > k=20` (fark ≤ 0,01) | Her `k` için gel. %99 (10,43 / 10,63 / 11,84) | **0,9589** / **0,9618** / **0,9546** (recall: 0,771 / 0,843 / 0,700) | Tahmin tuttu; temel sistem kontrole bakılmadan `k=1`'de bırakıldı (`experiments/d3_knn.py` — Mustafa) |
| D4 (Bellek boyutu) | Tek değişken rastgele bellek oranı: `%10` (24.461) / `%50` (122.304) / `%100` (244.608) | Piksel AUROC / sorgu süresi (ms/görüntü) | %10'da büyük hızlanma, < 0,01 AUROC kaybı | Her oran için gel. %99,5 (3,66 / 3,44 / 3,36) | **0,9798** (18,9 ms) / **0,9814** (53,6 ms) / **0,9819** (105,0 ms) | %10 bellek ile ~5,5× hızlanma, yalnız 0,0021 AUROC kaybı (`experiments/d4_memory.py` — Gökçe) |
| **Sonraki Kontrol (Hata İncelemesi — Kural 6)** | `layer2+layer3` piksel anomali haritasının maksimumu `max(pixel_map)` ile görüntü skoru, eşik gel. %99 | Görüntü AUROC / recall / yanlış alarm / `print` recall | `print/003` ve `print/013` yakalanır, `print` ve genel recall artar, FA < %5 | Yanlış alarm 0,013 (1/79), eşik **4,0272** | AUROC **0,9979**, recall **0,9571** (67/70), yanlış alarm **0,025** (1/40), `print` recall **1,000** (17/17) | Kaçan `print/003.png` (4,51) ve `print/013.png` (5,05) yakalandı; FA artmadan +13 kusurlu daha bulundu (`results/followup_max_patch.csv`) |

---

## Kusur Türüne Göre Ayrıntılı Kırılım

| Kusur Türü | Adet (`n`) | Temel Recall (512-d) | Sonraki Kontrol Recall (`max(map)`) | Piksel IoU | Piksel Dice | Alan Farkı Medyanı (px) |
|---|---:|---:|---:|---:|---:|---:|
| `crack` | 18 | 0,833 (15/18) | **0,944** (17/18) | 0,481 | 0,621 | +1866,5 |
| `cut` | 17 | 0,765 (13/17) | **0,882** (15/17) | 0,207 | 0,339 | +1387,0 |
| `hole` | 18 | 0,778 (14/18) | **1,000** (18/18) | 0,241 | 0,376 | +1893,0 |
| `print` | 17 | 0,706 (12/17) | **1,000** (17/17) | 0,364 | 0,523 | +2136,0 |
| **Toplam / Ortalama** | **70** | **0,771** (54/70) | **0,957** (67/70) | **0,324** | **0,466** | **+1835,0** |

---

## Hata İncelemesi Özeti (Ortak Kural 6)

- **Örnek 1 — `data/hazelnut/test/print/003.png`** ([results/figures/missed_print_003.png](results/figures/missed_print_003.png)): Temel 512-d görüntü skoru `8,22` (eşik `10,43` altında → kaçtı). Fındık kabuğunun sağ kenarındaki küçük beyaz baskı lekesi, global ortalama havuzlamada sağlam bölgelerin ortalaması içinde ezilmiştir. Buna karşın `layer2+layer3` piksel ısı haritasında bu bölge belirgin tepe (`4,51`) vermiştir.
- **Örnek 2 — `data/hazelnut/test/print/013.png`** ([results/figures/missed_print_013.png](results/figures/missed_print_013.png)): Temel 512-d görüntü skoru `7,95` (eşik `10,43` altında → kaçtı). Benzer şekilde dar bir alandaki beyaz baskı lekesi global özet vektörde zayıf kalmış, ancak piksel ısı haritasında yüksek tepe (`5,05`) üretmiştir.
- **Sonraki Kontrol:** Görüntü skoru `max(pixel_map)` olarak alındığında ve eşik yalnızca geliştirme normallerinin %99'undan (`4,0272`) belirlendiğinde, her iki örnek de yakalanmış (`pred=1`), `print` recall'ı `%70,6`'dan `%100,0`'e, genel recall `%77,1`'den `%95,7`'ye ve görüntü AUROC `0,959`'dan `0,998`'e yükselmiştir; üstelik yanlış alarm oranı `%2,5` (`1/40`) seviyesinde sabit kalmıştır.

---

## Çalışma Kayıtları (Ortak Kural 3)

Tüm deneylerin `girdi + model + ağırlık sürümü + parametre + çıktı + donanım + süre + yorum` biçimindeki tam kayıtları [results/full_run_log.csv](results/full_run_log.csv) (ve 1. kişinin ham kayıtları [results/run_log.csv](results/run_log.csv)) dosyalarındadır.
