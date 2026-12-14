# Bireysel Not — Fatih (2. Kişi)

## 1. Çalıştırdığım Modül, Deney ve Dosyalar
- **Piksel düzeyi kusur tespiti:** `src/pixel_level.py` (çıktılar: `results/maps.npy`, `results/map_paths.csv`, `results/pixel_threshold.txt`, `results/figures/example_*.png`).
- **Tek değişkenli deney (D2 — Katman seçimi):** `experiments/d2_layers.py` (çıktılar: `results/d2_layers.csv`, `results/figures/d2_layers.png`).
- **Otomatik testler ve birleşik defter:** `tests/test_pixel_level.py`, `tests/test_d2_layers.py`, `tests/test_integration.py` (22/22 test geçti) ve `proje_defteri.ipynb`.

## 2. Önceki Tahminim (D2)
`layer2+layer3` birleşiminin hem yerel doku hem anlamsal bağlam taşıdığı için tekil `layer2` ve `layer3`'ten daha yüksek piksel AUROC vereceğini; 14×14 kaba ızgaraya sahip `layer3`'ün küçük kusurları bulanıklaştırarak en düşük sonucu alacağını; 56×56 yüksek çözünürlüklü `layer1`'in ise ince yüzey kusurlarında güçlü ancak bellek ve süre açısından belirgin biçimde daha maliyetli olacağını öngördüm.

## 3. Ölçtüğüm Sonuçlar (GPU: NVIDIA RTX 4060 Laptop GPU)
| Ayar | Izgara | Kanal | Bellek Yaması | Piksel AUROC (70 kusurlu) | Süre (s) |
|---|---|---:|---:|---:|---:|
| `layer1` | 56×56 | 64 | 978.432 | **0,9826** | 48,86 |
| `layer2` | 28×28 | 128 | 244.608 | 0,9797 | 19,20 |
| `layer3` | 14×14 | 256 | 61.152 | 0,9744 | 16,18 |
| `layer2+layer3` *(referans)* | 28×28 | 384 | 244.608 | **0,9819** | 19,82 |

Temel piksel sisteminde (`layer2+layer3`) geliştirme normallerinin 99,5. yüzdeliğinden elde edilen sabit piksel eşiği **`3,358782`** olmuştur.

## 4. Açıklama
Tahminim büyük ölçüde doğrulandı: `layer2+layer3` (`0,9819`) tekil `layer2` (`0,9797`) ve `layer3`'ü (`0,9744`) geçti. `layer1` (`0,9826`) yüksek uzamsal çözünürlük sayesinde yalnızca `0,0007` puan öne çıksa da 4 kat fazla bellek yaması (978 bin) ve ~2,5 kat daha uzun çalışma süresi gerektirdi. Bu nedenle `layer2+layer3` doğruluk–maliyet dengesinde en uygun katman seçimidir.

## 5. Sonraki Kontrolüm
Görüntü düzeyi hata incelemesinde kaçan `print/003.png` ve `print/013.png` örneklerinin ürettiğim piksel ısı haritalarında çok net tepe verdiğini (`4,51` ve `5,05`) gözlemledim. Sonraki kontrol olarak `layer2+layer3` piksel haritalarının maksimumunu (`max(pixel_map)`) görüntü skoru alıp eşiği yine yalnız geliştirme normallerinin %99'undan (`4,0272`) sabitlediğimde, kontrol görüntü AUROC'u `0,9589`'dan **`0,9979`'a**, recall `0,7714`'ten **`0,9571`'e** (67/70) ve `print` recall'ı `0,706`'dan **`1,000`'e** (17/17) yükseldi; yanlış alarm oranı `%2,5` (`1/40`) düzeyinde sabit kaldı.
