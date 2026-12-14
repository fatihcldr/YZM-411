# Bireysel Not — Mustafa (1. Kişi)

> *(Not: Aşağıdaki özet Mustafa'nın kendi `README_proje.md`, `src/data.py`, `src/image_level.py` ve `experiments/d3_knn.py` çıktılarından derlenmiştir; sunum öncesi son kontrolü kendisine aittir.)*

## 1. Çalıştırdığım Modül, Deney ve Dosyalar
- **Ortak veri ayrımı ve dönüşümler:** `src/data.py` (`SEED = 42`, `312` bellek / `79` geliştirme / `110` kontrol, 224×224 ImageNet ön işleme, `NEAREST` maske küçültme).
- **Görüntü düzeyi temel sistem (H1, H2):** `src/image_level.py` (çıktılar: `results/scores.csv`, `results/image_threshold.txt`, `results/image_metrics.csv`, `results/run_log.csv`).
- **Tek değişkenli deney (D3 — Komşu sayısı):** `experiments/d3_knn.py` (çıktı: `results/d3_knn.csv`).

## 2. Önceki Tahminim (D3)
`k=1` ile `k=5` arasında görüntü AUROC farkının küçük kalacağını (≤ 0,01), `k=20`'de uzak normal komşular ortalamaya girdiği için AUROC'un biraz düşeceğini ve en iyi sonucu `k=1` ya da `k=5`'in vereceğini öngördüm.

## 3. Ölçtüğüm Sonuçlar (CPU: Intel Core, 29,9 s + D3 0,3 s)
- **Temel sistem (`k=1`):** Geliştirme %99 eşiği = `10,4288` (geliştirme yanlış alarm `0,013` [1/79]). Kontrol kümesinde **Görüntü AUROC = `0,9589`**, **Recall = `0,7714`** (54/70), **Yanlış alarm = `0,0250`** (1/40).
- **Deney D3 (`k = 1 / 5 / 20`):**
  - `k = 1`: AUROC = `0,9589`, Recall = `0,7714`, Yanlış alarm = `0,0250`, Eşik = `10,4288`
  - `k = 5`: AUROC = **`0,9618`**, Recall = **`0,8429`**, Yanlış alarm = `0,0250`, Eşik = `10,6274`
  - `k = 20`: AUROC = `0,9546`, Recall = `0,7000`, Yanlış alarm = `0,0000`, Eşik = `11,8359`

## 4. Açıklama
Ön tahminim birebir doğrulandı: `k=1` ile `k=5` arasındaki AUROC farkı yalnızca `0,0029` oldu ve `k=20` en düşük AUROC'u (`0,9546`) verdi. `k=5` yerel gürültüyü hafifçe yumuşatarak AUROC ve recall'ı artırdı; ancak kontrol kümesine bakarak temel sistem ayarı değiştirilmemesi kuralı gereği temel sistem `k=1`'de sabit tutuldu.

## 5. Sonraki Kontrolüm
512 boyutlu global ortalama havuzlama vektörü küçük ve yerel kusurları (`print/003.png`, `print/013.png`) arka planla harmanladığı için görüntü düzeyinde kaçırmaktadır. Ekip olarak yapılan sonraki kontrolde görüntü skoru piksel yama haritasının maksimumu (`max(pixel_map)`) ile alındığında (yine geliştirme %99 eşiğiyle) yanlış alarm oranı `%2,5` sabit kalırken görüntü AUROC'u `0,9979`'a ve recall `0,9571`'e çıkmıştır.
