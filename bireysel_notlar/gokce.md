# Bireysel Not — Gökçe (3. Kişi)

> *(Not: Aşağıdaki özet Gökçe'nin kendi `src/evaluate.py` ve `experiments/d4_memory.py` kodları ile `results/` çıktılarından derlenmiştir; sunum öncesi son kontrolü kendisine aittir.)*

## 1. Çalıştırdığım Modül, Deney ve Dosyalar
- **Ölçüm, tür bazında recall ve kaçan örnek analizi (H3, H4):** `src/evaluate.py` (çıktılar: `results/pixel_metrics.csv`, `results/per_image_pixel.csv`, `results/recall_by_type.csv`, `results/figures/missed_print_003.png`, `results/figures/missed_print_013.png`).
- **Tek değişkenli deney (D4 — Bellek boyutu):** `experiments/d4_memory.py` (çıktılar: `results/d4_memory.csv`, `results/figures/d4_memory.png`).

## 2. Önceki Tahminim (D4)
Normal fındık görüntülerindeki yamalarda tekrarlı dokular fazla olduğu için yama belleğini rastgele `%10`'a düşürmenin sorgu süresini belirgin biçimde azaltacağını, piksel AUROC'ta ise yalnızca küçük bir düşüş (< 0,01) oluşturacağını; bellek `%100`'e çıktıkça AUROC'un doyuma ulaşırken sorgu süresinin yaklaşık doğrusal artacağını öngördüm.

## 3. Ölçtüğüm Sonuçlar (GPU: NVIDIA RTX 3060 Laptop GPU)
- **Temel piksel ölçümü (70 kusurlu görüntü, piksel eşiği `3,3588`):**
  - **Piksel AUROC = `0,9819`**, **IoU = `0,3243`**, **Dice = `0,4659`**, **Alan farkı medyanı = `+1835` piksel**.
  - **Tür bazında görüntü recall:** `crack = 0,833` (15/18), `hole = 0,778` (14/18), `cut = 0,765` (13/17), `print = 0,706` (12/17). En çok kaçan tür **`print`** oldu (`print/003.png` ve `print/013.png`).
- **Deney D4 (Bellek oranı `%10 / %50 / %100`, `SEED = 42`):**
  - `%10` (`24.461` yama): Piksel AUROC = `0,9798`, Sorgu = **`18,9 ms/görüntü`**, Eşik = `3,657`
  - `%50` (`122.304` yama): Piksel AUROC = `0,9814`, Sorgu = `53,6 ms/görüntü`, Eşik = `3,441`
  - `%100` (`244.608` yama): Piksel AUROC = **`0,9819`**, Sorgu = `105,0 ms/görüntü`, Eşik = `3,359`

## 4. Açıklama
Ön tahminim doğrulandı: `%10` rastgele yama belleğiyle sorgu süresi `105,0 ms`'den `18,9 ms`'ye (~5,5× hızlanma) düşerken piksel AUROC kaybı yalnızca `0,0021` oldu. Ayrıca piksel AUROC çok yüksek (`0,9819`) olmasına karşın IoU (`0,3243`) ve Dice (`0,4659`) değerlerinin daha düşük kalması, `σ=4` Gauss yumuşatmanın tahmin bölgesini gerçek maskeden ortalama `+1835` piksel daha geniş üretmesinden kaynaklanmaktadır.

## 5. Sonraki Kontrolüm
Kaçan `print/003.png` (görüntü skoru `8,22`) ve `print/013.png` (görüntü skoru `7,95`) örneklerinin piksel ısı haritalarında çok net biçimde tespit edildiği görüldü. Sonraki kontrolde görüntü kararının 512-d global vektör yerine `max(pixel_map)` ile (geliştirme %99 eşiği `4,0272` sabit tutularak) verilmesiyle `print` recall'ı `0,706`'dan **`1,000`'e** (17/17), genel recall `0,771`'den **`0,957`'ye** çıktı ve her iki kaçan örnek de yakalandı.
