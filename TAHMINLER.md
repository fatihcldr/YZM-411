# Ön Tahminler (Ortak Kural 2)

Bu dosya, temel sistem adımları, her üyenin tek değişkenli **D** deneyi (D2, D3, D4) ve hata incelemesi sonraki kontrolü için **çalıştırmadan önce** yazılan iki cümlelik tahminleri içerir.

---

## Temel Sistem Adımları

### Adım 2 — Görüntü Düzeyi Kusur Tespiti (1. Kişi — Mustafa)
> ImageNet ön eğitimli ResNet-18'in 512 boyutlu özet vektörü ile normal belleğe 1-NN Öklid uzaklığı, belirgin yapısal kusurları normallerden yüksek AUROC (> 0,90) ile ayıracaktır. Eşik geliştirme normallerinin 99. yüzdeliğinde tutulduğu için kontrolde yanlış alarm oranı %5'in altında kalacak, ancak küçük yerel kusurların bir kısmı global ortalama havuzlamada kaybolacağından recall %100'ün belirgin biçimde altında olacaktır.

### Adım 3–4 — Piksel Düzeyi Kusur Tespiti ve Ölçüm (2. Kişi — Fatih & 3. Kişi — Gökçe)
> `layer2` ve `layer3` yama özelliklerinin birleşimi hem yerel doku hem anlamsal bağlam taşıdığı için kusurlu bölgelerde yüksek piksel AUROC (> 0,95) üretecektir. Bununla birlikte `σ = 4` Gauss yumuşatma ve 28×28 ızgaradan 224×224'e büyütme kusur sınırlarını genişleteceğinden tahmin edilen alan gerçek maskeden büyük olacak, dolayısıyla IoU ve Dice değerleri piksel AUROC'a kıyasla belirgin biçimde daha düşük kalacaktır.

### Adım 5 — Kusur Türüne Göre Recall (3. Kişi — Gökçe)
> Fındığın dış yapısını belirgin biçimde bozan `crack` ve `hole` türlerinde görüntü düzeyi recall yüksek çıkacaktır. Buna karşın fındık kabuğu üzerinde küçük yerel renk/baskı farkı oluşturan `print` veya ince `cut` kusurları global özet vektörde zayıf sinyal vereceği için en çok kaçan türler arasında yer alacaktır.

---

## Tek Değişkenli Deneyler

### Deney D2 — Katman Seçimi (`layer1`, `layer2`, `layer3`, referans `layer2+layer3`) — Fatih
> Yalnızca erken (`layer1`) veya yalnızca derin (`layer3`) katman kullanmak yerine orta ve derin yama özelliklerini birleştiren `layer2+layer3`, doku ve anlamsal bilgiyi birlikte taşıdığı için `layer2` ve `layer3` tekil ayarlarından daha yüksek piksel AUROC verecektir. `layer3`'ün 14×14 kaba ızgarası küçük kusurların sınırlarını bulanıklaştıracağı için en düşük piksel AUROC `layer3`'te, yüksek uzamsal çözünürlüğe (56×56) sahip `layer1`'de ise ince yüzey kusurlarında beklenenden güçlü fakat daha yüksek hesaplama maliyetli bir sonuç gözlenecektir.

### Deney D3 — Komşu Sayısı (`k = 1, 5, 20`) — Mustafa *(orijinal `README_proje.md` tahmini)*
> `k=1` ile `k=5` arasında görüntü AUROC farkı küçük kalacak (≤ 0,01). `k=20`'de uzak normal komşular ortalamaya girdiği için AUROC biraz düşecek; en iyi sonucu `k=1` ya da `k=5` verecektir.

### Deney D4 — Bellek Boyutu (`%10, %50, %100`) — Gökçe
> Normal yama belleğinde tekrarlı dokular fazla olduğu için belleği rastgele %10'a düşürmek sorgu süresini belirgin biçimde (yaklaşık bir mertebe) azaltırken piksel AUROC'ta yalnızca küçük bir düşüşe (< 0,01) yol açacaktır. Bellek oranı %100'e çıktıkça piksel AUROC hafifçe artıp doyuma ulaşacak, ancak görüntü başına sorgu süresi bellek boyutuyla yaklaşık doğrusal olarak yükselecektir.

---

## Hata İncelemesi — Sonraki Kontrol (Ortak Kural 6)

### Yama Haritası Maksimumu ile Görüntü Skoru (`max(pixel_map)`, eşik geliştirme %99)
> Görüntü düzeyinde kaçan `print/003.png` ve `print/013.png` örnekleri piksel ısı haritasında belirgin tepe değerleri ürettiği için, görüntü skorunu 512-d global ortalama yerine piksel anomali haritasının maksimumundan (`max(map)`) almak her iki kaçan `print` örneğini yakalayacak ve `print` recall'ı ile genel görüntü AUROC/recall'ını belirgin biçimde artıracaktır. Eşik yine yalnızca geliştirme kümesindeki normallerin 99. yüzdeliğinden sabitlendiği için kontrol yanlış alarm oranı düşük (%5'in altında) kalmaya devam edecektir.
