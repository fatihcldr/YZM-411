# YZM 411 — Üretimde Kusur Kontrolü: Yalnız Normal Örneklerle (Grup 8)

MVTec AD veri setinin **`hazelnut`** (fındık) kategorisinde, eğitim aşamasında yalnızca sağlam (kusursuz) örnekler kullanarak görüntü düzeyinde (*parça kusurlu mu?*) ve piksel düzeyinde (*kusur nerede, kaç piksel?*) anomali tespiti gerçekleştiren proje.

## Proje Ne Yapıyor?

- Eğitim klasöründeki 391 sağlam görüntü sabit tohumla (`SEED = 42`) **312 bellek (%80)** ve **79 geliştirme (%20)** olarak ikiye ayrılır; test klasöründeki **110 görüntü** (`40 sağlam + 70 kusurlu`) yalnızca ölçüm için kullanılır.
- Model eğitimi yapılmadan, ImageNet ön eğitimli **ResNet-18** özellik çıkarıcı olarak çalıştırılır (`model.eval()`, `torch.no_grad()`).
- Eşik değerleri kontrol kümesine bakılmadan yalnızca geliştirme normallerinden belirlenip sabit tutulur (görüntü düzeyi %99 = `10,43`; piksel düzeyi %99,5 = `3,3588`).
- **Temel sistem sonuçları:** Görüntü AUROC **`0,959`**, Recall **`0,771`** (`54/70`), Yanlış Alarm **`0,025`** (`1/40`); Piksel AUROC **`0,982`**, IoU **`0,324`**, Dice **`0,466`**.
- **Hata analizi sonrası kontrol:** Global vektörde kaçan küçük baskı (`print`) kusurları için görüntü skoru yama ısı haritasının maksimumu (`max(pixel_map)`, geliştirme %99 eşiği `4,0272`) alındığında yanlış alarm oranı artmadan (`%2,5`) görüntü AUROC **`0,998`**'e, genel recall **`%95,7`**'ye (`67/70`) ve `print` recall'ı **`%100`**'e (`17/17`) yükselmiştir.

## Mimari ve Yöntem Tercihleri

- **Neden eğitimsiz ResNet-18 (`IMAGENET1K_V1`) + k-NN / Yama Belleği (PatchCore yaklaşımı)?**  
  Üretim hatlarında etiketli kusur örneği azdır ve kusur tipleri önceden öngörülemez. Denetimli sınıflandırıcı eğitmek yerine normal örneklerin özellik uzayındaki dağılımına Öklid uzaklığı ölçen bellek tabanlı yaklaşım tercih edildi; ResNet-18 hafif yapısı ve güçlü doku temsiliyle ek eğitim gerektirmeden hızlı çıkarım sağladı.
- **Neden piksel düzeyinde `layer2 + layer3` (`384×28×28`) birleşimi?**  
  D2 katman deneyinde `layer1` (`56×56`) dört kat fazla bellek yaması (`978.432`) ve ~2,5 kat daha uzun süre (`48,9 s` vs `19,8 s`) gerektirirken yalnızca `0,0007` AUROC avantajı sundu (`0,9826` vs `0,9819`). Tek başına `layer3` (`14×14`) ise düşük çözünürlük nedeniyle küçük kusurları bulanıklaştırdı (`0,9744`). İnce yüzey dokusu (`layer2`) ile anlamsal bağlamı (`layer3`) dengeli maliyetle birleştirdiği için `layer2+layer3` tercih edildi.
- **Neden `CenterCrop` yerine doğrudan `224×224` boyutlandırma?**  
  Standart merkez kırpma fındık kenarlarındaki kusurları kesebileceği ve gerçek kusur maskeleriyle (`NEAREST`, `224×224`) piksel hizasını bozabileceği için doğrudan boyutlandırma tercih edildi.
- **Neden hata analizi sonrası `max(pixel_map)`?**  
  512 boyutlu global ortalama havuzlama küçük yüzey kusurlarını (`print/003`, `print/013`) sağlam bölgelerin ortalaması içinde bastırırken, yama tabanlı anomali haritası yerel tepe skorunu koruduğu için sonraki kontrolde yüksek kazanç sağladı.

## Ekip ve Görev Dağılımı

| Üye | Sorumluluk ve Yapılan Çalışmalar | İlgili Dosyalar |
|---|---|---|
| **Mustafa Necati Ölmez (1. Kişi)** | Ortak veri ayrımı ve ön işleme hattı (`SEED = 42`), ResNet-18 512-d + 1-NN görüntü düzeyi kusur tespiti, komşu sayısı (`k = 1, 5, 20`) tek değişkenli **D3** deneyi. | `src/data.py`, `src/image_level.py`, `experiments/d3_knn.py` |
| **Fatih (2. Kişi)** | ResNet-18 `layer2+layer3` yama belleği ile piksel düzeyi anomali haritası üretimi, katman seçimi (`layer1/2/3`, `layer2+layer3`) **D2** deneyi, `max(pixel_map)` sonraki kontrolü, testler ve birleşik proje defteri. | `src/pixel_level.py`, `experiments/d2_layers.py`, `tests/`, `Grup8_Uretimde_Kusur_Kontrolu.ipynb` |
| **Gökçe Aktaş (3. Kişi)** | Piksel ölçütleri (IoU, Dice, piksel AUROC, alan farkı medyanı), kusur türüne göre recall, kaçan `print` örnekleri hata incelemesi ve bellek boyutu (`%10, %50, %100`) **D4** deneyi. | `src/evaluate.py`, `experiments/d4_memory.py` |

## Veri Setine Erişim

Lisans (**CC BY-NC-SA 4.0**) ve teslim kuralları gereği **veri seti görüntüleri bu depoda yer almamaktadır** (`data/`, arşivler ve büyük çıktı dosyaları `.gitignore` ile hariç tutulmuştur). Depoda yalnızca kullanılan 501 görüntünün kimlik listesi ([`results/split_manifest.csv`](results/split_manifest.csv)) ve lisans/kaynak notu ([`VERI_VE_LISANS.md`](VERI_VE_LISANS.md)) bulunur.

Veri setini yerel ortamda çalıştırmak için:
1. Resmî **MVTec AD** sayfasından **`hazelnut`** arşivini indirin: <https://www.mvtec.com/company/research/datasets/mvtec-ad>
2. Arşivi proje kökünde `data/hazelnut/` (`train/good/`, `test/`, `ground_truth/`) yapısında çıkarın.

## Teslim Dosyaları

| Öğe | Dosya |
|---|---|
| Sunum (12 slayt) | [`Grup8_Uretimde_Kusur_Kontrolu_Sunum.pptx`](Grup8_Uretimde_Kusur_Kontrolu_Sunum.pptx) |
| Çalıştırılmış Proje Defteri | [`Grup8_Uretimde_Kusur_Kontrolu.ipynb`](Grup8_Uretimde_Kusur_Kontrolu.ipynb) |
| Birleşik Sonuç Tablosu | [`SONUC_TABLOSU.md`](SONUC_TABLOSU.md) |
| Deney Öncesi Tahminler | [`TAHMINLER.md`](TAHMINLER.md) |
| Veri Kaynağı ve Lisans Notu | [`VERI_VE_LISANS.md`](VERI_VE_LISANS.md) & [`results/split_manifest.csv`](results/split_manifest.csv) |

## Hızlı Kurulum ve Çalıştırma

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m src.data
.venv\Scripts\python.exe -m src.image_level
.venv\Scripts\python.exe -m src.pixel_level
.venv\Scripts\python.exe -m src.evaluate
.venv\Scripts\python.exe -m pytest tests/ -v
```
