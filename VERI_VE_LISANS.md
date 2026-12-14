# Veri Kaynağı, Lisanslar ve Görüntü Kimlik Listesi (Ortak Kural 5)

Bu belge projede kullanılan veri setini, hazır modeli, referans yöntemleri, lisans koşullarını ve kullanılan görüntü kimlik listesini özetler. **Veri görüntüleri depoya yüklenmez** (`.gitignore` ile hariç tutulmuştur).

---

## 1. Veri Seti ve İndirme Adımı

- **Veri Seti:** MVTec Anomaly Detection Dataset (**MVTec AD**) — Kategori: **`hazelnut`**
- **Kaynak:** Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019.
- **Resmî İndirme Adresi:** <https://www.mvtec.com/company/research/datasets/mvtec-ad>
- **Lisans:** **CC BY-NC-SA 4.0** (Atıf — GayriTicari — AynıLisanslaPaylaş 4.0 Uluslararası). Görüntüler herkese açık GitHub deposuna yüklenmez; yalnızca indirme adımı ve kullanılan görüntü kimlik listesi paylaşılır.

### Yerel Kurulum Adımı
1. Yukarıdaki adresten `hazelnut.tar.xz` arşivini indirin.
2. Arşivi proje kökünde `data/hazelnut/` klasörüne çıkarın:
   ```text
   data/hazelnut/
   ├── train/good/*.png                           (391 normal görüntü)
   ├── test/{good,crack,cut,hole,print}/*.png     (110 kontrol görüntüsü: 40 good + 70 kusurlu)
   └── ground_truth/{crack,cut,hole,print}/*_mask.png  (70 ikili kusur maskesi)
   ```
3. Veri başka bir klasördeyse `MVTEC_ROOT` ortam değişkenini ayarlayın veya `--data` / `--data-root` parametresini verin.

---

## 2. Kullanılan Görüntü Kimlik Listesi ve Veri Ayrımı

- **Sabit Tohum:** `SEED = 42` (`src/data.py` > `split()`, `random.Random(42)`).
- **Bellek Kümesi (%80, aşağı yuvarlanır):** `312` normal görüntü (`train/good` içinden) — yalnızca normal bellek oluşturmak için kullanılır.
- **Geliştirme Kümesi (%20):** `79` normal görüntü (`train/good` içinden) — yalnızca görüntü (%99) ve piksel (%99,5) eşiklerini belirlemek için kullanılır.
- **Kontrol Kümesi:** `110` görüntü (`40 good`, `18 crack`, `17 cut`, `18 hole`, `17 print`) — yalnızca son ölçüm için kullanılır; eşik veya ayar seçimi için kesinlikle kullanılmaz.

Kullanılan tüm **501 görüntünün** (`312 bellek + 79 geliştirme + 110 kontrol`) tam kimlik ve ayrım listesi depoda [results/split_manifest.csv](results/split_manifest.csv) dosyasında yer almaktadır.

---

## 3. Hazır Model, Ağırlık Sürümü ve Lisans

| Bileşen | Kimlik / Sürüm | Lisans / Kullanım Koşulu |
|---|---|---|
| Gövde Modeli | `torchvision.models.resnet18` (He vd., CVPR 2016) | `torchvision` kodu: **BSD-3-Clause** |
| Ön Eğitimli Ağırlıklar | `ResNet18_Weights.IMAGENET1K_V1` | ImageNet üzerinde eğitilmiştir; ticari olmayan araştırma/eğitim kullanım koşullarına tabidir. |
| Model Eğitimi | **Eğitim yapılmaz** (`model.eval()`, `torch.no_grad()`, `requires_grad=False`) | Yalnızca hazır özellik çıkarıcı olarak kullanılır. |

---

## 4. Yöntem Kaynakları

- **Görüntü düzeyi k-NN uzaklığı:** Bergman, L., Cohen, N., & Hoshen, Y. (2020). *Deep Nearest Neighbor Anomaly Detection*.
- **Yama belleği ile piksel düzeyi anomali tespiti:** Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., & Gehler, P. (2022). *Towards Total Recall in Industrial Anomaly Detection (PatchCore)*, CVPR 2022.

> **Not:** Makalelerde veya model sayfalarında bildirilen sayılar kendi sonucumuz olarak kullanılmamıştır; projedeki tüm ölçütler kendi yerel donanımımızda çalıştırılarak elde edilmiştir.
