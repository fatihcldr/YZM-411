# YZM 411 — Üretimde Kusur Kontrolü: Yalnız Normal Örneklerle (Grup 8)

MVTec AD (`hazelnut`) veri seti üzerinde yalnızca normal (kusursuz) örnekler kullanarak görüntü ve piksel düzeyinde anomali/kusur tespiti projesi.

---

## Teslim Dosyaları Dizini

| Teslim Öğesi | Dosya |
|---|---|
| **Çalışan Ana Defter (tüm çıktılar ve grafikler gömülü)** | [`proje_defteri.ipynb`](proje_defteri.ipynb) |
| **Birleşik Sonuç Tablosu (Ortak Kural 7)** | [`SONUC_TABLOSU.md`](SONUC_TABLOSU.md) |
| **Ön Tahminler (Ortak Kural 2 — ayrı commit)** | [`TAHMINLER.md`](TAHMINLER.md) |
| **Veri Kaynağı, Lisanslar ve Görüntü Kimlik Listesi (Ortak Kural 5)** | [`VERI_VE_LISANS.md`](VERI_VE_LISANS.md) & [`results/split_manifest.csv`](results/split_manifest.csv) |
| **Ortak Çalışma Kayıtları (Ortak Kural 3)** | [`results/full_run_log.csv`](results/full_run_log.csv) |
| **Bireysel Üye Notları (yarım sayfa)** | [`bireysel_notlar/mustafa.md`](bireysel_notlar/mustafa.md), [`bireysel_notlar/fatih.md`](bireysel_notlar/fatih.md), [`bireysel_notlar/gokce.md`](bireysel_notlar/gokce.md) |
| **Yapay Zekâ Kullanım Beyanı** | [`YAPAY_ZEKA_BEYANI.md`](YAPAY_ZEKA_BEYANI.md) |
| **1. Kişi Proje Detay Notları** | [`README_proje.md`](README_proje.md) |

---

## Proje Klasör Yapısı

```text
├── proje_defteri.ipynb  # Çalıştırılmış ana Jupyter defteri (tüm adımlar, deneyler, hata analizi)
├── SONUC_TABLOSU.md     # Birleşik 7 sütunlu sonuç tablosu ve hata incelemesi
├── TAHMINLER.md         # Deneyler öncesi ikişer cümlelik tahminler
├── VERI_VE_LISANS.md    # Veri indirme adımı, lisanslar ve kaynaklar
├── YAPAY_ZEKA_BEYANI.md # Yapay zekâ kullanım beyanı
├── bireysel_notlar/     # Her üyenin yarım sayfalık bireysel notu
├── src/                 # Ana kaynak kodlar (data.py, image_level.py, pixel_level.py, evaluate.py)
├── experiments/         # Tek değişkenli deney betikleri (d2_layers.py, d3_knn.py, d4_memory.py)
├── results/             # CSV tabloları, split_manifest.csv, full_run_log.csv, figures/*.png
├── tests/               # Birim ve entegrasyon testleri (22 test)
├── data/                # MVTec AD hazelnut veri seti (Git'e eklenmez, .gitignore'dadır)
├── requirements.txt
└── .gitignore
```

> **Not:** `data/`, `.venv/`, model ağırlıkları (`*.pth`, `*.pt`, vb.) ve büyük sayısal çıktı dosyaları (`*.npy`, `*.npz`) `.gitignore` ile hariç tutulmuştur; depoya yüklenmez.

---

## Ekip Çalışma ve GitHub'a Yükleme Rehberi

Herkes kendi çalışmasını `main` branch'inden açtığı **kendi isimli branch'ine** yükler. Tüm ekip üyeleri kodlarını yükledikten sonra branch'ler `main` üzerinde birleştirilir.

### 1. Repoyu Bilgisayarına Klonla

```bash
git clone https://github.com/fatihcldr/YZM-411.git
cd YZM-411
```

*(Eğer repoyu daha önce klonladıysan güncel `main` sürümünü çek:)*

```bash
git checkout main
git pull origin main
```

### 2. Kendi Branch'ini Oluştur

`main` branch'ine doğrudan push yapma. Kendi adınla yeni bir branch aç (örnek: `Ahmet`, `Ayse`):

```bash
git checkout -b <Adin>
```

Örnek:
```bash
git checkout -b Ahmet
```

### 3. Kendi Dosyalarını Proje Klasörüne Ekle

- Kendi sorumluluğundaki kodları ilgili klasörlere (`src/`, `experiments/`, `tests/`, `results/`) yerleştir.
- Diğer ekip arkadaşlarının dosyalarına dokunma.
- Veri setini `data/hazelnut/` altına koyabilirsin; `.gitignore` sayesinde Git'e eklenmeyecektir.

### 4. Değişiklikleri Kontrol Et

Commit atmadan önce hangi dosyaların gideceğini mutlaka kontrol et (`data/`, `.venv/`, `*.npy` veya model dosyaları listede **görünmemelidir**):

```bash
git status
```

### 5. Dosyaları Ekle ve Commit At

```bash
git add .
git commit -m "Kendi modül ve deney dosyaları eklendi"
```

### 6. Kendi Branch'ini GitHub'a Pushla

```bash
git push -u origin <Adin>
```

Örnek:
```bash
git push -u origin Ahmet
```

Sonradan aynı branch üzerinde güncelleme yaparsan:

```bash
git status
git add .
git commit -m "Yapılan güncellemenin kısa açıklaması"
git push
```

---

## Branch'leri `main` Üzerinde Birleştirme

Tüm ekip üyeleri kendi branch'lerini pushladıktan sonra GitHub üzerinden **Pull Request (PR)** açarak veya yerelden `merge` ile tüm branch'ler `main` altında birleştirilir:

```bash
git checkout main
git pull origin main
git merge origin/Fatih
git merge origin/<EkipUyesi1>
git merge origin/<EkipUyesi2>
git push origin main
```

---

## Ortam Kurulumu ve Çalıştırma

### 1. Veri Seti Konumu

MVTec AD `hazelnut` veri setini proje kökünde `data/hazelnut/` klasörüne yerleştirin:

```text
data/hazelnut/
├── train/good/
├── test/
└── ground_truth/
```

### 2. Sanal Ortam ve Bağımlılıklar

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **CPU-only ortam için:** `requirements.txt` içindeki `--extra-index-url` satırını ve `+cu130` ekini kaldırarak kurulum yapabilirsiniz. Kodlar GPU bulunmazsa otomatik olarak CPU üzerinde çalışır.

### 3. Kodları ve Deneyleri Çalıştırma

`results/` ve `results/figures/` klasörleri mevcut değilse otomatik olarak oluşturulur. Tüm komutlar proje kökünden çalıştırılır:

```powershell
# 0) Veri ayrımını doğrula (bellek=312, gelistirme=79, kontrol=110)
.venv\Scripts\python.exe -m src.data

# 1) Görüntü düzeyi anomali tespiti (results/scores.csv, image_threshold.txt, image_metrics.csv)
.venv\Scripts\python.exe -m src.image_level

# 2) Piksel düzeyi anomali tespiti (results/maps.npy, map_paths.csv, pixel_threshold.txt ve örnek görseller)
.venv\Scripts\python.exe -m src.pixel_level
# CPU modunda çalıştırmak için:
.venv\Scripts\python.exe -m src.pixel_level --cpu

# 3) Değerlendirme: IoU, Dice, piksel AUROC, tür bazında recall ve kaçan örnekler
.venv\Scripts\python.exe -m src.evaluate

# Deney D2: ResNet-18 katman seçimi (results/d2_layers.csv ve results/figures/d2_layers.png)
.venv\Scripts\python.exe -m experiments.d2_layers

# Deney D3: k-NN komşu sayısı k=1,5,20 (results/d3_knn.csv)
.venv\Scripts\python.exe -m experiments.d3_knn

# Deney D4: Yama belleği boyutu %10/%50/%100 (results/d4_memory.csv ve results/figures/d4_memory.png)
.venv\Scripts\python.exe -m experiments.d4_memory
```

> **Not:** Proje detayları, deney ön tahminleri ve sonuç tabloları için ayrıca `README_proje.md` dosyasına bakabilirsiniz.

### 4. Testleri Çalıştırma

```powershell
.venv\Scripts\python.exe -m pytest tests/ -v
```

*(Testler gerçek `results/` klasörünü değiştirmez; geçici dizinler üzerinde doğrulama yapar.)*
