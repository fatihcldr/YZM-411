# YZM 411 — Üretimde Kusur Kontrolü: Yalnız Normal Örneklerle

MVTec AD (`hazelnut`) veri seti üzerinde yalnızca normal (kusursuz) örnekler kullanarak görüntü ve piksel düzeyinde anomali/kusur tespiti projesi.

---

## Proje Klasör Yapısı

```text
├── src/            # Ana kaynak kodlar (veri yükleme, görüntü/piksel düzeyi tespit, değerlendirme)
├── experiments/    # Deney betikleri
├── results/        # Küçük çıktılar (CSV tabloları, eşik değerleri, results/figures/*.png)
├── tests/          # Birim ve entegrasyon testleri
├── data/           # MVTec AD hazelnut veri seti (Git'e eklenmez, .gitignore'dadır)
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
