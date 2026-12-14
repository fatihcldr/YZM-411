# Yapay Zekâ Kullanım Beyanı

Bu belge, proje kapsamında üretici yapay zekâ araçlarının hangi amaçla kullanıldığını, hangi dosya/hücreleri etkilediğini ve elde edilen çıktıların nasıl doğrulandığını şeffaf biçimde açıklar.

---

## Kullanılan Araçlar ve Kapsam

| Araç Adı | Kullanım Amacı | Etkilediği Dosya / Hücreler | Doğrulama Yöntemi |
|---|---|---|---|
| Google Antigravity (Gemini) | Piksel düzeyi yama belleği modülünün (`src/pixel_level.py`), D2 katman deneyinin (`experiments/d2_layers.py`) ve birim/entegrasyon testlerinin geliştirilmesi; 3 ekip üyesinin branch'lerinin `main` üzerinde birleştirilmesi, çalıştırılabilir Jupyter defterinin (`proje_defteri.ipynb`) ve teslim dokümanlarının düzenlenmesi. | `src/pixel_level.py`, `experiments/d2_layers.py`, `tests/test_pixel_level.py`, `tests/test_d2_layers.py`, `tests/test_integration.py`, `proje_defteri.ipynb`, `README.md`, `TAHMINLER.md`, `SONUC_TABLOSU.md`, `VERI_VE_LISANS.md`, `requirements.txt` | 22 birim ve entegrasyon testi (`pytest tests/ -v`) çalıştırılarak tensör boyutları, veri ayrımı eşleşmesi (`SEED=42`), k-NN Öklid uzaklıkları ve ROC-AUC hesaplamaları doğrulandı. Tüm modüller ve D2/D3/D4 deneyleri gerçek MVTec AD `hazelnut` veri seti üzerinde GPU'da baştan sona çalıştırılıp üretilen CSV/PNG çıktıları ve defter hücre çıktıları birebir kontrol edildi. |

---

## Ekip Üyelerine Göre Özet Not

- **Fatih (2. Kişi — Piksel düzeyi, D2, depo birleştirme ve defter):** Yukarıdaki tabloda belirtildiği şekilde geliştirme, test, birleştirme ve dokümantasyon aşamalarında Google Antigravity (Gemini) desteğinden yararlanılmış; tüm kodlar yerel ortamda çalıştırılarak ve 22 otomatik testten geçirilerek doğrulanmıştır.
- **Mustafa (1. Kişi — Veri ayrımı, görüntü düzeyi, D3):** *(Kendi yapay zekâ kullanım durumunu sunumdan önce teyit/güncelleyiniz; kullanılmadıysa "Üretici yapay zekâ kullanmadım" yazınız.)*
- **Gökçe (3. Kişi — Ölçüm, tür bazında recall, kaçan örnekler, D4):** *(Kendi yapay zekâ kullanım durumunu sunumdan önce teyit/güncelleyiniz; kullanılmadıysa "Üretici yapay zekâ kullanmadım" yazınız.)*
