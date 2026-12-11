# Kaggle'da çalıştırma (Internet KAPALI)

Kod CIFAR-10'u indirmez. Kaggle'a eklediğin veri setini `/kaggle/input` altında kendisi bulur.
Ek paket kurulumu da gerekmez: Kaggle'ın GPU imajında torch, torchvision, numpy, pandas,
scikit-learn, matplotlib, psutil ve Pillow zaten yüklü. `pynvml` yoksa GPU gücü
`nvidia-smi` ile ölçülür (`environment.json` → `energy_method`).

## 1. Notebook ayarları
- Sağ panel → **Session options → Accelerator: GPU T4 x1** (ya da P100).
- **Internet: Off** kalabilir.

## 2. İki girdi ekle (sağ panel → Add Input)
1. **CIFAR-10 veri seti.** Aramaya `CIFAR-10 Python` yaz. İçinde `cifar-10-batches-py`
   klasörü (`data_batch_1` … `data_batch_5`, `test_batch`) olan bir veri setini seç.
   Bu, resmî sitedeki "python version" ile aynı dosyalardır.
   Kod şu biçimleri de tanır:
   - `cifar-10-python.tar.gz` arşivi
   - `train/` ve `test/` klasörleri, her birinde 10 sınıf klasörü ve 32×32 PNG
     (ilk çalıştırmada PNG'ler okunur, ~1-2 dk, sonra önbellekten gelir).
   Kaggle yarışmasındaki "cifar-10" (.7z dosyaları) **uygun değil**. Onun test seti etiketsizdir.
2. **Bu zip.** Add Input → Upload → `benchmark_v3.zip` (Dataset olarak yükle).

## 3. Hücreler (sırayla)

Hücre 1 – kodu çalışma klasörüne kopyala:
```
!cp -r $(dirname $(find /kaggle/input -name dl_benchmark.py | head -1)) /kaggle/working/benchmark_v3
%cd /kaggle/working/benchmark_v3
!nvidia-smi
```

Hücre 2 – duman testi (1-2 dk). Çıktıda `CIFAR-10 (python batches) found: ...` ve
`train 50000 images, test 10000 images, 10 classes` satırlarını gör:
```
!python dl_benchmark.py --quick
!rm -f results_quick.csv
```
Veri seti bulunamazsa yolu kendin ver: `!python dl_benchmark.py --quick --data /kaggle/input/<veri-seti-adı>`

Hücre 3 – tam koşum (5 seed × 4 veri oranı × 4 model; T4'te yaklaşık 40-60 dk):
```
!python dl_benchmark.py
```
(`--data` kullandıysan buraya da ekle.)

Hücre 4 – analiz ve paketleme:
```
!python analyze.py results_v3.csv --out analysis_v3
!zip -qr /kaggle/working/sonuclar_v3.zip results_v3.csv environment.json models.json analysis_v3
```

Hücre 5 – indir: sağ paneldeki **Output** (`/kaggle/working`) altında `sonuclar_v3.zip`.

## Notlar
- Koşum yarıda kesilirse Hücre 3'ü tekrar çalıştır. Biten konfigürasyonlar atlanır.
- Tarayıcıyı kapatınca oturum kapanabilir. Uzun koşum için **Save Version → Save & Run All (Commit)**
  kullanabilirsin. Çıktılar o sürümün Output sekmesinde olur.
- Teslimde `results_v3.csv`, `environment.json` ve `models.json` dosyalarını da koda ekle.
