# dl_benchmark v3 – Değişiklikler (11 Aralık 2026)

## Ölçüm (dl_benchmark.py)
- **RAM:** Tüm sürecin tepe RSS'i (CIFAR-10 dizileri bellekte olduğu için her modelde ~2,4 GB) korunuyor. Buna ek olarak her aşamanın hemen öncesine göre tepe artışı kaydediliyor: `train_ram_delta_mb`, `inf_ram_delta_mb`.
- **Tahmin enerjisi:** Ölçüm penceresi artık en az `INF_MIN_SECONDS = 2` saniye (ve en az 5 geçiş). Kısa pencere yüzünden MLP'de std ortalamanın ~%30'uydu. Kaç geçiş yapıldığı `inf_passes` sütununda.
- **Güç ve kullanım:** `train_power_w`, `inf_power_w` (= E / T), ortalama GPU kullanımı (`*_gpu_util`, NVML) ve süreç CPU kullanımı (`*_cpu_util`, tüm çekirdeklere göre %).
- **Boşta güç:** Warm-up sonrası 10 sn boşta GPU gücü ölçülüyor (`environment.json` → `idle_gpu_power_w`). Boşta tüketimin üstündeki enerji: `train_energy_above_idle_j`, `inf_energy_above_idle_j`.
- **Teorik bellek:** `models.json` ve her satırda `theory_train_vram_mb`, `theory_inf_vram_mb` (float32):
  - Eğitim: 4·P (ağırlık + gradyan + Adam m + v) + saklanan aktivasyonlar × 128
  - Tahmin: P + en büyük katman girdi/çıktısı × 1000
  - cuDNN çalışma alanı ve allocator fazlası dahil değil, bu yüzden ölçülen değer genelde biraz daha yüksek çıkar. Raporda bu fark tartışılabilir.
- **Ortam bilgisi:** `environment.json` artık CPU modelini (/proc/cpuinfo), fiziksel/mantıksal çekirdek sayısını, NVIDIA sürücüsünü, cuDNN, numpy, scikit-learn, pandas, psutil sürümlerini, seed ve veri oranlarını ve enerji kapsamını ("yalnızca GPU kartı") yazıyor.
- Tahmin enerjisinin yöntemi ayrı kaydediliyor (`inf_energy_method`).
- Yeni sütunlar olduğu için çıktı dosyası `results_v3.csv`.

## Analiz (analyze.py)
- Yeni tablo `tables/table_resources.{md,tex}`: tepe RSS, RSS artışı, ortalama güç, GPU kullanımı, ölçülen/teorik VRAM.
- Yeni grafikler: `fig_vram_theory` (ölçülen ve teorik VRAM), `fig_ram` (veri boyutuna göre RAM), `fig_power_util` (ortalama güç ve GPU kullanımı, boşta güç çizgisiyle).
- Hata düzeltmesi: v1 ve v2/v3 CSV'leri birlikte verildiğinde ölçülen VRAM'in üstüne tahmin yazılıyordu. Artık tahmin yalnızca eski satırlara uygulanıyor.
- Tablo başlığındaki "5 seeds" sabit değildi, artık gerçek seed sayısından geliyor.

## İnternetsiz Kaggle desteği
- CIFAR-10 artık indirilmiyor. `/kaggle/input`, `./data` ve `.` altında aranıyor (ya da `--data <klasör>`):
  `cifar-10-batches-py` (pickle), `cifar-10-python.tar.gz` veya `train/`+`test/` PNG sınıf klasörleri.
  Hiçbiri yoksa son çare olarak torchvision ile indirmeyi dener.
- `pynvml` kurulu değilse GPU gücü ve kullanımı arka planda `nvidia-smi -lms 100` ile örnekleniyor.
- `tabulate` yoksa Markdown tabloları basit bir yazıcıyla üretiliyor. pip kurulumu gerekmiyor.

## Klasörler
- `analysis_v1_eski/`: İlk koşumdan (results.csv) üretilmiş eski analiz. VRAM tahmini, warm-up yok. Raporda v3 sonuçlarını kullan.

## Raporda belirtilmesi gerekenler
- Enerji yalnızca GPU kartı için ölçüldü (NVML). CPU/DRAM enerjisi ölçülmedi (Kaggle'da RAPL erişimi yok).
- Süreler veri GPU'ya önceden yüklenmiş halde ölçüldü (host→device aktarımı dahil değil).
- Test seti dengeli olduğu için macro recall = accuracy.
# dl_benchmark v2 – Değişiklikler

## 1) VRAM düzeltmesi
- Eğitim sırasında GPU'da yalnızca eğitim alt kümesi (X, y) var. Test seti artık eğitimden sonra GPU'ya taşınıyor.
- Tahminden önce `X, y`, optimizer (Adam durumları) ve gradyanlar siliniyor, ardından `empty_cache()` çağrılıyor.
- Yeni sütunlar (eski sütunlar aynen duruyor):
  - `train_data_vram_mb`, `test_data_vram_mb`: GPU'daki verinin boyutu
  - `train_vram_model_mb` = eğitim tepe VRAM − başlangıç − veri (ağırlık + gradyan + Adam + aktivasyon)
  - `inf_vram_model_mb` = tahmin tepe VRAM − başlangıç − test verisi (ağırlık + 1000'lik batch aktivasyonu)
- Yeni çıktı dosyası `results_v2.csv` (eski `results.csv` ile sütunlar farklı olduğu için ayrı tutuluyor).

## 3) FLOPs
- `count_macs()`: Conv2d ve Linear katmanlarına forward hook takarak örnek başına MAC sayıyor (ek kütüphane yok). FLOPs = 2 × MAC, eğitim ≈ 3 × ileri yön.
- Her satıra `macs_per_sample`, `flops_per_sample` yazılıyor; ayrıca `models.json` oluşturuluyor.

| Model | Parametre | İleri GFLOPs/görüntü |
|---|---|---|
| MLP | 3,68 M | 0,0074 |
| Small CNN | 0,55 M | 0,0123 |
| Medium CNN | 1,42 M | 0,0811 |
| Deep CNN | 5,74 M | 0,4209 |

## 4) analyze.py
`python analyze.py results.csv` (ya da `results_v2.csv --out analysis_v2`)
- `tables/`: ortalama ± std (CSV, Markdown, LaTeX/booktabs), model tablosu, ölçeklenme uyumu (doğrusal R², log-log üs), warm-up kontrolü
- `figures/` (PDF + 300 dpi PNG, IEEE tek sütun 3,5"): ölçeklenme (süre/enerji/VRAM/F1), ham ve model-yalnız VRAM, tahmin maliyeti, parametre ve FLOPs'a karşı süre, teorik FLOP'a karşı ölçülen süre, F1–enerji trade-off (Pareto cephesiyle)
- Eski CSV'de FLOPs sütunu yoksa kendisi hesaplar. Model-yalnız VRAM'i eski kayıtlardan **tahmin eder** (`tables/vram_note.txt` formülü açıklar).

## 5) Warm-up
Ölçümden önce her model 20 gerçek eğitim adımı (ileri + geri + Adam) ve 3 tahmin batch'i çalıştırıyor. Eski kodda bulunan ve CPU'da çöken `torch.cuda.synchronize()` satırı da düzeltildi.

## Ne yeniden çalıştırılmalı?
Sadece doğrudan ölçülmüş VRAM için Kaggle'da tekrar koşum gerekiyor: `python dl_benchmark.py` → `results_v2.csv`, sonra `python analyze.py results_v2.csv --out analysis_v2`.
Süre, enerji, F1 ve FLOPs bulguları mevcut `results.csv` ile zaten üretildi (`analysis/`).
