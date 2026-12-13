# cifar10-verimlilik-analizi

BYM303 Algoritma Analizi dersi kapsamında hazırladığımız proje. CIFAR-10 veri seti üzerinde bir MLP ve üç farklı derinlikte CNN modelini eğitim/çıkarım süresi, bellek kullanımı, enerji tüketimi ve sınıflandırma başarımı açısından karşılaştırıyoruz. Her model dört farklı veri boyutunda ve beş farklı tohumla çalıştırıldı (toplam 80 koşu).

## İçerik

- `dl_benchmark.py`: Modelleri eğitip ölçümleri yapan ana kod
- `analyze.py`: Sonuçlardan tabloları ve grafikleri üretir
- `makale_sekilleri.py`: Rapordaki şekilleri üretir
- `results_v3.csv`: Tüm koşuların ham sonuçları
- `environment.json`, `models.json`: Donanım/yazılım bilgileri ve model boyutları
- `analysis_v3/`, `makale_sekilleri/`: Üretilen tablo ve grafikler
- `KAGGLE_CALISTIRMA.md`: Kaggle'da çalıştırma adımları

## Çalıştırma

Deneyler Kaggle üzerinde Tesla T4 GPU ile yapıldı. Veri seti olarak Kaggle'daki "CIFAR-10 Python" (Kris) kullanıldı. Notebook'a Add Input ile eklenmesi yeterli, kod veriyi kendisi buluyor.

```bash
pip install -r requirements.txt
python dl_benchmark.py --quick    # kısa deneme
python dl_benchmark.py            # tam deney, results_v3.csv üretir
python analyze.py results_v3.csv --out analysis_v3
python makale_sekilleri.py results_v3.csv models.json makale_sekilleri
```

Tam deney T4 üzerinde yaklaşık 40-60 dakika sürüyor.
