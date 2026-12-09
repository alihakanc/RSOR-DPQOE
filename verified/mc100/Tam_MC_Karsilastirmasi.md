# v10.17 · Tam Monte Carlo yeniden koşusu

**Karşılaştırma sorusu.** 6 Aralık makale revizyonunun 21–22. sayfalarındaki Tablo 13 ve Şekil 11–12, GitHub için hazırlanan kod arşivinden baştan çalıştırılınca hangi hassasiyette tekrarlanıyor?

**Kapsam.** mc_0001–mc_0100 yeniden çalıştırıldı. Her örnekte Base ve RSOR için ayrı birer 144 adımlı gün çözüldü. Toplam 200 gün, 28.800 sistem adımı ve 1.440.000 hane-adım kaydı. Eski koşu sonuçları karşılaştırma için kullanıldı. Yeni koşuların giriş tasarımı NumPy tohumu 13013 ve Latin hiperküp örneklemesiyle yeniden üretildi. Her örneğin PV/yük ölçekleri, çekirdek kodu ve giriş dosyalarının SHA-256 özeti arşivle karşılaştırıldı. Aynı örnekte iki yöntem aynı girdiyle çalıştı. Her örnek kendi çıktı dizinini kullandı.

## 1. Tablo 13

Gösterilen iki ondalık basamakta **30/30 hücre eşleşti**. Fark sütunları RSOR eksi Base, son iki sütun eşlenmiş günlük farkların uçlarıdır. Tepe yüklenmesi için farkın birimi yüzde puandır. Kayıplar 38 örnekte arttı ve 62 örnekte azaldı. Tepe yüklenmesi 53 örnekte arttı ve 47 örnekte azaldı.

| Ölçüm | Base ort. | RSOR ort. | Ort. fark | En küçük fark | En büyük fark |
|---|---:|---:|---:|---:|---:|
| Kullanılan PV (kWh) | 1.141,17 | 1.149,30 | 8,13 | 2,70 | 12,11 |
| PV–batarya AC çıkışı (kWh) | 1.104,61 | 1.112,57 | 7,97 | 2,85 | 11,69 |
| Q emişi (kvarh) | 278,11 | 246,76 | -31,36 | -33,89 | -23,84 |
| Net ihracat (kWh) | 587,76 | 595,76 | 8,00 | 3,09 | 11,45 |
| Aktif kayıp (kWh) | 32,90 | 32,87 | -0,03 | -0,24 | 0,23 |
| Tepe hat yüklenmesi (%) | 98,25 | 98,61 | 0,36 | -1,44 | 3,09 |

Tablo_13_Hucre_Karsilastirmasi.csv her hücre için makaledeki metni, arşiv verisinden hesaplanan değeri, yeni değeri ve yuvarlama öncesi farkı verir. Yeni ham serilerden ikinci kez entegre edilen aktif/reaktif enerjiler ayrıca yeni günlük özetlerle karşılaştırıldı.

## 2. Şekil 11 · Eşlenmiş 100 nokta

Yeni koşuda **100/100** örnekte daha fazla PV kullanıldı ve reaktif emiş düştü. Yatay eksen Q emişindeki azalmayı (Base eksi RSOR), düşey eksen kullanılan PV artışını (RSOR eksi Base) gösterir. Yeni ve özgün kayıtlar örnek kimliğiyle eşleştirildi. En büyük mutlak nokta farkı yatay eksende 5,5804e-07 kvarh (mc_0067), düşey eksende 6,7176e-07 kWh (mc_0061). Renk değişkeni olan PV çarpanındaki en büyük fark 2,2204e-16.

## 3. Şekil 12 · Günlük sınırlar ve kritik sevklerin tekrarı

| Gösterge | Özgün kayıt | Yeni koşu |
|---|---:|---:|
| Üst gerilim aşımı görülen gün / 200 | 0 | 0 |
| Termal aşım görülen gün / 200 | 0 | 0 |
| ≥ %99,9 tepe yüklenmesi · Base / 100 | 45 | 45 |
| ≥ %99,9 tepe yüklenmesi · RSOR / 100 | 52 | 52 |
| En yüksek hat yüklenmesi · Base (%) | 99,999987342 | 99,999987343 |
| En yüksek hat yüklenmesi · RSOR (%) | 99,999997013 | 99,999997000 |
| 1,05 pu’ya en küçük günlük marj (pu) | 2,4909e-10 | 2,5554e-10 |
| Seçilen kritik nokta sayısı | 1104 | 1104 |
| Yakınsamayan / gerilim aşımı / termal aşım | 0 / 0 / 0 | 0 / 0 / 0 |
| En büyük mutlak tekrar − günlük gerilim farkı (pu) | 1,2667e-10 | 1,2667e-10 |

200 günlük nokta arasında arşivle en büyük mutlak fark günlük maksimum gerilimde 3,6437e-10 pu, tepe yüklenmesinde 4,4436e-07 yüzde puandır.

Kritik durumlar yeni günlerden yeniden seçildi. Ölçütler günlük maksimumlar ve Vmax ≥ 1,049995 pu veya tepe yüklenmesi ≥ %99,9 idi. Ardından yeni sevklerin P ve Q komutları sabit tutularak 10⁻¹¹ yük akışı toleransı ile tekrar çözüldü. Örnek, yöntem ve zaman adımı birlikte karşılaştırıldığında 1104 anahtar ortak, 0 yalnız arşivde, 0 yalnız yeni koşudadır. Ana günlük akım kaydı iki terminali kapsar, sıkı tekrarın termal kontrolü ilk terminali kullanır.

Ortak anahtarlarda tekrar − günlük gerilim farkının iki deney arasındaki en büyük mutlak değişimi 5,5511e-13 pu. Her iki seriye aynı 25 kutu sınırı uygulandığında 0 kutuda sayım farklıdır. Bu ek kontrol, makalenin son grafiğine piksel karşılaştırması uygulamaz. Grafik verilerinin kaynağı ve histogramı dolduran tekil noktalar CSV dosyalarındadır.

## 4. Yeniden üretim ortamı ve paket denetimi

Hesap temiz bir klasörde, mevcut Python 3.11.18 ortamında yapıldı. Yerel NumPy 2.4.6, pandas 3.1.0 ve Matplotlib 3.11.2 sürümleri özgün Windows ortamından farklıdır. OpenDSSDirect.py 0.9.4 ve dss-python 0.15.7 kullanıldı. İşletim sistemi ve kitaplık farklılıklarının katkıları ayrı deneylerde ayrıştırılmadı.

Paketin genel reproduce.py denetimi şu mesajla durdu: `ValueError: Monte Carlo raw mismatch in base_net_export_kwh: 2.4790506358840503e-07`. Şekil 11 ve 12 aynı paketin çizim fonksiyonuyla, yeni Monte Carlo kayıtları açıkça seçilerek üretildi. Eşik/ham kayıt denetimi ayrı incelendi; bu kontrolün sonucu 30 makale hücresinin basılı hassasiyet karşılaştırmasından ayrıdır.

Güncellenen GitHub paketinde reproduce.py, 200 yeni günlük özeti aynı koşuların ham kayıtlarından bağımsız olarak hesaplanan değerlerle özgün toleranslarda doğrular. İlk paketteki denetim, yeni özetleri eski arşivin integralleriyle karşılaştırıyordu. Yeni betik ayrıca bu karşılaştırmayı mc_archive_comparison.csv içinde korur. Önceki eşikleri aşan dört fark bu dosyada görülebilir. --strict-archive seçeneği eski arşiv eşiği aşılırsa işlemi durdurur. Hem yalnız arşiv verisiyle hem yeni günlük kayıtlar ve sıkı tekrarlarla yayın akışı sınandı. Bu değişiklik yayın denetimiyle sınırlıdır. Fiziksel model kodu, deney girdileri, örnekleme tohumu ve şekil fonksiyonları önceki paketle aynıdır.
