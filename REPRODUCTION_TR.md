# v10.17 makale revizyonu için şekil ve tablo doğrulaması

**9 Aralık 2026 sürümü.** Güncel makalenin şekilleri ve çizim betikleri `manuscript_assets/` klasöründedir. Şekil 11 ve 12 doğrudan ikinci ortamın kayıtlarını kullanır. `rebuild_final_figures.py` ile `rebuild_mc_figures.py` betiklerini bu klasörün bir kopyasında çalıştırın. Şekil 12(c) için 22 aralıkta iki yöntemin 44 sayımı da ikinci ortam kayıtlarıyla eşleşir. Aşağıdaki 6 Aralık karşılaştırması ilk denetimin kaydıdır.

**Tam Monte Carlo güncellemesi.** Aşağıdaki ilk teslim denetimini izleyen çalışmada 100/100 örnek çiftinin tam günlük Base ve RSOR hesabı sıfırdan çalıştırıldı. Güncel Tablo 13 ve Şekil 11–12 sonuçları, sapmalar ve kullanılan testler verified/mc100/Tam_MC_Karsilastirmasi.md dosyasındadır. Aşağıdaki “bir çift” ve “99 çift” ifadeleri ilk teslim turunu belgeliyor.

**Karşılaştırılan belge** 6 Aralık revizyonu, RSOR_DPQOE_Final_revision.pdf. **Kaynak** danışmanın teyit ettiği v10.17_Makale_Arsivi.zip. Paketteki doğrulama, fiziksel modelin simülasyon sonuçları içindir.

## Sonuç

1. **12 şekil çizildi ve 15 tablo dosyası üretildi.** Tablo 1–2 makaleden aktarılan metindir. Tablo 3–15 için 326 sayısal değer ile makalede çizgiyle gösterilen 5 hücre ayrıca kontrol edildi. Makalenin gösterdiği basamakta fark bulunmadı. Basılı birleşik değerlerin bileşenleri ayrı sayıldı. Örneğin 39/37 iki olay sayısıdır. Hücrelerin tümü verified/table_cell_check.csv içinde görülebilir.
2. **Temiz koşu.** Başlangıçta boş bir klasöre kaynak kod, şebeke, yük/PV profilleri ve koordinat dosyası alındı. Nominal Base ve RSOR, sınırsız ve sabit ihracat, bileşen deneyleri, 12 hakem koşusu ve bağımsız karar stres deneyi OpenDSS ile çalıştırıldı. Seçilmiş kritik sevkler de OpenDSS'te yeniden çözüldü. Temiz klasör testi mevcut Python ortamını kullandı. Özgün Windows ortamıyla yerel macOS ortamının sürümleri farklıdır.
3. **Monte Carlo kapsamı.** Tohum 13013 ile 100 örneğin tamamının girdileri yeniden üretildi. 200 arşiv gününün 1.440.000 hane-adım kaydından günlük PV ve Q tekrar hesaplandı. Bir çiftin (mc_0001) günlük zarf ve sevk hesabı baştan yapıldı. Kalan 99 çiftin günlük optimizasyonunda arşiv kayıtları kullanıldı. Buna ek olarak, 100 çift içinden seçilen 1.104 kritik sevkin tamamı yeni yük akışıyla sınandı.
4. **Görsel eşleşme ölçütü.** Aşağıdaki değerlendirme büyüklük, birim, deney, panel ve veri noktalarını kapsar. İlk denetimde özgün dizgiye erişim sınırlıydı. Nominal enerji için “kullanılan PV” eviricinin PV–batarya AC çıkışından ayrı hesaplandı. Şekil 7’de eski çizim kodunu doğrudan kullanmak bu ayrımı kaybettiriyordu.

## Şekiller

| Şekil | Ne üretildi? | Kalan fark veya sınır |
|---|---|---|
| 1 | Girdiden Q erişimine, iki geçişli VSOR–CSOR tahsisine, ortak sevke ve OpenDSS kabul/daraltma kararına giden akış yeniden çizildi. Önceki SOC ile tekrar ve başarısız deneme gösterildi. | Yöntem şemasıdır. Kutu yerleşimi ve metinler yeniden düzenlendi. |
| 2 | Yatay eksende reaktif emiş, düşey eksende net aktif ihracat olacak şekilde Base ve RSOR aday bölgeleri ile seçici Q sınırı çizildi. | Eğriler temsili ve normalize edilmiştir. Belirli bir hanenin ölçülmüş zarfı veya özgün vektör çizimi olarak kullanılmamalı. |
| 3 | Paket içindeki Buscoords.csv ve Master.dss ile 905 hat, 55 hane, 50 PV, 30 reaktif güç destekli evirici ve 15 batarya doğrulandı. | Özgün arşiv betiği kullanıldı. Revizyonun lejant metni ve sayfa yerleşimi farklı. |
| 4 | Sınırsız ihracat, sabit ihracat, Base ve RSOR için 144 adımın hane gerilimleri fiziksel faz renkleriyle dört panelde çizildi. | Yeni güç akışları kullanıldı. Çizgi saydamlığı, yazı ve dizgi farklı olabilir. |
| 5 | Nominal günlük enerji ve Q değişimleri ile kalan termal marj yeniden hesaplandı. Q −%11,28. Marj Base’te 4,250, RSOR’da 2,641 yüzde puan. | İki panel yeni betikle çizildi. Kalan marj, yüzde puan olarak 100 eksi tepe yüklenmedir. |
| 6 | Solda dört bileşen koşusu, sağda dokuz erişim/percentil ayarı, kullanılan PV kazancı ile Q azalmasına göre çizildi. Renk tepe hat yüklenmesini gösteriyor. | Eski arşivde iki çizim ayrıydı. Bileşenler yeni koşudan, dokuzlu tarama arşiv kayıtlarından. Etiket konumları farklı. |
| 7 | Base, RSOR ve beş sabit erişim katsayısı için kullanılan PV–Q ilişkisi ve termal marj yeniden çizildi. Örneğin a=0,80 için 1.166,79 kWh PV, 233,97 kvarh emiş ve 0,016 yüzde puan marj var. | Arşivdeki eski tek panelli AC enerji grafiği bu revizyon için uygun değildi. Yeni çizim kullanılan PV’yi ve iki paneli içeriyor. |
| 8 | Altı ortak senaryo için PV kazancı, Q azalması ve tepe hat yüklenmesi farkı arşivdeki eşlenmiş koşulardan yeniden hesaplanıp üç panelde çizildi. | Bu turda altı senaryonun tamamı baştan çözülmedi. Renk ve etiket yerleşimi farklı. |
| 9 | Yalnız yük, PV ve PV+batarya koşularının günlük en yüksek/en düşük AG gerilimleri Base ve RSOR için dört panelde çizildi. | Yeniden çözülen gerilim serileri kullanıldı. Özgün arşiv betiğinde iki panel vardı. |
| 10 | 50 PV’li hanenin günlük kullanılan PV farkı ve **Base eksi RSOR** Q emişi hesaplandı. Uç değerler ve kalan en büyük Q azalmalarıyla 6A, 12B, 22C, 55B, 1A ve 4B seçildi. | Hane seçimi ve sayısal seri yeniden üretildi. İşaretler ve eksen yerleşimi yeniden çizildi. figure_10_sites.csv tüm noktaları verir. |
| 11 | 100 ortak örneğin PV kazancı ve Q azalması, PV ölçek katsayısına göre renklendirildi. Ortalama nokta 8,13 kWh ve 31,36 kvarh. | Son tasarım için renk ölçeği ve ortalama işareti eklendi. Bu 100 nokta için günlük fiziksel koşuların kapsamı yukarıda verilmiştir. |
| 12 | 200 koşunun gerilim marjı ve tepe yüklenmesi, ampirik yüklenme dağılımı ve 1.104 kritik sevkin tekrar çözümündeki gerilim farkı çizildi. %99,9 ve üstü yüklenme Base’te 45/100, RSOR’da 52/100. | Gerilim marjları kesin pozitif. Log ekseninde sıfır değiştirilmedi. Tekrarda 0 gerilim ve 0 termal ihlal var. Histogram kutulaması ve dizgi birebir karşılaştırılmadı. |

## Tablolar

| Tablo | Kaynak ve kontrol | Sonuç veya kalan fark |
|---|---|---|
| 1 | Literatür konumlandırma tablosunun metni revizyondan aktarıldı. | Editoryal içerik. Yeni bir literatür doğrulaması yapılmadı. |
| 2 | Revizyondaki yedi algoritma adımı aktarıldı. | Metin tablosu. Her satır ayrı bir deney sonucu üretmez. |
| 3 | 26 yapılandırma değeri ve Master.dss içindeki yük akışı toleransı okundu. | 27 değer eşleşti. |
| 4 | Dört stratejinin PV’si, gerilim ve akım sınırları yeni koşulardan okundu. İhlaller yuvarlanmamış değerlerle zaman adımı bazında sayıldı. | Sınırsızda 39/37, sabitte 7/6, Base ve RSOR’da 0/0. |
| 5 | İki yeni nominal koşunun günlük enerjileri, batarya kapasitesiyle ağırlıklandırılmış son SOC’si ve şebeke göstergeleri hesaplandı. Toplam yük fider güç dengesinden çıkarıldı. | 285,202 → 253,043 kvarh, fark −%11,28. PV ve AC enerjisinin ayrı sütunları dahil tüm bildirilen hücreler eşleşti. |
| 6 | Base, E, E+R, E+B ve E+R+B karşılaştırıldı. | Beş satırın PV, Q ve tepe yüklenmesi eşleşti. |
| 7 | Arşivdeki dokuz qmin/percentil koşusu, iki parametreye göre sıralandı. | 27 değer eşleşti. Dokuz koşul için yeni bir OpenDSS taraması yapılmadı. |
| 8 | Beş sabit Q katsayısı ile Base/RSOR yeni koşulardan karşılaştırıldı. | 21 değer eşleşti. a=0,60’ta %100,00 yazımı basılı yuvarlamadır. |
| 9 | Altı parametre grubunun özgün tek-değişken deneylerinde ayrı ayrı PV, Q ve hat yüklenmesi en küçük/en büyük değerleri alındı. | 36 uç değer eşleşti. Her sütunun aralığı kendi deney sonuçlarından alındı. |
| 10 | Altı senaryoda kendi Base koşuluna göre farklar hesaplandı. | 18 değer eşleşti. Düşük yükte PV +%0,759, Q azalması %11,62, yüklenme farkı −1,252 yüzde puan. |
| 11 | Yalnız yük, PV ve PV+batarya koşuları yeniden çözüldü. | Modelin yalnız yük özetinde Q alanı boş. Evirici terminal Q integrali 0 kvarh. Bu fiziksel değer kullanıldığında 20 hücre eşleşti. Diğer boş alanlara sıfır ataması yapılmadı. |
| 12 | Günlük hane Q toplamlarından 50 PV ve 30 RPC için Jain indeksi, ihracat hedefi pozitif RPC kayıtlarından Spearman korelasyonu tekrar hesaplandı. | RSOR’da 0,5666 / 0,9443 / +0,2417. Base için korelasyon tanımsızdır. |
| 13 | 100 çiftte Base ortalaması, RSOR ortalaması, ortalama fark ve farkın uçları yeniden hesaplandı. Ayrıca 200 günün ham kayıtları entegre edildi. | 30 değer eşleşti. Pozitif değerler RSOR eksi Base ile tanımlanır. Q farkının ortalaması −31,36 kvarh. |
| 14 | 1,050, 1,049 ve 1,048 pu hedeflerinde Base ile RSOR yeniden çözüldü. | Altı satır, 18 değer eşleşti. Fiziksel üst sınır 1,05 pu. |
| 15 | 12 anlık durum ve yöntem başına 2.484 bağımsız seçim, 17417 tohumu ile yeniden çözüldü. | Yüksek P/sıfır Q için iki yöntemde de 8/12. Faz bazlı yüksek P için 21/36 ve 23/36. En büyük aşım değerleri de eşleşti. Termal kontrol bu deneyde ilk terminali kullanır. |

## GitHub sürümü için karar

Bu paket revizyonda bildirilen sayıları ve şekilde kullanılan fiziksel büyüklükleri paylaşmak için kullanılabilir. Bir okuyucu hazır sonuçlardan grafikleri üretebilir, çekirdeği çalıştırabilir ve seçilen kritik yük akışlarını bağımsız tekrarlayabilir. Kaynak manifestleri, çalıştırma komutları ve örnekleme tohumları pakettedir.
