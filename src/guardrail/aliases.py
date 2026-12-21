"""Varlık koruması için isim eşleştirme (eşdeğer ad) listesi.

Hafta 12 bulgusu: soyut yazan modeller (ör. mT5_multilingual_XLSum) kısaltmaları açıyor,
kısa isimleri tamamlıyor: kaynakta "MHP" varken özet "Milliyetçi Hareket Partisi",
kaynakta "Erdoğan" varken "Recep Tayyip Erdoğan" yazıyor. Bu ifadeler sadık ama varlık
koruması "milliyetçi", "recep" gibi sözcükleri kaynakta bulamadığı için cümleyi kırmızı
yapıyordu (XLSum örnekleminde 6 yanlış alarmın 5'i).

Her grup aynı varlığın farklı yazılışlarıdır. Kaynakta grubun HERHANGİ bir yazılışı
geçiyorsa, özetteki aynı gruba ait sözcükler "kaynakta yok" sayılmaz.

Ekleme kuralları:
  * Yalnızca gerçekten aynı varlığı gösteren adları birleştir (PYD ile YPG ayrı kalmalı).
  * Sıradan sözcükle karışan tek başına soyadları ("Yavaş", "Gül") grup içinde ad ile
    birlikte yaz; tek başına kısa adı ekleme.
  * Harf çevirisi farklarını (Zelenski/Zelenskiy, Esad/Esed) aynı gruba koy.
"""
from __future__ import annotations

ALIAS_GROUPS: list[tuple[str, ...]] = [
    # --- Türk siyasi partileri
    ("AK Parti", "AKP", "Adalet ve Kalkınma Partisi"),
    ("CHP", "Cumhuriyet Halk Partisi"),
    ("MHP", "Milliyetçi Hareket Partisi"),
    ("HDP", "Halkların Demokratik Partisi"),
    ("DEM Parti", "Halkların Eşitlik ve Demokrasi Partisi"),
    ("İYİ Parti", "İyi Parti"),
    ("BBP", "Büyük Birlik Partisi"),
    ("DSP", "Demokratik Sol Parti"),
    ("TİP", "Türkiye İşçi Partisi"),

    # --- Ülkeler ve uluslararası kuruluşlar
    ("ABD", "Amerika Birleşik Devletleri", "Amerika", "Amerikan"),
    ("İngiltere", "Birleşik Krallık"),
    ("BAE", "Birleşik Arap Emirlikleri"),
    ("KKTC", "Kuzey Kıbrıs Türk Cumhuriyeti"),
    ("Türkiye", "Türkiye Cumhuriyeti", "TC"),
    ("Rusya", "Rusya Federasyonu"),
    ("Suudi Arabistan", "Suudi"),
    ("AB", "Avrupa Birliği"),
    ("BM", "Birleşmiş Milletler"),
    ("NATO", "Kuzey Atlantik Antlaşması Örgütü"),
    ("DSÖ", "Dünya Sağlık Örgütü", "WHO"),
    ("IMF", "Uluslararası Para Fonu"),
    ("İİT", "İslam İşbirliği Teşkilatı"),
    ("UEFA", "Avrupa Futbol Federasyonları Birliği"),

    # --- Devlet kurumları
    ("TBMM", "Türkiye Büyük Millet Meclisi", "Meclis"),
    ("TSK", "Türk Silahlı Kuvvetleri"),
    ("MİT", "Milli İstihbarat Teşkilatı"),
    ("MSB", "Milli Savunma Bakanlığı"),
    ("MEB", "Milli Eğitim Bakanlığı"),
    ("TÜİK", "Türkiye İstatistik Kurumu"),
    ("TCMB", "Merkez Bankası", "Türkiye Cumhuriyet Merkez Bankası"),
    ("YSK", "Yüksek Seçim Kurulu"),
    ("YÖK", "Yükseköğretim Kurulu"),
    ("ÖSYM", "Ölçme Seçme ve Yerleştirme Merkezi"),
    ("AFAD", "Afet ve Acil Durum Yönetimi Başkanlığı"),
    ("SGK", "Sosyal Güvenlik Kurumu"),
    ("AYM", "Anayasa Mahkemesi"),
    ("HSK", "HSYK", "Hakimler ve Savcılar Kurulu"),
    ("RTÜK", "Radyo ve Televizyon Üst Kurulu"),
    ("SPK", "Sermaye Piyasası Kurulu"),
    ("BDDK", "Bankacılık Düzenleme ve Denetleme Kurumu"),
    ("EPDK", "Enerji Piyasası Düzenleme Kurumu"),
    ("TMSF", "Tasarruf Mevduatı Sigorta Fonu"),
    ("TOKİ", "Toplu Konut İdaresi"),
    ("TÜBİTAK", "Türkiye Bilimsel ve Teknolojik Araştırma Kurumu"),
    ("Diyanet", "Diyanet İşleri Başkanlığı"),
    ("İBB", "İstanbul Büyükşehir Belediyesi"),
    ("ABB", "Ankara Büyükşehir Belediyesi"),
    ("Türk-İş", "Türkiye İşçi Sendikaları Konfederasyonu"),

    # --- Kurumlar, şirketler, medya
    ("THY", "Türk Hava Yolları"),
    ("TFF", "Türkiye Futbol Federasyonu"),
    ("BİST", "Borsa İstanbul"),
    ("TRT", "Türkiye Radyo Televizyon Kurumu"),
    ("AA", "Anadolu Ajansı"),
    ("DHA", "Doğan Haber Ajansı"),
    ("ÖSO", "Özgür Suriye Ordusu"),
    ("DEAŞ", "DAEŞ", "IŞİD", "IŞID", "ISIS"),
    ("FETÖ", "FETÖ/PDY"),

    # --- Sık geçen kişiler (soyadı tek başına geçtiğinde adın eklenmesi)
    ("Erdoğan", "Recep Tayyip Erdoğan", "Tayyip Erdoğan"),
    ("Kılıçdaroğlu", "Kemal Kılıçdaroğlu"),
    ("Bahçeli", "Devlet Bahçeli"),
    ("Davutoğlu", "Ahmet Davutoğlu"),
    ("Akşener", "Meral Akşener"),
    ("İmamoğlu", "Ekrem İmamoğlu"),
    ("Binali Yıldırım", "Başbakan Yıldırım"),
    ("Abdullah Gül", "Cumhurbaşkanı Gül"),
    ("Mansur Yavaş", "Başkan Yavaş"),
    ("Atatürk", "Mustafa Kemal Atatürk", "Mustafa Kemal"),
    ("Putin", "Vladimir Putin"),
    ("Trump", "Donald Trump"),
    ("Biden", "Joe Biden"),
    ("Obama", "Barack Obama"),
    ("Merkel", "Angela Merkel"),
    ("Macron", "Emmanuel Macron"),
    ("Zelenskiy", "Zelenski", "Zelensky", "Volodimir Zelenskiy"),
    ("Esad", "Esed", "Beşar Esad", "Beşşar Esad"),
    ("Netanyahu", "Binyamin Netanyahu", "Benjamin Netanyahu"),
    ("Hamaney", "Ali Hamaney"),
]
