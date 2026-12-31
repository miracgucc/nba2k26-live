# Geçmiş maç sonuçları

1 Ocak 2026 00.00 ile 21 Aralık 2026 00.00 arasındaki tamamlanmış maçlar. Başlangıç dahil, bitiş hariç. Tüm tarihler Türkiye saatidir. 21 Aralık ve sonrası aktif arşivde tutulur.

| Dosya | Lig kodu | İlk tarih | Kayıt bulunan gün | Sayılan maç | Olası tekrar |
|---|---:|---|---:|---:|---:|
| nba.csv | 2935701 | 1 Ocak | 354 | 12.734 | 8 |
| nba2k27.csv | 3125701 | 12 Kasım | 36 | 891 | 0 |
| euro.csv | 2983166 | 25 Mart | 271 | 12.224 | 29 |

31 Aralık 2026'da projenin kullandığı sonuç servisinin games uç noktasından her lig için 177 adet iki günlük aralık tarandı. NBA 2K27 için 14–16 Kasım günleri ayrı ayrı da sorgulandı. Bu günlerde yanıt boştu. Kayıtsız günler için maç oynanmadığı sonucuna varılamaz.

Eski d88e4b528 sürümündeki 20.955 benzersiz maç kodu servisle karşılaştırıldı. Tarihler, takımlar ve maç sonu skorları eşleşti. Eski dosyalardaki rastgele oyuncu alanları taşınmadı.

Aynı gün, aynı takımlar ve saha sırası, aynı çeyrek skorları, uzatma sayısı, uzatma toplamları ve aynı sonuç birden fazla maç kodunda görüldüğünde ilk zaman damgası sayıldı. Diğer kodlar ve zamanlar aliases.csv dosyasında saklanır. Bunlar olası tekrarlardır. Özgün satırı oluşturmak için ilgili lig dosyasında kept_id ile eşleşen kaydın game_id ve date değerleri alternatif kaydın değerleriyle değiştirilir.

Uzatma sayıları tüm uzatmaların toplamıdır. Maç toplamı uzatmaları içerir. Bu arşivde dakika veya oran bulunmaz. Aktif kayıt kalitesine, sabit keşif verilerine ve bağımsız teste dahil edilmez.
