# Eigenfaces – kişisel çalışma reposu

Turk & Pentland (1991), "Eigenfaces for Recognition" makalesini adım adım uygulayarak
anlamaya çalışıyorum. Kodu ben yazacağım; sen adım adım yönlendir ve yazdığımı kontrol et.
Kod ve yorumlar İngilizce olacak.

## Kurallar
- PCA'yı biz yazıyoruz. Özvektörler için np.linalg.eigh serbest. sklearn PCA yalnızca
  karşılaştırma bölümünde kullanılabilir.
- Sözleşme (src/data.py başındaki docstring'de):
  images (n,112,92) float64 0–255 · labels (n,) int 0–39 · A (10304, n), her sütun bir görüntü

## Tamamlananlar (src/data.py)
- [x] load_att_faces(root) -> images (400,112,92), labels (400,)
- [x] to_matrix(images) -> (10304, n) ve to_images(A, shape) (tersi)
- [x] split_dataset(images, labels, n_train=4, n_unknown=5, seed=0) -> dict
      (X_train, y_train, X_test, y_test, X_unknown, y_unknown); n_unknown=0 ile M = 40

## Kalanlar

### 1. Veri ve ön işleme (src/data.py)
- [x] gaussian_window(shape, sigma): makalenin "Eliminating the Background" bölümündeki 2B Gauss penceresi
- [x] rescale(img, s): ölçek değişimi (çıktı yine 112×92 olmalı)
- [x] change_lighting(img, ...): aydınlatma değişimi
- [ ] Kendi fotoğraflarım (kod hazır: prepare_photo(eyes=...), load_folder; fotoğraflar bekleniyor): gri ton, kırpma, 112×92, hizalama (data/own/ altına)
- [x] Yüz olmayan birkaç görüntü (manzara, nesne), 112×92 (data/nonfaces/ altına)

### 2. Eigenface hesaplama (src/eigenfaces.py)
- [x] Ortalama yüz Ψ ve farklar Φi = Γi − Ψ
- [x] Denklem 4–6: C = AAᵀ yerine L = AᵀA (M×M) özvektörleri, u_l = A·v_l;
      özdeğere göre sırala, normalize et, en büyük M' tanesini seç
- [x] project(X, mean, U): Denklem 7, ω = Uᵀ(Γ − Ψ)
- [x] reconstruct(omega, mean, U): ağırlıklardan görüntüyü geri çatma
- [x] Deneyler: Figure 1b (ortalama yüz), Figure 2 (ilk eigenface'ler), Figure 3 (izdüşüm),
      Figure 13 (kapatılmış yüzün geri çatılması), M'e göre RMS hatası + açıklanan varyans
- [x] Karşılaştırma: sklearn PCA bileşenleriyle (işaret farkı normal),
      AᵀA ve AAᵀ hesap süresi

### 3. Tanıma (src/recognition.py)
- [x] Sınıf vektörleri Ωk: her kişinin eğitim ağırlıklarının ortalaması
- [x] Denklem 8: εk = ‖Ω − Ωk‖²
- [x] Denklem 9: yüz uzayına uzaklık ε² = ‖Φ − Φf‖² (reconstruct gerekir)
- [x] classify(...): θ eşikleriyle 4 durum (tanınan / bilinmeyen kişi / yüz değil)
- [x] Deneyler: M'e göre doğruluk (makale 7 kullanıyor), θ'ya göre doğruluk–"unknown" ödünleşimi,
      Figure 4 (yüz için ε küçük, yüz olmayan için büyük)
- [x] Karşılaştırma: sklearn PCA + en yakın komşu ile aynı bölünmede doğruluk

### 4. Dayanıklılık deneyleri
- [x] Gauss penceresiyle ve pencere olmadan doğruluk
- [x] Figure 9 eğilimi: ölçek ve aydınlatma değişimi altında doğruluk
      (makalede aydınlatma ≈ %96, ölçek ≈ %64)
- [ ] Kendi yüzümü sisteme ekleyip tanıma testi (notebook 4.3 hazır; data/own/ dolunca çalışır)

### 5. Notebook
- [x] notebooks/ altında adım adım uygulama, makale tekrarları, kendi deneylerim, kütüphane karşılaştırması

## Önerilen sıra
data.py'nin kalanı → eigenfaces.py → recognition.py → dayanıklılık deneyleri → notebook
(Grup projesinde Kişi 1'in sırası farklı; burada her şeyi ben yaptığım için doğal sıra bu.)

### 6. Canlı kamera (src/live.py)
- [x] Haar ile yüz bulma → AT&T'ye kalibre göz konumları → align_face → yüz uzayına en yakın kaydırma/ölçek
- [x] `python -m src.live --enroll AD` ile data/own/ altına kayıt, `python -m src.live` ile canlı tanıma
- [ ] Kendi kameramda deneme (θ'ları [ ] ; ' tuşlarıyla ayarla)
