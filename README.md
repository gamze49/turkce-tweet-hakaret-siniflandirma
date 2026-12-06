# Türkçe Tweet'lerde Hakaret ve Hedef Sınıflandırma

Türkçe tweet'lerde saldırgan dilin tespit edilmesi ve saldırının kime yönelik olduğunun (kişi, grup/kurum ya da hedefsiz) belirlenmesi için üç farklı yapay sinir ağı modelinin karşılaştırıldığı bir çalışma. Proje, Necmettin Erbakan Üniversitesi Bilgisayar Mühendisliği bölümü BIL 433 Yapay Sinir Ağları dersi kapsamında hazırlanmıştır.

![Demo arayüzü](docs/demo.png)

## Öne çıkanlar

- Klasik bir yöntemden (TF-IDF + MLP) tekrarlayan bir ağa (BiLSTM) ve önceden eğitilmiş bir Transformer modeline (BERTurk) uzanan üç modelin aynı veri ve aynı değerlendirme düzeniyle karşılaştırılması
- En iyi model BERTurk: test setinde **0,634 Macro-F1** ve **%84,7 doğruluk**
- Aynı veri kümesinin hedef sınıflandırma görevinde, veri kümesinin makalesinde bildirilen sonucun üzerinde bir skor (0,593 ve 0,530, değerlendirme düzenleri farklıdır, ayrıntılar aşağıda)
- Hata analizi: hataların türlerine göre sınıflandırılması, model güveni ile hata arasındaki ilişki ve güven eşiğine dayalı bir insan-makine işbirliği senaryosu
- Üç modeli aynı anda çalıştıran ve düşük güvenli tahminlerde insan incelemesi öneren bir web demosu (Gradio)

## İçindekiler

1. [Problem](#1-problem)
2. [Veri kümesi](#2-veri-kümesi)
3. [Yöntem](#3-yöntem)
4. [Modeller](#4-modeller)
5. [Sonuçlar](#5-sonuçlar)
6. [Ek deneyler](#6-ek-deneyler)
7. [Literatürle karşılaştırma](#7-literatürle-karşılaştırma)
8. [Hata analizi](#8-hata-analizi)
9. [Proje yapısı](#9-proje-yapısı)
10. [Kurulum ve çalıştırma](#10-kurulum-ve-çalıştırma)
11. [Sınırlamalar ve gelecek çalışmalar](#11-sınırlamalar-ve-gelecek-çalışmalar)
12. [Kaynaklar](#12-kaynaklar)

## 1. Problem

Sosyal medyada paylaşılan içeriklerin hepsinin insanlar tarafından denetlenmesi mümkün değildir. Otomatik bir sistem, saldırgan içeriği işaretleyerek moderatörlerin iş yükünü azaltabilir. Saldırının hedefini bilmek de önemlidir: bir kişiye yönelik hakaret siber zorbalık, bir gruba yönelik hakaret nefret söylemi kapsamında değerlendirilebilirken, hedefsiz küfür genellikle daha az zararlıdır.

Bu çalışmada bir tweet, aşağıdaki dört sınıftan birine atanır:

| Sınıf | Açıklama | Örnek tür |
|---|---|---|
| Hakaret yok | Saldırgan bir ifade içermiyor | Günlük paylaşımlar |
| Hedefsiz küfür | Küfür ya da kaba ifade var, belirli bir hedefi yok | "lanet olsun ya" |
| Kişiye yönelik | Belirli bir kişiyi hedef alıyor | "@user sen ..." |
| Gruba/kuruma yönelik | Bir grubu, topluluğu ya da kurumu hedef alıyor | "bu takımın taraftarları ..." |

## 2. Veri kümesi

Çalışmada Çöltekin (2020) tarafından hazırlanan Türkçe saldırgan dil veri kümesi (troff-v1.0) kullanılmıştır. Veri kümesi, Twitter'dan rastgele örneklenmiş ve elle etiketlenmiş tweet'lerden oluşur. Makalede 36.232 tweet bildirilmektedir. Bu çalışmada kullanılan, kaynaktan indirilebilen `troff-v1.0.tsv.gz` dosyası ise 35.284 tweet içerir ve tüm sayılar bu dosyaya göre verilmiştir. Kullanıcı adları veri kümesinde `@USER` olarak anonimleştirilmiştir. Veri kümesi CC-BY lisansı ile dağıtılmaktadır.

- Kaynak: https://coltekin.github.io/offensive-turkish/
- Makale: https://aclanthology.org/2020.lrec-1.758/

Veri kümesi bu depoda yer almaz. Çalıştırmak için kaynağından `troff-v1.0.tsv.gz` dosyasının indirilip proje klasörüne konulması gerekir.

**Etiketler ve birleştirme.** Veri kümesinde beş etiket vardır: `non` (hakaret yok), `prof` (hedefsiz küfür), `ind` (bireye yönelik), `grp` (gruba yönelik) ve `oth` (diğer, ör. kurum). `oth` sınıfı çok küçük olduğundan ve grup ile kurum ayrımı çoğu zaman belirsiz kaldığından `grp` ve `oth` tek bir "Gruba/kuruma yönelik" sınıfında birleştirilmiştir. Bu kararın etkisi Deney B'de ayrıca ölçülmüştür.

**Sınıf dengesizliği.** Tweet'lerin yaklaşık %80'i hakaret içermez:

| Sınıf | Eğitim | Doğrulama | Test |
|---|---|---|---|
| Hakaret yok | 19.907 | 4.266 | 4.266 |
| Hedefsiz küfür | 1.018 | 218 | 219 |
| Kişiye yönelik | 2.295 | 492 | 492 |
| Gruba/kuruma yönelik | 1.478 | 317 | 316 |
| **Toplam** | **24.698** | **5.293** | **5.293** |

## 3. Yöntem

### Ön işleme

- Kullanıcı adları (`@USER`, `@USER06095` vb.) tek bir `@user` simgesine dönüştürüldü. Hangi kullanıcıya yazıldığı değil, bir kullanıcıya yazılmış olması önemlidir.
- Birden fazla boşluk ve satır sonu tek boşluğa indirildi.
- Metinler Türkçeye uygun biçimde küçük harfe çevrildi. Python'un `lower()` fonksiyonu `I` harfini `i`'ye çevirdiği için önce `I` → `ı` ve `İ` → `i` dönüşümü yapıldı.
- Noktalama işaretleri, emojiler ve durak sözcükleri saldırganlık hakkında bilgi taşıyabileceği için silinmedi.

### Veri bölme ve veri sızıntısının önlenmesi

Veri, sınıf oranları korunarak (stratified) %70 eğitim, %15 doğrulama ve %15 test olarak bölündü (`random_state=42`).

- TF-IDF ve BiLSTM sözlükleri yalnızca eğitim setinden oluşturuldu.
- Sınıf ağırlıklandırma, en iyi epoch ve sınıf yapısı gibi tüm kararlar doğrulama setine göre verildi.
- Test seti her model için yalnızca bir kez, en sonda kullanıldı.

### Değerlendirme ölçütü

Veri dengesiz olduğu için doğruluk (accuracy) yanıltıcıdır: her tweet'e "hakaret yok" diyen bir model yaklaşık %80 doğruluk elde eder. Bu nedenle ana ölçüt olarak dört sınıfın F1 değerlerinin basit ortalaması olan **Macro-F1** kullanıldı. Macro-F1 her sınıfa eşit ağırlık verdiği için küçük sınıfları ihmal eden modelleri cezalandırır.

### Sınıf ağırlıklandırma

Küçük sınıflardaki hatalar eğitim sırasında daha fazla cezalandırıldı. Üç yöntem karşılaştırıldı:

- **Ağırlıksız:** Tüm sınıflar eşit
- **Dengeli:** `ağırlık = toplam örnek / (sınıf sayısı x sınıfın örnek sayısı)`
- **Karekök:** Dengeli ağırlıkların karekökü. Küçük sınıfları korurken aşırı yanlış alarmı önleyen bir orta yol

Her model için en iyi yöntem doğrulama setine göre seçildi.

## 4. Modeller

### Model 1: TF-IDF + MLP

Kelime sırasını dikkate almayan klasik bir yaklaşım. Diğer modeller için referans noktası olarak kullanıldı.

- **Kelime TF-IDF** (1-2 gram, 20.000 özellik): tek kelimeler ve ardışık kelime çiftleri
- **Karakter TF-IDF** (`char_wb`, 2-5 karakter, 30.000 özellik): Türkçenin eklemeli yapısı ("aptal", "aptalsın", "aptallar") ve tweet'lerdeki yazım hataları için
- **MLP:** 50.000 girdi, 128 nöronlu gizli katman (ReLU), 4 çıkış. Adam ve erken durdurma

### Model 2: BiLSTM

Kelimelerin sırasını dikkate alan, sıfırdan eğitilmiş bir tekrarlayan sinir ağı.

```
Embedding (26.734 kelime x 200 boyut)
  -> Çift yönlü LSTM (her yönde 128)
  -> Maskeli maksimum havuzlama
  -> Dropout (0,3) -> Tam bağlı katman (64, ReLU) -> Dropout (0,3)
  -> Çıkış (4 sınıf)
```

- Sözlük yalnızca eğitim setinden, en az 2 kez geçen kelimelerle oluşturuldu
- Maksimum uzunluk 60 kelime
- Toplam 5.701.428 parametre
- Adam (öğrenme oranı 0,001), doğrulama F1'ine göre erken durdurma (sabır 2)

### Model 3: BERTurk (ince ayar)

Yaklaşık 35 GB Türkçe metin üzerinde önceden eğitilmiş bir Transformer modeli (`dbmdz/bert-base-turkish-cased`, yaklaşık 110 milyon parametre) bu göreve uyarlandı. Model, öz-dikkat mekanizması sayesinde kelimelerin bağlama göre anlamını çıkarabilir, alt kelime parçalama (WordPiece) sayesinde eğitimde görülmemiş kelimeleri de işleyebilir.

| Ayar | Değer |
|---|---|
| Optimizasyon | AdamW (ağırlık azaltma 0,01) |
| Öğrenme oranı | 2e-5, ilk %10 adımda ısınma, sonra doğrusal azalma |
| Parti boyutu / epoch | 32 / 3 (en iyi epoch saklandı) |
| Maksimum uzunluk | 128 alt kelime (tweet'lerin %99'u 75'in altında) |
| Diğer | fp16 karma hassasiyet, gradyan kırpma (1,0), dinamik dolgu |

Model 2 ve Model 3, Google Colab üzerinde T4 GPU ile eğitildi.

## 5. Sonuçlar

### Model karşılaştırması

| Model | Ağırlıklandırma | Doğrulama Macro-F1 | Test Macro-F1 | Test doğruluğu |
|---|---|---|---|---|
| TF-IDF + MLP | Karekök | 0,503 | 0,518 | %80,9 |
| BiLSTM | Dengeli | 0,464 | 0,461 | %70,5 |
| **BERTurk** | **Karekök** | **0,634** | **0,634** | **%84,7** |

### Sınıf bazında test F1 değerleri

| Sınıf | TF-IDF + MLP | BERTurk |
|---|---|---|
| Hakaret yok | 0,904 | 0,928 |
| Hedefsiz küfür | 0,460 | 0,641 |
| Kişiye yönelik | 0,391 | 0,504 |
| Gruba/kuruma yönelik | 0,317 | 0,464 |

### Yorum

- **BERTurk** tüm sınıflarda en iyi sonucu verdi. Doğrulama ve test skorlarının neredeyse aynı olması (0,6339 ve 0,6342) modelin iyi genelleştiğini gösteriyor.
- **BiLSTM**, sırayı görebilmesine rağmen TF-IDF modelinin gerisinde kaldı. Olası nedenler: 5,7 milyon parametreyi sıfırdan eğitmek için verinin az olması, kelime vektörlerinin önbilgi olmadan öğrenilmesi ve eğitimde görülmemiş kelime biçimlerinin bilinmeyen kelimeye dönüşmesi. TF-IDF'in karakter n-gramları ise Türkçenin ek yapısını ve yazım hatalarını daha iyi yakaladı.
- Başarıyı belirleyen etkenin yalnızca model karmaşıklığı değil, modelin ne kadar önbilgiyle başladığı olduğu görülüyor.

## 6. Ek deneyler

Tüm ek deneyler BERTurk ile ve aynı ayarlarla yapıldı.

| Deney | Doğrulama Macro-F1 | Test Macro-F1 |
|---|---|---|
| Tek aşamalı model (referans) | 0,634 | 0,634 |
| A. İki aşamalı model | 0,621 | 0,629 |
| B. 5 sınıf | 0,538 | 0,574 |
| B. 5 sınıf, tahminler 4 sınıfa indirgenmiş | 0,620 | 0,650 |
| C. Yalnızca hedef sınıflandırma (kişi / grup / diğer) | 0,626 | 0,593 |

C satırı farklı bir görevi ölçtüğü için diğer satırlarla doğrudan karşılaştırılamaz.

- **Deney A, iki aşamalı model:** Önce "hakaret var mı?" (F1 0,821), sonra yalnızca hakaretli tweet'lerde "türü ne?" (F1 0,687). Birleşik sonuç tek aşamalı modelin gerisinde kaldı. Olası neden hata birikimi: ilk aşamada kaçırılan hakaretler ikinci aşamaya ulaşamıyor, yanlış alarmlar ise ikinci aşamada zorunlu olarak bir hakaret türüne atanıyor.
- **Deney B, 5 sınıf:** `oth` ayrı tutulduğunda bu sınıfın test F1 değeri 0,260'ta kaldı (58 test örneği). İndirgenmiş 5 sınıflı model testte daha yüksek skor verse de doğrulamada daha düşük kaldığı için, model seçimi doğrulama setine göre yapılarak birleştirme kararı korundu.
- **Deney C:** Veri kümesinin makalesindeki hedef sınıflandırma göreviyle aynı görev. Karşılaştırma bir sonraki bölümde.

## 7. Literatürle karşılaştırma

Çöltekin (2020), doğrusal SVM ve kelime/karakter n-gram özellikleriyle tüm veri üzerinde 10 katlı çapraz doğrulama yapmış ve macro-F1 bildirmiştir.

| Görev | Çöltekin (2020) | Bu çalışma (test) |
|---|---|---|
| Hedef türü (kişi / grup / diğer) | 53,0 (std 3,12) | 59,3 |
| 5 sınıflı düz sınıflandırma | 45,7 (std 1,50) | 57,4 |

Değerlendirme düzenleri farklı olduğu için (10 katlı çapraz doğrulama ve tek bir sabit bölme) karşılaştırma birebir değildir. Yine de sonuçlar, önceden eğitilmiş bir dil modelinin bu veri kümesinde belirgin bir iyileşme sağladığını göstermektedir.

## 8. Hata analizi

Analiz, BERTurk modelinin doğrulama setindeki tahminleri üzerinde yapıldı.

**Hata dağılımı.** 5.293 tweet'te 828 hata (%15,6) gözlendi. Hataların %76'sı (630) hakaretin var olup olmadığına ilişkin (358 yanlış alarm, 272 kaçırılan hakaret), %24'ü hakaret türleri arasındaki karışıklıklar. Model hakaretin hedefini görece başarıyla ayırt ediyor, asıl güçlük hakaretin tespitinde.

**Model güveni.** Doğru tahminlerde ortalama güven 0,895, yanlış tahminlerde 0,671. Model yanıldığında genellikle emin değil.

**Güven eşiği ile insan-makine işbirliği.** Güveni eşiğin altında kalan tweet'ler insan incelemesine bırakıldığında:

| Eşik | İnsana giden tweet | Bu grupta yakalanan hata | Kalan tweet'lerde Macro-F1 |
|---|---|---|---|
| Yok | %0 | %0 | 0,634 |
| 0,6 | %11,4 | %38,5 | 0,674 |
| 0,7 | %18,7 | %58,7 | 0,713 |
| **0,8** | **%26,3** | **%73,4** | **0,742** |
| 0,9 | %38,7 | %88,0 | 0,736 |

0,8 eşiğinde tweet'lerin dörtte biri insana yönlendirilerek hataların yaklaşık dörtte üçü yakalanabiliyor. Demo arayüzü bu eşiği kullanıyor.

**Elle inceleme.** "Hakaret yok" ile "kişiye yönelik" arasındaki hatalardan rastgele seçilen 100 tweet (her yönde 50) tek bir değerlendirici tarafından incelendi:

| Hata türü | Sayı |
|---|---|
| Eleştiri ile hakaret arasındaki belirsiz sınır | 25 |
| İroni | 19 |
| Örtük hakaret (beddua, tehdit, ima) | 17 |
| Veri kümesindeki etiketin hatalı olduğu değerlendirilen | 13 |
| Bağlam eksikliği (alıntı, önceki konuşma) | 12 |
| Karar verilemeyen | 10 |
| Samimi argo kullanımı | 4 |

Kaçırılan hakaretlerde en sık neden örtüklük (50 örnekte 13). Model, küfür sözcüğü içermeyen beddua, ima ve tehditleri tanımakta zorlanıyor. Hataların önemli bir kısmı, model kapasitesinden çok görevin doğasındaki belirsizlikten ve etiket gürültüsünden kaynaklanıyor.

## 9. Proje yapısı

```
.
├── 01_veri_ve_onisleme.ipynb     Veri okuma, etiket eşleme, ön işleme, bölme
├── 02_model1_tfidf_mlp.ipynb     Model 1 (yerel bilgisayarda)
├── 03_model2_bilstm.ipynb        Model 2 (Colab, GPU)
├── 04_model3_berturk.ipynb       Model 3 (Colab, GPU)
├── 05_ek_deneyler.ipynb          Ek deneyler A, B, C ve hata analizi (Colab)
├── 06_demo.ipynb                 Demonun Colab sürümü
├── app.py                        Demonun yerel sürümü
├── requirements.txt
├── docs/
│   └── demo.png
└── sonuclar/                     Tablolar, grafikler, karışıklık matrisleri, hata analizi çıktıları
```

Aşağıdaki klasörler depoya dahil değildir ve notebook'lar çalıştırıldığında oluşur:

- `veri/`: 01 numaralı notebook'un ürettiği eğitim, doğrulama ve test dosyaları
- `modeller/`: Eğitilmiş modeller. Model 1 yaklaşık 150 MB, Model 3 yaklaşık 440 MB olduğu için GitHub'ın dosya boyutu sınırını aşıyor.

## 10. Kurulum ve çalıştırma

### Kurulum

Python 3.12 ile test edilmiştir.

```
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

İlk satırdaki `torch` komutu PyTorch'un CPU sürümünü kurar. NVIDIA ekran kartı olan bir bilgisayarda bunun yerine GPU sürümü kurulabilir. Linux ve macOS'ta ortamı etkinleştirme komutu `source .venv/bin/activate` şeklindedir.

### Modelleri yeniden üretmek

1. `troff-v1.0.tsv.gz` dosyasını veri kümesinin kaynağından indirip proje klasörüne koyun.
2. `01_veri_ve_onisleme.ipynb` notebook'unu çalıştırın. `veri/` klasörü oluşur.
3. `02_model1_tfidf_mlp.ipynb` notebook'unu yerel bilgisayarda çalıştırın.
4. `03`, `04` ve `05` numaralı notebook'ları Google Colab'da GPU ile çalıştırın. Bu notebook'lar dosyaları Google Drive'da `MyDrive/YSA_PROJE` klasöründe arar. `veri/` klasörünü oraya yükleyin ya da notebook'lardaki `ANA_KLASOR` değişkenini değiştirin.
5. Oluşan model dosyalarını `modeller/` klasörüne koyun:

```
modeller/
├── model1_tfidf_mlp.joblib
├── model2_bilstm.pt
└── model3_berturk/
    ├── config.json
    ├── model.safetensors
    ├── tokenizer.json
    └── tokenizer_config.json
```

### Demoyu çalıştırmak

```
python app.py
```

Arayüz tarayıcıda `http://127.0.0.1:7860` adresinde açılır. Demo GPU gerektirmez. Bir tweet yazıldığında üç modelin tahmini ve BERTurk'ün sınıf olasılıkları gösterilir. BERTurk'ün güveni 0,8'in altındaysa insan incelemesi önerilir.

## 11. Sınırlamalar ve gelecek çalışmalar

- Yalnızca tek bir veri kümesi kullanıldı. Modelin farklı platformlardaki ya da farklı dönemlerdeki tweet'lere genellenebilirliği test edilmedi.
- Tweet'lerin bağlamı (yanıt verilen tweet) veri kümesinde yer almıyor. Bu durum alıntı ve ironi içeren tweet'lerde hatalara yol açıyor.
- Elle hata incelemesi tek bir değerlendirici tarafından yapıldı. Sonuçlar kesin oranlar olarak değil, hata türlerine ilişkin nitel bir gösterge olarak değerlendirilmelidir.
- Literatürle karşılaştırma farklı değerlendirme düzenleriyle yapıldı. Aynı 10 katlı çapraz doğrulama ile yapılacak bir karşılaştırma daha güvenilir olur.
- Metinler küçük harfe çevrildikten sonra büyük/küçük harf duyarlı bir BERT modeline verildi. Orijinal yazımla ya da harf duyarsız bir modelle denemek, büyük harfle yazmanın taşıdığı öfke bilgisini koruyabilir.
- BERTurk için hiperparametre araması yapılmadı. Farklı öğrenme oranları, epoch sayıları ya da daha büyük modeller (ör. BERTurk-large) daha iyi sonuç verebilir.
- BiLSTM, önceden eğitilmiş kelime vektörleriyle (ör. fastText) başlatılarak iyileştirilebilir.

## 12. Kaynaklar

- Çöltekin, Ç. (2020). A Corpus of Turkish Offensive Language on Social Media. *Proceedings of the 12th Language Resources and Evaluation Conference (LREC 2020)*, 6174–6184.
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *Proceedings of NAACL-HLT 2019*, 4171–4186.
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
- Schweter, S. (2020). BERTurk - BERT models for Turkish. Zenodo. https://doi.org/10.5281/zenodo.3770924

## Yazar

Gamze Polat, Necmettin Erbakan Üniversitesi, Bilgisayar Mühendisliği