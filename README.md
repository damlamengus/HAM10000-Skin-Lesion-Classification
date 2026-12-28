# Dermatoskopik Görüntülerde Derin Öğrenme ile Deri Lezyonu Sınıflandırması

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-green)
![Docker](https://img.shields.io/badge/Docker-Deployment-blue)
![CI](https://github.com/damlamengus/HAM10000-Skin-Lesion-Classification/actions/workflows/docker.yml/badge.svg)
![Release](https://img.shields.io/badge/Release-v1.0.0-success)

**Geliştirici:** Damla Mengüş  
**Ders:** Biyomedikal Verilerin Analizi ve Yapay Zekâ  
**Veri Seti:** HAM10000  
**Proje Türü:** Çok sınıflı görüntü sınıflandırma, açıklanabilir yapay zekâ ve model dağıtımı  
**Model Versiyonu:** v1.0.0  
**Durum:** Model geliştirme, deneysel değerlendirme ve Docker deployment tamamlandı; final dokümantasyonu devam ediyor.

> **Bu model bir tanı aracı değildir. Yalnızca akademik araştırma ve eğitim amacıyla geliştirilmiştir.**

## 1. Projenin Amacı ve Klinik Araştırma Sorusu

Bu projenin amacı, dermatoskopik görüntüler ve klinik metadata kullanılarak yedi farklı deri lezyonu sınıfının derin öğrenme yöntemleriyle sınıflandırılmasıdır.

Özellikle melanomun tespit edilmesi, sınıf dengesizliğinin model performansına etkisi, veri sızıntısı, olasılık kalibrasyonu ve model tahminlerinin açıklanabilirliği araştırılmıştır.

Proje kapsamında aşağıdaki araştırma soruları ele alınmıştır:

1. Transfer öğrenme tabanlı modeller yedi deri lezyonu sınıfını ne kadar başarılı ayırabilmektedir?
2. Aynı lezyona ait görüntülerin farklı veri kümelerine dağıtılması performans değerlendirmesini nasıl etkilemektedir?
3. Yaş, cinsiyet ve anatomik lokalizasyon bilgilerinin görüntü tabanlı sınıflandırmaya katkısı var mıdır?
4. Model tahminleri kalibrasyon ve Grad-CAM yöntemleriyle nasıl değerlendirilebilir?
5. Geliştirilen model FastAPI ve Docker kullanılarak tekrarlanabilir bir tahmin servisine dönüştürülebilir mi?

## 2. Veri Seti

Çalışmada HAM10000 (Human Against Machine with 10000 Training Images) veri seti kullanılmıştır.

**Resmî veri seti kaynağı:** https://doi.org/10.7910/DVN/DBW86T

**Deneylerde kullanılan veri erişim kaynağı:** https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

Veri seti 10.015 dermatoskopik görüntü, 7.470 benzersiz lezyon ve yedi tanı sınıfından oluşmaktadır.

| Sınıf | Açıklama | Görüntü Sayısı |
|---|---|---:|
| nv | Melanositik nevüs | 6705 |
| mel | Melanom | 1113 |
| bkl | Benign keratoz benzeri lezyon | 1099 |
| bcc | Bazal hücreli karsinom | 514 |
| akiec | Aktinik keratoz ve intraepitelyal karsinom | 327 |
| vasc | Vasküler lezyon | 142 |
| df | Dermatofibrom | 115 |
| **Toplam** | | **10015** |

Veri setinde `lesion_id`, `image_id`, `dx`, `dx_type`, `age`, `sex` ve `localization` alanları bulunmaktadır.

Ham görüntüler GitHub deposunda tutulmamaktadır. Veri seti, kaynak sağlayıcının lisans ve kullanım koşulları dikkate alınarak indirilmelidir.

## 3. Keşifçi Veri Analizi

### 3.1. Sınıf Dengesizliği

Görüntülerin yaklaşık %66,95'i melanositik nevüs sınıfına, %11,11'i melanom sınıfına aittir.

Bu nedenle Accuracy tek başına yeterli bir değerlendirme ölçütü olarak kullanılmamıştır. Macro-F1, Balanced Accuracy, sınıf bazlı Recall, ROC-AUC ve Average Precision ölçütleri hesaplanmıştır.

### 3.2. Metadata Kalitesi

| Özellik | Değer |
|---|---:|
| Eksik yaş bilgisi | 57 |
| Bilinmeyen cinsiyet | 57 |
| Bilinmeyen lokalizasyon | 234 |
| Ortalama yaş | 51,86 |
| Ortanca yaş | 50 |

İki benzersiz lezyonda anatomik lokalizasyon bilgilerinin farklı ayrıntı düzeylerinde kodlandığı belirlenmiştir.

Göğüs, sırt, karın ve gövde kategorileri ortak bir gövde kategorisi altında birleştirilerek lezyon düzeyindeki lokalizasyon tutarsızlıkları giderilmiştir.

### 3.3. Tekrarlanan Lezyonlar

Veri setinde 1.956 lezyonun birden fazla görüntüsü bulunmaktadır. Bu lezyonlara ait 4.501 görüntü, tüm görüntülerin yaklaşık %44,94'ünü oluşturmaktadır.

Bu durum, görüntü düzeyinde rastgele bölme yapılması hâlinde veri sızıntısı riski oluşturmaktadır.

## 4. Veri Bölme Stratejisi

Veri sızıntısını önlemek amacıyla bölme işlemi `lesion_id` temel alınarak gerçekleştirilmiştir.

Her lezyon tek bir kayıtla temsil edilmiş, sınıf etiketine göre tabakalı bölme uygulanmış ve görüntüler ilgili lezyonun atandığı kümeye yerleştirilmiştir.

**Rastgelelik tohumu:** `SEED = 42`

| Veri Kümesi | Görüntü | Benzersiz Lezyon | Oran |
|---|---:|---:|---:|
| Eğitim | 6981 | 5229 | %69,71 |
| Doğrulama | 1532 | 1120 | %15,30 |
| Test | 1502 | 1121 | %15,00 |
| **Toplam** | **10015** | **7470** | **%100** |

Üç veri kümesi arasında `lesion_id` çakışması bulunmadığı doğrulanmıştır.

Bölme sonuçları [results/ham10000_splits.csv](results/ham10000_splits.csv) dosyasında saklanmaktadır.

Hasta kimlikleri bulunmadığından hasta düzeyinde bağımsızlık doğrulanamamaktadır.

## 5. Veri Ön İşleme

### 5.1. Görüntü Ön İşleme

- RGB renk uzayına dönüştürme
- 224 × 224 piksel boyutlandırma
- ImageNet ortalama ve standart sapma değerleriyle normalizasyon
- Eğitim kümesinde rastgele yatay çevirme
- Eğitim kümesinde rastgele dikey çevirme
- ±15 derece rastgele döndürme
- Sınıf dengesizliği için ağırlıklı Cross-Entropy kayıp fonksiyonu

Sınıf ağırlıkları yalnızca eğitim kümesinden hesaplanmıştır. Veri artırma işlemleri doğrulama ve test kümelerine uygulanmamıştır.

### 5.2. Metadata Ön İşleme

Hibrit modelde aşağıdaki klinik değişkenler kullanılmıştır:

- Yaş
- Cinsiyet
- Anatomik lokalizasyon

Eksik yaş değerleri medyan ile tamamlanmış ve yaş değişkenine StandardScaler uygulanmıştır.

Kategorik değişkenler One-Hot Encoding ile dönüştürülmüştür. Ön işleme bileşenleri yalnızca eğitim kümesinde öğrenilmiş, doğrulama ve test kümelerine aynı dönüşümler uygulanmıştır.

Toplam 16 boyutlu metadata özellik vektörü elde edilmiştir.

## 6. Model Mimarileri

### 6.1. ResNet-18

ImageNet üzerinde önceden eğitilmiş ResNet-18 mimarisi transfer öğrenme yaklaşımıyla kullanılmıştır.

```text
Dermatoskopik Görüntü (224 × 224 × 3)
                |
           ResNet-18
                |
      512 Boyutlu Özellik Vektörü
                |
          Dropout (0.3)
                |
         Fully Connected
                |
          7 Sınıf Çıktısı
```

### 6.2. Hibrit ResNet-18 + MLP

İkinci model, görüntü özellikleri ile klinik metadata özelliklerini birleştiren çok girdili bir mimari olarak geliştirilmiştir.

```text
Görüntü                      Metadata
   |                             |
ResNet-18                    MLP (16 → 64 → 32)
   |                             |
512 Özellik                  32 Özellik
   |                             |
   +---------- Concatenate ------+
                    |
               544 Özellik
                    |
             Dense (128)
                    |
             Dropout (0.3)
                    |
              7 Sınıf Çıktısı
```

### 6.3. Eğitim Yapılandırması

| Parametre | Değer |
|---|---|
| Görüntü boyutu | 224 × 224 |
| Batch size | 32 |
| Maksimum epoch | 20 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Loss function | Weighted Cross-Entropy |
| Scheduler | ReduceLROnPlateau |
| Early stopping patience | 5 |
| Model seçim ölçütü | Validation Macro-F1 |
| Random seed | 42 |
| Eğitim donanımı | NVIDIA Tesla T4 |
| ResNet-18 parametre sayısı | 11.180.103 |
| Hibrit model parametre sayısı | 11.250.343 |

## 7. Deneysel Sonuçlar

### 7.1. Doğrulama Kümesi Sonuçları

| Metrik | ResNet-18 | Hibrit ResNet-18 + MLP |
|---|---:|---:|
| Accuracy | **0.8381** | 0.8192 |
| Balanced Accuracy | **0.7347** | 0.7109 |
| Macro Precision | **0.7473** | 0.7080 |
| Macro Recall | **0.7347** | 0.7109 |
| Macro F1 | **0.7382** | 0.7007 |
| Melanom duyarlılığı | **0.7110** | 0.6936 |
| Melanom özgüllüğü | **0.9485** | 0.9308 |

ResNet-18 modelinin en iyi doğrulama performansı 19. epoch'ta, hibrit modelin en iyi doğrulama performansı 10. epoch'ta elde edilmiştir.

![Validation Model Comparison](results/validation_model_comparison.png)

Deployment modeli, bağımsız test değerlendirmesinden önce doğrulama Macro-F1 performansı ve yalnızca görüntü girdisi gerektirmesi dikkate alınarak ResNet-18 olarak belirlenmiştir.

### 7.2. Bağımsız Test Kümesi Sonuçları

| Metrik | ResNet-18 | Hibrit ResNet-18 + MLP |
|---|---:|---:|
| Accuracy | **0.8129** | 0.8089 |
| Balanced Accuracy | 0.7161 | **0.7545** |
| Macro Precision | 0.6929 | **0.7159** |
| Macro Recall | 0.7161 | **0.7545** |
| Macro F1 | 0.7020 | **0.7288** |
| Weighted F1 | **0.8165** | 0.8141 |
| Melanom duyarlılığı (argmax) | **0.6886** | 0.6407 |
| Melanom özgüllüğü (argmax) | **0.9288** | 0.9243 |

Hibrit model test kümesinde daha yüksek Macro-F1 ve Balanced Accuracy elde etmiştir. Bununla birlikte eşleştirilmiş bootstrap güven aralıkları Macro-F1 farkının sıfırdan farklı olduğunu kesin olarak desteklememektedir.

Mimari farklılıkları nedeniyle performans farkları yalnızca metadata kullanımına bağlanamaz.

### 7.3. ResNet-18 Sınıf Bazlı Test Sonuçları

| Sınıf | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| akiec | 0.6111 | 0.6346 | 0.6226 | 52 |
| bcc | 0.6667 | 0.7887 | 0.7226 | 71 |
| bkl | 0.6755 | 0.6108 | 0.6415 | 167 |
| df | 0.6111 | 0.5500 | 0.5789 | 20 |
| mel | 0.5476 | 0.6886 | 0.6101 | 167 |
| nv | 0.9200 | 0.8825 | 0.9009 | 1004 |
| vasc | 0.8182 | 0.8571 | 0.8372 | 21 |

![ResNet-18 Test Confusion Matrix](results/resnet18_test_confusion_matrix.png)

![Hybrid Test Confusion Matrix](results/hybrid_resnet18_test_confusion_matrix.png)

## 8. Veri Sızıntısı Analizi

Lezyon düzeyinde bölmenin önemini araştırmak amacıyla yalnızca geliştirme verileri üzerinde ayrı bir görüntü düzeyinde rastgele bölme deneyi gerçekleştirilmiştir.

Bağımsız test kümesi bu deneyin dışında tutulmuştur.

| Ölçüt | Sonuç |
|---|---:|
| Çakışan benzersiz lezyon | 551 |
| Sızıntı içeren doğrulama görüntüsü | 594 |
| Doğrulama lezyon sızıntısı | %38,40 |
| Doğrulama görüntü sızıntısı | %38,77 |
| Çakışan lezyonlarda Macro-F1 | 0.7851 |
| Çakışmayan lezyonlarda Macro-F1 | 0.6913 |

![Data Leakage Analysis](results/random_split_leakage_performance.png)

Çakışan lezyon grubunda daha yüksek Macro-F1 gözlenmiştir. Ancak grupların sınıf dağılımlarındaki ve modellerin dropout yapılandırmalarındaki farklılıklar nedensel yorumlamayı sınırlandırmaktadır.

## 9. ROC ve Precision-Recall Analizi

| Metrik | ResNet-18 | Hibrit Model |
|---|---:|---:|
| Macro ROC-AUC | 0.9623 | 0.9620 |
| Macro Average Precision | 0.7779 | 0.7866 |
| Melanom ROC-AUC | 0.9180 | 0.9129 |
| Melanom Average Precision | 0.6378 | 0.6154 |
| Melanom PR-AUC | 0.6362 | 0.6128 |

Tablodaki değerler kalibrasyon öncesindeki test sonuçlarıdır.

![Melanoma ROC Curve](results/test_melanoma_roc_curve.png)

![Melanoma Precision Recall Curve](results/test_melanoma_pr_curve.png)

## 10. Olasılık Kalibrasyonu

Model olasılıklarının güvenilirliğini değerlendirmek amacıyla Temperature Scaling uygulanmıştır.

Kalibrasyon parametreleri yalnızca doğrulama kümesinde belirlenmiş ve bağımsız test kümesine uygulanmıştır.

**ResNet-18 temperature:** 1.7629219054443814

| Metrik | Kalibrasyon Öncesi | Kalibrasyon Sonrası |
|---|---:|---:|
| Melanom Brier Score | 0.0755 | 0.0684 |
| Melanom ECE | 0.0633 | 0.0378 |
| Multiclass NLL | 0.6027 | 0.4895 |
| Melanom ROC-AUC | 0.9180 | 0.9163 |

![Calibration Curves](results/melanoma_calibration_curves.png)

## 11. Melanom Karar Eşiği ve Karar Eğrisi Analizi

Melanom için deneysel karar eşiği, doğrulama kümesinde Youden's J istatistiği kullanılarak belirlenmiştir.

**ResNet-18 karar eşiği:** 0.14847207069396973

| Metrik | Standart Eşik (0.50) | Youden Eşiği |
|---|---:|---:|
| Sensitivity | 0.6048 | 0.8323 |
| Specificity | 0.9408 | 0.8172 |
| PPV | 0.5611 | 0.3629 |
| NPV | 0.9501 | 0.9750 |
| True Positive | 101 | 139 |
| False Negative | 66 | 28 |
| False Positive | 79 | 244 |
| True Negative | 1256 | 1091 |

Deneysel eşik kullanıldığında melanom duyarlılığı artarken özgüllük azalmıştır.

Bu eşik klinik olarak doğrulanmış bir tanı veya tarama eşiği değildir. İkili melanom eşik değerlendirmesi, yedi sınıflı argmax sınıflandırmasından farklıdır.

Decision Curve Analysis (DCA) kullanılarak farklı eşik değerlerindeki net fayda ayrıca hesaplanmıştır.

![Decision Curve Analysis](results/melanoma_decision_curve.png)

## 12. Açıklanabilir Yapay Zekâ: Grad-CAM

ResNet-18 modelinin son residual bloğu kullanılarak Grad-CAM görselleştirmeleri üretilmiştir.

Bağımsız test kümesinden farklı lezyonlara ait 10 örnek seçilmiştir:

- 3 doğru sınıflandırılmış melanom görüntüsü
- 3 yanlış sınıflandırılmış melanom görüntüsü
- 2 doğru sınıflandırılmış melanom dışı görüntü
- 2 yanlış sınıflandırılmış melanom dışı görüntü

Grad-CAM, tahmin edilen sınıfın model skoruyla ilişkili görüntü bölgelerinin görselleştirilmesini sağlamaktadır.

Bu yöntem klinik gerekçelendirme veya lezyon segmentasyonu olarak değerlendirilmemelidir.

Saç, cetvel, görüntü sınırları ve diğer olası görsel kısa yolların nitel değerlendirmesi final raporu kapsamında ele alınacaktır.

FastAPI servisi her geçerli tahmin isteği için Grad-CAM görseli üretmektedir.

## 13. Demografik Alt Grup Analizi

Model performansı yaş ve cinsiyet grupları bakımından değerlendirilmiştir.

### 13.1. ResNet-18 Yaş Grupları

| Yaş Grubu | Görüntü | Macro F1 | Melanom Sensitivity | Melanom ROC-AUC |
|---|---:|---:|---:|---:|
| 0–39 | 290 | 0.6385 | 0.6667 | 0.8253 |
| 40–59 | 671 | 0.7027 | 0.8696 | 0.9471 |
| 60+ | 532 | 0.7041 | 0.8500 | 0.9125 |
| Bilinmeyen | 9 | 0.9286 | N/A | N/A |

![Age Subgroup Analysis](results/test_subgroup_age.png)

### 13.2. ResNet-18 Cinsiyet Grupları

| Cinsiyet | Görüntü | Macro F1 | Melanom Sensitivity | Melanom ROC-AUC |
|---|---:|---:|---:|---:|
| Kadın | 694 | 0.7513 | 0.8143 | 0.9231 |
| Erkek | 796 | 0.6802 | 0.8454 | 0.9112 |
| Bilinmeyen | 12 | 0.9286 | N/A | N/A |

![Sex Subgroup Analysis](results/test_subgroup_sex.png)

Melanom duyarlılığı sabit Youden eşiği üzerinden, ROC-AUC ise kalibre edilmiş olasılıklar üzerinden hesaplanmıştır.

Alt grup Macro-F1 hesaplamalarında ilgili grupta bulunan gerçek sınıflar kullanılmıştır.

Bilinmeyen yaş ve cinsiyet gruplarında melanom örneği bulunmadığından duyarlılık ve ROC-AUC hesaplanamamıştır.

Alt grup sonuçları tek başına demografik adalet veya adaletsizlik kanıtı oluşturmamaktadır.

## 14. Bootstrap Güven Aralıkları

Test sonuçlarındaki örnekleme belirsizliğini değerlendirmek amacıyla 1.000 iterasyonlu lezyon düzeyinde cluster bootstrap analizi gerçekleştirilmiştir.

### ResNet-18 Test Sonuçları

| Metrik | Değer | %95 Güven Aralığı |
|---|---:|---|
| Accuracy | 0.8129 | [0.7887, 0.8358] |
| Balanced Accuracy | 0.7161 | [0.6681, 0.7717] |
| Macro F1 | 0.7020 | [0.6559, 0.7470] |
| Kalibre Melanom ROC-AUC | 0.9163 | [0.8905, 0.9406] |
| Kalibre Melanom AP | 0.6300 | [0.5290, 0.7261] |
| Melanom Sensitivity | 0.8323 | [0.7606, 0.9000] |
| Melanom Specificity | 0.8172 | [0.7903, 0.8440] |
| Melanom Brier Score | 0.0684 | [0.0570, 0.0800] |

![Bootstrap Confidence Intervals](results/bootstrap_confidence_intervals.png)

Eşleştirilmiş bootstrap analizinde hibrit model ile ResNet-18 arasındaki Macro-F1 farkı 0.0269, %95 güven aralığı ise [-0.0221, 0.0726] olarak hesaplanmıştır.

Bu güven aralıkları sabit eğitilmiş modellerin test örnekleme belirsizliğini temsil etmektedir. Farklı rastgelelik tohumlarıyla tekrarlanan eğitimlerin değişkenliğini temsil etmemektedir.

## 15. Model Deployment

Deployment için ResNet-18 modeli seçilmiş ve CPU üzerinde çalışabilen bir FastAPI tahmin servisine dönüştürülmüştür.

```text
Kullanıcı / API İstemcisi
            |
       HTTP POST
            |
         FastAPI
            |
    Görüntü Doğrulama
            |
      Ön İşleme
            |
       ResNet-18
            |
   Temperature Scaling
            |
   Sınıf Olasılıkları
            |
   Grad-CAM + JSON Yanıtı
```

### 15.1. Model Bilgileri

| Özellik | Değer |
|---|---|
| Model | ResNet-18 |
| Versiyon | 1.0.0 |
| Model boyutu | 42.72 MiB |
| Girdi | RGB dermatoskopik görüntü |
| Girdi boyutu | 224 × 224 |
| Sınıf sayısı | 7 |
| Çalışma ortamı | CPU |
| Kalibrasyon | Temperature Scaling |
| Açıklanabilirlik | Grad-CAM |

Model ağırlıkları doğrudan GitHub kaynak kod deposuna eklenmemiştir. GitHub Releases üzerinden dağıtılmaktadır.

**Model Release:** https://github.com/damlamengus/HAM10000-Skin-Lesion-Classification/releases/tag/v1.0.0

**SHA256:**

```text
d8607605443d15530c5e644032e806a119e2b3f79b7a1fba67fdd4fff63ca46c
```

Model indirme betiği, indirilen ağırlıkların SHA256 değerini doğrulamaktadır.

## 16. Kurulum ve Çalıştırma

### 16.1. Projeyi Klonlama

```bash
git clone https://github.com/damlamengus/HAM10000-Skin-Lesion-Classification.git
cd HAM10000-Skin-Lesion-Classification
```

### 16.2. Google Colab

1. Google Colab ortamında GPU çalışma zamanı seçilir.
2. `notebooks/01_veri_kesfi.ipynb` defteri açılır.
3. HAM10000 metadata dosyası kullanılarak keşifçi veri analizi gerçekleştirilir.
4. `notebooks/02_model.ipynb` defterinde model geliştirme ve değerlendirme işlemleri yürütülür.
5. Google Drive bağlantısı kurulur.
6. HAM10000 veri seti KaggleHub üzerinden indirilir.
7. Görüntülerin 224 × 224 boyutundaki kopyaları hazırlanır.
8. Sabit lezyon düzeyinde bölme dosyası kullanılarak modeller eğitilir ve değerlendirilir.

Veri keşfi notebook'unun otomatik veri erişimi ve model notebook'unun depoya aktarılması final dokümantasyonu kapsamında tamamlanacaktır.

### 16.3. Docker ile Çalıştırma

Gereksinimler:

- Python 3
- Docker
- Docker Compose
- Model ağırlıklarının indirilmesi için internet bağlantısı

Projenin ana klasöründe aşağıdaki komutlar çalıştırılır:

```bash
python model/download_model.py
```

Ardından:

```bash
docker compose up --build -d
```

Container durumunu kontrol etmek için:

```bash
docker compose ps
```

Servis loglarını görüntülemek için:

```bash
docker compose logs -f
```

Servisi durdurmak için:

```bash
docker compose down
```

## 17. FastAPI Kullanımı

Servis varsayılan olarak aşağıdaki adreslerde çalışmaktadır:

| Adres | Açıklama |
|---|---|
| http://localhost:8000/ | Servis bilgileri |
| http://localhost:8000/health | Sağlık kontrolü |
| http://localhost:8000/docs | Swagger UI |
| http://localhost:8000/predict | Tahmin servisi |

### 17.1. Sağlık Kontrolü

```bash
curl http://localhost:8000/health
```

Örnek yanıt:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model": "ResNet-18",
  "model_version": "1.0.0",
  "device": "cpu",
  "num_classes": 7
}
```

### 17.2. Görüntü Sınıflandırma

```bash
curl -X POST "http://localhost:8000/predict" -F "file=@example.jpg"
```

Windows PowerShell ortamında gerekirse `curl` yerine `curl.exe` kullanılabilir.

Örnek API yanıtı:

```json
{
  "model": "ResNet-18",
  "model_version": "1.0.0",
  "predicted_class": "mel",
  "predicted_class_description": "Melanoma",
  "confidence": 0.9046174288,
  "class_probabilities": {
    "akiec": 0.0003671280,
    "bcc": 0.0012186145,
    "bkl": 0.0676036626,
    "df": 0.0002399272,
    "mel": 0.9046174288,
    "nv": 0.0255456641,
    "vasc": 0.0004076071
  },
  "melanoma_probability": 0.9046174288,
  "melanoma_threshold": 0.1484720707,
  "melanoma_threshold_exceeded": true,
  "calibration": {
    "method": "Temperature Scaling",
    "temperature": 1.7629219054
  },
  "gradcam": {
    "format": "png",
    "encoding": "base64",
    "target_class": "mel",
    "image_base64": "<Base64 PNG data>"
  },
  "inference_time_ms": 939.49,
  "disclaimer": "This model is not a diagnostic tool. It is intended for research and education only."
}
```

Örnek yanıt gerçek API entegrasyon testi sonucundan alınmış, okunabilirlik amacıyla sayısal değerler yuvarlanmış ve Base64 görüntü içeriği kısaltılmıştır.

## 18. Yazılım Testleri ve GitHub Actions

Projenin API ve Docker bileşenleri otomatik testlerle doğrulanmıştır.

| Test | Sonuç |
|---|---|
| FastAPI entegrasyon testleri | 18/18 başarılı |
| Colab pytest testleri | 16/16 başarılı |
| Docker pytest testleri | 16/16 başarılı |
| Model SHA256 doğrulaması | Başarılı |
| GitHub Release model indirme | Başarılı |
| Docker Compose doğrulaması | Başarılı |
| Docker image build | Başarılı |
| API container başlatma | Başarılı |
| API health check | Başarılı |
| GitHub Actions | Success |

### 18.1. GitHub Actions Sonuçları

**Workflow:** Docker Build and API Tests

**Workflow run:** #1

**Commit:** 44f97ca

**Tarih:** 28 Aralık 2026

| İşlem | Süre |
|---|---:|
| Colab pytest | 9.36 saniye |
| Docker pytest | 3.10 saniye |
| Docker image build | 91 saniye |
| Docker job | 116 saniye |
| GitHub Actions toplam süresi | 124 saniye |

Docker pytest çalıştırmasında 16 testin tamamı başarılı olmuş, bağımlılıkların eski arayüzleriyle ilgili 14 deprecation uyarısı oluşmuştur.

GitHub Actions sonuçları:

https://github.com/damlamengus/HAM10000-Skin-Lesion-Classification/actions

### 18.2. Docker İçerisinde Otomatik Test

```bash
docker compose run --rm --no-deps -v "${PWD}/tests:/app/tests:ro" ham10000-api python -m pytest -v /app/tests
```

### 18.3. API Performansı

| Ölçüt | Sonuç |
|---|---:|
| Örnek CPU tahmin işlem süresi | 939.49 ms |
| Örnek toplam istek süresi | 971.45 ms |
| Notebook–API olasılık farkı | 5.96 × 10⁻⁸ |
| Grad-CAM boyutu | 224 × 224 |

Gecikme değerleri Colab CPU ortamındaki tek bir örnek istek üzerinden ölçülmüştür. Sistematik yük testi veya kapsamlı gecikme benchmark'ı değildir.

## 19. Proje Klasör Yapısı

```text
HAM10000-Skin-Lesion-Classification/
├── .github/
│   └── workflows/
│       └── docker.yml
├── api/
│   ├── __init__.py
│   └── main.py
├── data/
├── model/
│   ├── download_model.py
│   └── model_config.json
├── notebooks/
├── rapor/
├── results/
├── src/
├── tests/
│   ├── __init__.py
│   └── test_api.py
├── .dockerignore
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── MODEL_CARD.md
├── README.md
├── requirements.txt
└── requirements-api.txt
```

Model ağırlıkları indirme betiği çalıştırıldığında `model/resnet18_weights.pth` konumuna kaydedilmektedir.

## 20. Model Card

Modelin kullanım amacı, eğitim yapılandırması, performansı, demografik alt grup sonuçları, etik hususları ve sınırlılıkları ayrıntılı olarak Model Card belgesinde açıklanmıştır.

[MODEL_CARD.md](MODEL_CARD.md)

## 21. Etik Hususlar ve Sınırlılıklar

- Model klinik olarak doğrulanmamıştır.
- Harici veri seti üzerinde doğrulama gerçekleştirilmemiştir.
- Veri setinde belirgin sınıf dengesizliği bulunmaktadır.
- Hasta düzeyinde bağımsızlık doğrulanamamaktadır.
- Bazı sınıfların test örnek sayıları düşüktür.
- Bazı metadata alanlarında eksik veya bilinmeyen değerler bulunmaktadır.
- Eğitim sürecinde overfitting gözlenmiştir.
- Farklı rastgelelik tohumlarıyla tekrarlanan eğitimler gerçekleştirilmemiştir.
- Farklı görüntüleme cihazlarına genellenebilirlik değerlendirilmemiştir.
- Cilt tonu bazlı demografik adalet değerlendirmesi gerçekleştirilmemiştir.
- Dağılım değişimlerinde olasılık kalibrasyonu bozulabilir.
- Model yüksek güvenle yanlış tahmin üretebilir.
- Grad-CAM klinik gerekçelendirme veya nedensel açıklama sağlamamaktadır.
- API, yüklenen görüntünün gerçekten dermatoskopik olup olmadığını doğrulayamamaktadır.
- Dağılım dışı veri tespiti uygulanmamıştır.
- Deneysel melanom eşiği klinik kullanım için doğrulanmamıştır.

**Geliştirilen sistem araştırma ve eğitim amaçlıdır. Klinik tanı, tedavi veya bağımsız tıbbi karar verme amacıyla kullanılmamalıdır.**

## 22. Proje Durumu

- [x] Keşifçi veri analizi
- [x] Lezyon düzeyinde veri bölme
- [x] Görüntü ön işleme ve veri artırma
- [x] ResNet-18 model eğitimi
- [x] Hibrit ResNet-18 + MLP model eğitimi
- [x] Veri sızıntısı analizi
- [x] Bağımsız test değerlendirmesi
- [x] ROC-AUC ve PR-AUC analizi
- [x] Temperature Scaling
- [x] Melanom karar eşiği analizi
- [x] Decision Curve Analysis
- [x] Grad-CAM görsellerinin oluşturulması
- [x] Demografik alt grup analizi
- [x] Bootstrap güven aralıkları
- [x] FastAPI tahmin servisi
- [x] Docker ve Docker Compose
- [x] Otomatik API testleri
- [x] Model Card
- [x] GitHub Release
- [x] GitHub Actions ve Docker doğrulaması
- [ ] Notebook ve kaynak kodlarının son düzenlemeleri
- [ ] Grad-CAM nitel değerlendirmesi
- [ ] Final LaTeX raporu
- [ ] Son teslim kontrolleri

## 23. Kaynakça

1. Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data, 5*, 180161. https://doi.org/10.1038/sdata.2018.161

2. Esteva, A., et al. (2017). Dermatologist-level classification of skin cancer with deep neural networks. *Nature, 542*, 115–118. https://doi.org/10.1038/nature21056

3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *IEEE Conference on Computer Vision and Pattern Recognition*, 770–778. https://doi.org/10.1109/CVPR.2016.90

4. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *IEEE International Conference on Computer Vision*, 618–626. https://doi.org/10.1109/ICCV.2017.74

5. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *Proceedings of the 34th International Conference on Machine Learning*, 1321–1330. https://proceedings.mlr.press/v70/guo17a.html

6. Vickers, A. J., & Elkin, E. B. (2006). Decision Curve Analysis: A Novel Method for Evaluating Prediction Models. *Medical Decision Making, 26*(6), 565–574. https://doi.org/10.1177/0272989X06295361

## 24. Geliştirici

**Damla Mengüş**

Biyomedikal Verilerin Analizi ve Yapay Zekâ Dersi Projesi

GitHub: https://github.com/damlamengus

---

**Research and education only.**

**This model is not a diagnostic tool.**

**Bu model bir tanı aracı değildir.**