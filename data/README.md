# HAM10000 Veri Seti

## 1. Veri Seti Kaynağı

Bu projede HAM10000 (Human Against Machine with 10000 Training Images) dermatoskopik görüntü veri seti kullanılmaktadır.

- Resmî kaynak: https://doi.org/10.7910/DVN/DBW86T
- Kaggle: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
- Akademik yayın: https://doi.org/10.1038/sdata.2018.161

Veri seti 10.015 dermatoskopik görüntü, 7.470 benzersiz lezyon ve 7 tanı sınıfından oluşmaktadır.

## 2. Veri Setinin İndirilmesi

Google Colab ortamında aşağıdaki komutlar kullanılarak veri seti indirilebilir:

```python
!pip -q install kagglehub

import kagglehub

dataset_path = kagglehub.dataset_download(
    "kmader/skin-cancer-mnist-ham10000"
)

print(dataset_path)
```

Model eğitimi notebook'unda indirilen veri seti Google Drive'a aktarılmaktadır.

Google Drive çalışma dizini:

```text
MyDrive/HAM10000_Project/data/HAM10000/
```

## 3. Beklenen Veri Dosyaları

- HAM10000_metadata.csv
- HAM10000_images_part_1/
- HAM10000_images_part_2/

Metadata dosyası aşağıdaki alanları içermektedir:

- lesion_id
- image_id
- dx
- dx_type
- age
- sex
- localization

## 4. Veri Ön İşleme

- Görüntü kimlikleri kontrol edilmiştir.
- Tekrarlanan görüntü kimlikleri için tek bir dosya yolu seçilmiştir.
- Görüntüler RGB formatına dönüştürülmüştür.
- Görüntüler 224 × 224 piksel boyutuna getirilmiştir.
- ImageNet normalizasyon değerleri kullanılmıştır.
- Veri artırma işlemleri yalnızca eğitim kümesine uygulanmıştır.
- Metadata ön işleme parametreleri yalnızca eğitim kümesinden öğrenilmiştir.

## 5. Veri Bölme ve Yeniden Üretilebilirlik

Veri sızıntısını önlemek amacıyla lesion_id temel alınarak tabakalı veri bölme işlemi gerçekleştirilmiştir.

Rastgelelik tohumu: SEED = 42

| Veri Kümesi | Görüntü Sayısı | Benzersiz Lezyon |
|---|---:|---:|
| Eğitim | 6981 | 5229 |
| Doğrulama | 1532 | 1120 |
| Test | 1502 | 1121 |
| Toplam | 10015 | 7470 |

Veri kümeleri arasında lezyon kimliği çakışması bulunmamaktadır.

Sabit veri bölme dosyası:

[ham10000_splits.csv](../results/ham10000_splits.csv)

Hasta kimlikleri mevcut olmadığından hasta düzeyinde bağımsızlık doğrulanamamaktadır.

## 6. Notebook Dosyaları

- [Keşifçi Veri Analizi](../notebooks/01_veri_kesfi.ipynb)
- [Model Eğitimi ve Değerlendirme](../notebooks/02_model.ipynb)

Keşifçi veri analizi notebook'u metadata dosyasının manuel olarak Colab ortamına yüklenmesini gerektirmektedir.

Model eğitimi notebook'unda KaggleHub ile otomatik veri indirme ve Google Drive üzerinden veri yönetimi uygulanmaktadır.

## 7. Lisans ve Etik Kullanım

Veri seti, kaynak sağlayıcıların belirttiği lisans ve kullanım koşullarına uygun olarak kullanılmalıdır. İndirme öncesinde ilgili veri seti sayfalarındaki güncel koşullar kontrol edilmelidir.

Ham görüntüler ve ham metadata dosyası GitHub deposunda paylaşılmamaktadır.

Çalışma akademik araştırma ve eğitim amacıyla gerçekleştirilmiştir.

**Bu model bir tanı aracı değildir.**

## 8. Kaynakça

Tschandl, P., Rosendahl, C., & Kittler, H. (2018).
The HAM10000 dataset, a large collection of multi-source
dermatoscopic images of common pigmented skin lesions.
Scientific Data, 5, 180161.

https://doi.org/10.1038/sdata.2018.161
