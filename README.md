# Sentinel-2 Uydu Görüntülerinden Arazi Kullanımı Sınıflandırması (CNN & ResNet18)

Bu proje, Derin Öğrenme dersi dönem projesi kapsamında **EuroSAT (RGB)** uydu görüntüsü veri seti kullanılarak uçtan uca geliştirilmiş bir arazi kullanımı sınıflandırma uygulamasıdır.

## Veri Seti ve Ön İşleme
- **Veri Seti:** EuroSAT RGB (10 sınıf, 27.000 adet 64x64 piksel uydu görüntüsü)
- **Veri Ayrımı:** %70 Eğitim (18.900), %15 Doğrulama (4.050), %15 Test (4.050) (`seed=42`)
- **Ön İşleme & Veri Artırma:** ImageNet normalizasyonu; eğitim setinde rastgele yatay/dikey çevirme ve 90° katları döndürme (Data Augmentation)

## Model Karşılaştırma Sonuçları

| Model | Eğitim Stratejisi | Test Accuracy | Macro F1-Skoru |
| :--- | :--- | :---: | :---: |
| **Baseline Custom CNN** | 3 Evrişim Bloğu (Sıfırdan Eğitim, 6 Epoch) | %83.88 | 0.8376 |
| **ResNet18 + Augmentation** | Transfer Learning + Geometrik Veri Artırma (5 Epoch) | **%97.73** | **0.9769** |

## Depo Yapısı
- `Derin_Ogrenme_EuroSAT_Projesi.ipynb`: Veri analizi, Baseline CNN eğitimi, hata analizi, ResNet18 iyileştirmesi ve Gradio demo kodlarını içeren Colab defteri
- `resnet18_eurosat_best.pth`: Eğitilmiş en iyi ResNet18 model ağırlıkları : https://drive.google.com/file/d/18sURvqNzOfztF7nCb4phGTuWQoWI1drG/view?usp=sharing
- `gorseller/`: Sunumda kullanılan sınıf dağılımı, eğitim grafikleri ve karmaşıklık matrisi (Confusion Matrix) çıktıları

## Kurulum ve Çalıştırma
```bash
pip install torch torchvision gradio scikit-learn seaborn matplotlib pillow
