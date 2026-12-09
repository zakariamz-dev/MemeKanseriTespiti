# Meme Kanseri Tespiti (CBIS-DDSM) - Edge AI Kıyaslaması, ONNX INT8 Kuantizasyonu ve Grad-CAM

**CBIS-DDSM** (*Curated Breast Imaging Subset of DDSM*) veri setinden alınan mamografi görüntülerinin ikili sınıflandırılması (`benign` [iyi huylu] ve `malignant` [kötü huylu]) için PyTorch ve ONNX Runtime tabanlı modüler derin öğrenme iş akışı (pipeline). Proje, Edge AI ödünleşimlerinin (klinik doğruluk, disk boyutu ve CPU gecikmesi) karşılaştırmalı analizini ve **Grad-CAM** ile görsel açıklanabilirliği içerir.

- **Yazar:** ZAKARIA KALILE MAHAMAT (Bilgisayar Mühendisliği Yüksek Lisans Öğrencisi)
- **Danışman:** Doç. Dr. Özkan İNİK (Tokat Gaziosmanpaşa Üniversitesi)

---

## Proje Yapısı

```text
Meme Kanseri Tespiti/
├── data/
│   ├── train/              # Eğitim görüntüleri (benign / malignant)
│   ├── val/                # Katmanlı doğrulama bölümü (%15)
│   └── test/               # Bağımsız değerlendirme bölümü
├── src/
│   ├── __init__.py
│   └── inference.py        # Ön işleme, model fabrikası, GradCAMExplainer, EdgeClassifier
├── checkpoints/            # .pth ağırlıkları, .onnx / _int8.onnx modelleri, metrikler ve Grad-CAM haritaları
├── main.py                 # Komut satırı arayüzü (prepare-split, train, export, quantize, eval, gradcam, benchmark)
├── app.py                  # Etkileşimli Streamlit web arayüzü
├── gesture_detection.py    # OpenCV el hareketi kontrol modülü
├── run_pipeline.ps1        # Uçtan uca PowerShell otomasyon betiği
└── requirements.txt        # Projenin Python bağımlılıkları



# Detection du Cancer du Sein (CBIS-DDSM) - Benchmark Edge AI, Quantification ONNX INT8 et Grad-CAM

Pipeline modulaire d'apprentissage profond en PyTorch et ONNX Runtime pour la classification binaire (`benign` vs `malignant`) d'images mammographiques issues du jeu de donnees **CBIS-DDSM** (*Curated Breast Imaging Subset of DDSM*), avec analyse comparative des compromis Edge AI (precision clinique, taille disque et latence CPU) et explicabilite visuelle **Grad-CAM**.

- **Auteur :** ZAKARIA KALILE MAHAMAT (Etudiant en Master en Genie Informatique)
- **Encadrement :** Doç. Dr.Özkan İNİK (Tokat Gaziosmanpasa Universitesi)

---

## Structure du projet

```text
Meme Kanseri Tespiti/
├── data/
│   ├── train/              # Images d'entrainement (benign / malignant)
│   ├── val/                # Partition de validation stratifiee (15 %)
│   └── test/               # Partition d'evaluation independante
├── src/
│   ├── __init__.py
│   └── inference.py        # Pretraitement, fabrique de modeles, GradCAMExplainer, EdgeClassifier
├── checkpoints/            # Poids .pth, modeles .onnx / _int8.onnx, metriques et cartes Grad-CAM
├── main.py                 # Interface CLI (prepare-split, train, export, quantize, eval, gradcam, benchmark)
├── app.py                  # Interface web interactive Streamlit
├── gesture_detection.py    # Module de controle gestuel OpenCV
├── run_pipeline.ps1        # Script d'automatisation PowerShell de bout en bout
└── requirements.txt        # Dependances Python du projet
