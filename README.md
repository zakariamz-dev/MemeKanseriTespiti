<<<<<<< HEAD
# Breast Cancer Detection Using Deep Learning and ONNX

## Détection du cancer du sein à l'aide du Deep Learning et d'ONNX
=======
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
>>>>>>> 97039ce76ef0a9a89b1ab9aea5e9a20df63e75bf

---

## 1. Project Overview | Présentation du projet

### English

This academic project focuses on binary breast cancer classification (`benign` vs. `malignant`) using deep learning techniques and ONNX Runtime deployment on CPU.

The main objective is to evaluate and compare four Convolutional Neural Network (CNN) architectures—**ResNet18**, **MobileNetV3-Small**, **EfficientNet-B0**, and **GoogLeNet**—in both standard **FP32** precision and static post-training quantized (**INT8 PTQ**) formats.

The comparative evaluation considers classification performance (ROC-AUC, Accuracy, Macro F1, Sensitivity, Specificity), model storage size (MB), and single-image CPU inference latency (ms).

Additionally, **Grad-CAM** (Gradient-weighted Class Activation Mapping) is used to visualize image regions contributing to the model's predictions and provide an interpretability component.

### Français

Ce projet académique porte sur la classification binaire du cancer du sein (`benign` vs. `malignant`) à l'aide de techniques de Deep Learning et d'un déploiement ONNX Runtime sur CPU.

L'objectif principal est d'évaluer et de comparer quatre architectures de réseaux de neurones convolutifs (CNN) — **ResNet18**, **MobileNetV3-Small**, **EfficientNet-B0** et **GoogLeNet** — en précision standard **FP32** ainsi qu'en version quantifiée statiquement après entraînement (**INT8 PTQ**).

L'évaluation comparative prend en compte les performances de classification (ROC-AUC, Accuracy, F1 macro, Sensibilité, Spécificité), la taille de stockage des modèles (MB) et le temps d'inférence CPU par image (ms).

En complément, la méthode **Grad-CAM** (Gradient-weighted Class Activation Mapping) est utilisée pour visualiser les régions des images contribuant aux prédictions du modèle et apporter une dimension interprétable à l'étude.

---

## 2. Dataset | Jeu de données

### English

The dataset is organized into `train`, `val`, and `test` splits divided into two classes:

- `benign` (negative class)
- `malignant` (positive class)

All final benchmark metrics reported in this repository were evaluated on the independent `data/test` directory containing **415 images**:

- **Benign:** 243 images (58.55%)
- **Malignant:** 172 images (41.45%)
- **Total:** 415 images (100.00%)

Dataset directory structure:

```text
data/
├── train/
│   ├── benign/
│   └── malignant/
├── val/
│   ├── benign/
│   └── malignant/
└── test/
    ├── benign/       (243 images)
    └── malignant/    (172 images)
```

### Français

Le jeu de données est organisé en trois ensembles (`train`, `val` et `test`) répartis en deux classes :

- `benign` (classe négative : tumeur bénigne)
- `malignant` (classe positive : tumeur maligne)

Toutes les métriques finales présentées dans ce dépôt ont été mesurées sur le répertoire indépendant `data/test` contenant **415 images** :

- **Benign :** 243 images (58,55 %)
- **Malignant :** 172 images (41,45 %)
- **Total :** 415 images (100,00 %)

---

## 3. Project Structure | Structure du projet

The repository is organized around a unified CLI entry point (`main.py`), exported ONNX models, evaluation summaries, confusion matrices, and Grad-CAM visualizations.

Le dépôt est organisé autour d'un script principal (`main.py`), des modèles ONNX exportés, des résumés d'évaluation JSON, des matrices de confusion et des visualisations Grad-CAM.

```text
Meme Kanseri Tespiti/
<<<<<<< HEAD
│
├── README.md
├── requirements.txt
├── .gitignore
├── main.py
│
├── DATA DIRECTORY (excluded from Git)
│   └── data/
│       ├── train/
│       ├── val/
│       └── test/
│
├── CHECKPOINTS & VISUALIZATIONS
│   └── checkpoints/
│       ├── gradcam_demo_benign.png
│       ├── gradcam_demo_malignant.png
│       └── gradcam_resnet18.png
│
├── EXPORTED ONNX MODELS (excluded from Git if large)
│   ├── resnet18.onnx
│   ├── resnet18_int8.onnx
│   ├── mobilenet_v3_small.onnx
│   ├── mobilenet_v3_small_int8.onnx
│   ├── efficientnet_b0.onnx
│   └── googlenet.onnx
│
└── EVALUATION OUTPUTS
    ├── eval_summary_resnet18_resnet18.json
    ├── eval_summary_resnet18_int8_resnet18.json
    ├── eval_summary_mobilenet_v3_small_mobilenet_v3_small.json
    ├── eval_summary_mobilenet_v3_small_int8_mobilenet_v3_small.json
    ├── eval_summary_efficientnet_b0_efficientnet_b0.json
    ├── eval_summary_googlenet_googlenet.json
    ├── confusion_matrix_resnet18_resnet18.png
    ├── confusion_matrix_resnet18_int8_resnet18.png
    ├── confusion_matrix_mobilenet_v3_small_mobilenet_v3_small.png
    ├── confusion_matrix_mobilenet_v3_small_int8_mobilenet_v3_small.png
    ├── confusion_matrix_efficientnet_b0_efficientnet_b0.png
    └── confusion_matrix_googlenet_googlenet.png
```

### Main Components | Principaux composants

| Component | Description |
|---|---|
| `main.py` | Main CLI script (`prepare-split`, `train`, `export`, `quantize`, `eval`, `gradcam`, `benchmark`) |
| `checkpoints/` | Saved PyTorch model weights (`.pth`) and Grad-CAM demo visualizations |
| `*.onnx` | Exported FP32 and static INT8 PTQ ONNX models for CPU inference |
| `eval_summary_*.json` | Detailed per-class evaluation metrics exported as JSON |
| `confusion_matrix_*.png` | Confusion matrix plots for each evaluated model |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Git exclusion rules |

**Important:** The dataset directory (`data/`), the Python virtual environment (`venv/`), and large trained weight checkpoints (`.pth`) should be excluded from version control.

---

## 4. Models | Modèles utilisés

### English

Four CNN architectures (six configurations total including INT8 quantized versions) are evaluated at an input resolution of `224 × 224` RGB:

1. **ResNet18 (FP32 & INT8):** Residual CNN baseline with skip connections providing stable gradient flow and balanced classification performance.
2. **MobileNetV3-Small (FP32 & INT8):** Lightweight architecture using depthwise separable convolutions, Squeeze-and-Excitation (SE) blocks, and Hardswish activations for Edge AI.
3. **EfficientNet-B0 (FP32):** Compound-scaled lightweight CNN balancing depth, width, and resolution.
4. **GoogLeNet (FP32):** Inception-v1 architecture utilizing parallel multi-scale convolutions.

### Français

Quatre architectures CNN (six configurations au total en incluant les versions quantifiées INT8) sont évaluées avec une résolution d'entrée de `224 × 224` pixels (RGB) :

1. **ResNet18 (FP32 & INT8) :** modèle de référence résiduel avec connexions de saut (*skip connections*) offrant un apprentissage stable et des performances équilibrées.
2. **MobileNetV3-Small (FP32 & INT8) :** architecture légère utilisant des convolutions séparables en profondeur, des blocs Squeeze-and-Excitation (SE) et l'activation Hardswish pour l'Edge AI.
3. **EfficientNet-B0 (FP32) :** architecture légère utilisant la mise à l'échelle composée (*compound scaling*).
4. **GoogLeNet (FP32) :** architecture Inception-v1 reposant sur des convolutions parallèles multi-échelles.

---

## 5. Experimental Results | Résultats expérimentaux

### English

The following results were obtained on the independent `data/test` dataset (`N = 415`: 243 `benign`, 172 `malignant`) using ONNX Runtime on CPU:

| Model | Mode | Threshold | Size (MB) | Latency (ms) | ROC-AUC | Accuracy | Sensitivity | Specificity | F1 (mal.) | Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet18 | FP32 | 0.50 | 85.25 | 7.70 | 0.6661 | 0.6096 | 0.6860 | 0.5556 | 0.5930 | 0.6090 |
| MobileNetV3-Small | FP32 | 0.36 | 11.58 | 1.59 | 0.6677 | 0.5253 | 0.9302 | 0.2387 | 0.6190 | 0.4948 |
| EfficientNet-B0 | FP32 | 0.50 | 15.83 | 5.55 | 0.6436 | 0.5904 | 0.6919 | 0.5185 | 0.5833 | 0.5902 |
| ResNet18 | INT8 | 0.50 | 10.69 | 128.52 | 0.5640 | 0.5880 | 0.3721 | 0.7407 | 0.4281 | 0.5530 |
| MobileNetV3-Small | INT8 | 0.36 | 1.58 | 8.91 | 0.4531 | 0.4145 | 1.0000 | 0.0000 | 0.5860 | 0.2930 |
| GoogLeNet | FP32 | 0.50 | 42.71 | 7.43 | 0.4417 | 0.4145 | 1.0000 | 0.0000 | 0.5860 | 0.2930 |

**Key Findings:**

- **ResNet18 (FP32)** achieved the most balanced overall classification performance (0.6096 Accuracy, 0.6090 Macro F1, 0.6661 ROC-AUC).
- **MobileNetV3-Small (FP32)** achieved the highest ROC-AUC (0.6677) and sensitivity (0.9302), while being **7.36× smaller** and **4.84× faster** than ResNet18 FP32.
- **Static INT8 PTQ** drastically reduced file sizes (−86.4% for MobileNetV3-Small, −87.5% for ResNet18), but caused severe ROC-AUC degradation and CPU slowdowns (**5.60× slower** for MobileNetV3-Small, **16.69× slower** for ResNet18) due to activation loss and Q/DQ node overhead.
- **Probability audit (MobileNetV3-Small INT8, n = 50/class):** both `benign` and `malignant` classes collapsed to the exact same median probability (`p50 = 0.6556`).

### Français

Les résultats suivants ont été obtenus sur le jeu de test indépendant `data/test` (`N = 415` : 243 `benign`, 172 `malignant`) avec ONNX Runtime sur CPU :

| Modèle | Mode | Seuil | Taille (MB) | Latence (ms) | ROC-AUC | Accuracy | Sensibilité | Spécificité | F1 (mal.) | F1 macro |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet18 | FP32 | 0,50 | 85,25 | 7,70 | 0,6661 | 0,6096 | 0,6860 | 0,5556 | 0,5930 | 0,6090 |
| MobileNetV3-Small | FP32 | 0,36 | 11,58 | 1,59 | 0,6677 | 0,5253 | 0,9302 | 0,2387 | 0,6190 | 0,4948 |
| EfficientNet-B0 | FP32 | 0,50 | 15,83 | 5,55 | 0,6436 | 0,5904 | 0,6919 | 0,5185 | 0,5833 | 0,5902 |
| ResNet18 | INT8 | 0,50 | 10,69 | 128,52 | 0,5640 | 0,5880 | 0,3721 | 0,7407 | 0,4281 | 0,5530 |
| MobileNetV3-Small | INT8 | 0,36 | 1,58 | 8,91 | 0,4531 | 0,4145 | 1,0000 | 0,0000 | 0,5860 | 0,2930 |
| GoogLeNet | FP32 | 0,50 | 42,71 | 7,43 | 0,4417 | 0,4145 | 1,0000 | 0,0000 | 0,5860 | 0,2930 |

**Principaux constats :**

- **ResNet18 (FP32)** offre le meilleur équilibre global (Accuracy 0,6096, F1 macro 0,6090, ROC-AUC 0,6661).
- **MobileNetV3-Small (FP32)** obtient le meilleur ROC-AUC (0,6677) et la meilleure sensibilité (0,9302), tout en étant **7,36× plus léger** et **4,84× plus rapide** que ResNet18 FP32.
- **La quantification statique INT8 (PTQ)** réduit fortement la taille des fichiers (−86,4 % pour MobileNetV3-Small, −87,5 % pour ResNet18), mais dégrade fortement le ROC-AUC et ralentit l'inférence CPU (**5,60× plus lent** pour MobileNetV3-Small, **16,69× plus lent** pour ResNet18).
- **Audit des probabilités (MobileNetV3-Small INT8, n = 50/classe) :** les classes `benign` et `malignant` partagent exactement la même médiane de probabilité (`p50 = 0,6556`).

---

## 6. Technologies | Technologies utilisées

### English

The project uses the following technologies and libraries:

- Python 3.14
- PyTorch & Torchvision
- ONNX & ONNX Runtime (CPU Execution Provider)
- OpenCV (`cv2`)
- NumPy
- Scikit-learn
- Matplotlib

### Français

Le projet repose sur les technologies et bibliothèques suivantes :

- Python 3.14
- PyTorch et Torchvision
- ONNX et ONNX Runtime (CPU Execution Provider)
- OpenCV (`cv2`)
- NumPy
- Scikit-learn
- Matplotlib

---

## 7. Installation | Installation

### English

**Step 1 — Create a virtual environment**

```bash
python -m venv venv
```

**Step 2 — Activate the environment on Windows PowerShell**

```powershell
.\venv\Scripts\Activate.ps1
```

**Step 3 — Install the required dependencies**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Français

**Étape 1 — Créer un environnement virtuel**

```bash
python -m venv venv
```

**Étape 2 — Activer l'environnement sous Windows PowerShell**

```powershell
.\venv\Scripts\Activate.ps1
```

**Étape 3 — Installer les dépendances nécessaires**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 8. Execution | Exécution du projet

### English

All pipeline stages are managed through `main.py`.

**Train a model (default: warmup 5 epochs, finetune 20 epochs, batch size 16, seed 42):**

```bash
python .\main.py train
```

**Export PyTorch checkpoint to FP32 ONNX:**

```bash
python .\main.py export
```

**Quantize FP32 ONNX model to static INT8 (PTQ):**

```bash
python .\main.py quantize
```

**Evaluate ONNX models on `data/test`:**

```bash
python .\main.py eval
```

**Generate Grad-CAM visualizations:**

```bash
python .\main.py gradcam
```

**Run latency benchmarking:**

```bash
python .\main.py benchmark
```

### Français

Toutes les étapes du pipeline sont pilotées depuis `main.py`.

**Entraîner un modèle (par défaut : warmup 5 époques, finetune 20 époques, batch size 16, seed 42) :**

```bash
python .\main.py train
```

**Exporter un modèle PyTorch vers ONNX FP32 :**

```bash
python .\main.py export
```

**Quantifier un modèle ONNX FP32 en INT8 statique (PTQ) :**

```bash
python .\main.py quantize
```

**Évaluer les modèles ONNX sur `data/test` :**

```bash
python .\main.py eval
```

**Générer les visualisations Grad-CAM :**

```bash
python .\main.py gradcam
```

**Lancer le benchmark de latence CPU :**

```bash
python .\main.py benchmark
```

---

## 9. Evaluation Metrics | Métriques d'évaluation

### English

The models are evaluated using the following metrics:

- ROC-AUC (threshold-independent discrimination)
- Accuracy
- Precision
- Recall / Sensitivity (`malignant` recall)
- Specificity (`benign` recall)
- F1-score (`malignant`) and Macro F1-score
- Confusion Matrix
- Model Storage Size (MB)
- Single-image CPU Inference Latency (ms)

### Français

Les modèles sont évalués à l'aide des métriques suivantes :

- ROC-AUC (pouvoir discriminant indépendant du seuil)
- Exactitude (Accuracy)
- Précision (Precision)
- Rappel / Sensibilité (Recall `malignant`)
- Spécificité (Recall `benign`)
- Score F1 (`malignant`) et Score F1 macro
- Matrice de confusion
- Taille de stockage du modèle (MB)
- Latence d'inférence CPU par image (ms)

---

## 10. Research Scope and Limitations | Portée et limites de la recherche

### English

This project is an academic benchmark for deep learning and Edge AI inference. It is **not** a clinically validated medical device and must **not** be used for diagnostic decisions.

- **Threshold differences:** `MobileNetV3-Small` (FP32 and INT8) was evaluated at threshold `0.36`, whereas `ResNet18`, `EfficientNet-B0`, and `GoogLeNet` were evaluated at threshold `0.50`.
- **Quantization degradation:** Static INT8 PTQ degraded accuracy and increased CPU latency on the tested Windows environment. Quantization-Aware Training (QAT) or mixed-precision quantization is recommended for future work.
- **Hardware dependency:** Latency measurements reflect a single Windows CPU environment and may differ on ARM, NPU, or GPU edge hardware.
- **Grad-CAM:** Heatmaps are qualitative interpretability outputs and do not replace clinically validated lesion segmentation.

### Français

Ce projet constitue un benchmark académique en Deep Learning et inférence Edge AI. Il ne s'agit **pas** d'un dispositif médical validé cliniquement et il ne doit **pas** être utilisé pour des décisions diagnostiques.

- **Différence de seuils :** `MobileNetV3-Small` (FP32 et INT8) a été évalué avec un seuil de `0,36`, tandis que `ResNet18`, `EfficientNet-B0` et `GoogLeNet` ont été évalués avec un seuil de `0,50`.
- **Dégradation INT8 :** la quantification statique PTQ a dégradé le pouvoir discriminant et augmenté la latence CPU sur l'environnement Windows testé. Le QAT (*Quantization-Aware Training*) ou la précision mixte sont recommandés pour les travaux futurs.
- **Dépendance matérielle :** les temps d'inférence reflètent uniquement l'environnement CPU Windows testé et peuvent varier sur des plateformes ARM, NPU ou GPU embarquées.
- **Grad-CAM :** les cartes thermiques fournissent une interprétation qualitative et ne remplacent pas une segmentation clinique validée.

---

## 11. Author and Academic Context | Auteur et contexte académique

**Author:** Zakaria Kalile Mahamat (Student No: `259120696`)  
**Advisor:** Doç. Dr. Özkan İnik  
**University:** Tokat Gaziosmanpaşa University  
**Faculty:** Faculty of Engineering and Architecture  
**Program:** Computer Engineering (M.Sc.)  
**Location & Date:** Tokat, Türkiye — December 2026

**Auteur :** Zakaria Kalile Mahamat (N° étudiant : `259120696`)  
**Directeur / Enseignant :** Doç. Dr. Özkan İnik  
**Université :** Tokat Gaziosmanpaşa Üniversitesi  
**Faculté :** Faculté d'Ingénierie et d'Architecture  
**Programme :** Génie informatique (Master)  
**Lieu et date :** Tokat, Turquie — Décembre 2026

---

**Academic Project | Projet académique**

**Breast Cancer Detection Using Deep Learning and ONNX**

Tokat Gaziosmanpaşa University  
Department of Computer Engineering  
Academic Year 2026–2027
=======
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
>>>>>>> 97039ce76ef0a9a89b1ab9aea5e9a20df63e75bf
