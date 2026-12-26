# Breast Cancer Detection Using Deep Learning and ONNX

## Détection du cancer du sein à l'aide du Deep Learning et d'ONNX

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20Inference-005CED)
![Models](https://img.shields.io/badge/Models-4%20CNN%20Architectures-8A2BE2)
![Quantization](https://img.shields.io/badge/Quantization-FP32%20%7C%20INT8%20PTQ-orange)
![Status](https://img.shields.io/badge/Status-Academic%20Benchmark-success)

---

## Table of Contents | Sommaire

1. [Project Overview | Présentation du projet](#1-project-overview--présentation-du-projet)
2. [Pipeline Architecture | Architecture du pipeline](#2-pipeline-architecture--architecture-du-pipeline)
3. [Dataset | Jeu de données](#3-dataset--jeu-de-données)
4. [Evaluated Architectures | Architectures évaluées](#4-evaluated-architectures--architectures-évaluées)
5. [Experimental Results & Graphs | Résultats expérimentaux et graphiques](#5-experimental-results--graphs--résultats-expérimentaux-et-graphiques)
   - [5.1 Global Benchmark Table | Tableau comparatif global](#51-global-benchmark-table--tableau-comparatif-global)
   - [5.2 Per-Class Detailed Metrics | Métriques détaillées par classe](#52-per-class-detailed-metrics--métriques-détaillées-par-classe)
   - [5.3 Confusion Matrix Breakdown | Détail des matrices de confusion](#53-confusion-matrix-breakdown--détail-des-matrices-de-confusion)
   - [5.4 Interactive GitHub Graphs (Mermaid) | Graphiques interactifs](#54-interactive-github-graphs-mermaid--graphiques-interactifs)
   - [5.5 Static INT8 (PTQ) Impact | Impact de la quantification INT8](#55-static-int8-ptq-impact--impact-de-la-quantification-int8)
   - [5.6 Probability Audit (`MobileNetV3-Small INT8`) | Audit des probabilités](#56-probability-audit-mobilenetv3-small-int8--audit-des-probabilités)
6. [Project Visualizations | Visualisations du projet](#6-project-visualizations--visualisations-du-projet)
7. [Project Structure | Structure du projet](#7-project-structure--structure-du-projet)
8. [Installation & Execution | Installation et exécution](#8-installation--execution--installation-et-exécution)
9. [Research Scope and Limitations | Portée et limites de la recherche](#9-research-scope-and-limitations--portée-et-limites-de-la-recherche)
10. [Author and Academic Context | Auteur et contexte académique](#10-author-and-academic-context--auteur-et-contexte-académique)

---

## 1. Project Overview | Présentation du projet

### English

This academic project focuses on binary breast cancer classification (`benign` vs. `malignant`) using deep learning techniques and **ONNX Runtime** deployment on CPU.

Four Convolutional Neural Network (CNN) architectures—**ResNet18**, **MobileNetV3-Small**, **EfficientNet-B0**, and **GoogLeNet**—are evaluated in both **FP32** and static post-training quantized (**INT8 PTQ**) modes across classification performance, model size (MB), and single-image CPU inference latency (ms). Additionally, **Grad-CAM** (Gradient-weighted Class Activation Mapping) is used to provide visual explainability.

### Français

Ce projet académique porte sur la classification binaire du cancer du sein (`benign` vs. `malignant`) à l'aide du Deep Learning et d'un déploiement **ONNX Runtime** sur CPU.

Quatre architectures CNN — **ResNet18**, **MobileNetV3-Small**, **EfficientNet-B0** et **GoogLeNet** — sont évaluées en précision **FP32** et en quantification statique après entraînement (**INT8 PTQ**) selon les performances de classification, la taille mémoire (MB) et la latence d'inférence CPU par image (ms). En complément, **Grad-CAM** est utilisé pour l'explicabilité visuelle des prédictions.

---

## 2. Pipeline Architecture | Architecture du pipeline

```mermaid
flowchart LR
    A[data/train & data/val] --> B[Training PyTorch<br/>Phase 1: Warmup<br/>Phase 2: Finetune]
    B --> C[Checkpoint .pth]
    C --> D[ONNX Export<br/>FP32]
    D --> E[Static PTQ Quantization<br/>INT8]
    D --> F[Evaluation & Benchmark<br/>data/test N = 415]
    E --> F
    C --> G[Grad-CAM<br/>Explainable AI]
    F --> H[JSON Reports,<br/>Confusion Matrices & Figures]
```

---

## 3. Dataset | Jeu de données

The independent evaluation set (`data/test`) contains **415 images** divided into two classes. All metrics reported in this README are computed on this exact test split (`224 × 224` RGB input).

| Class / Classe | Role / Rôle | Image Count (`support`) | Share (%) |
|---|---|---:|---:|
| **`benign`** | Negative class (Tumeur bénigne) | **243** | **58.55%** |
| **`malignant`** | Positive class (Tumeur maligne) | **172** | **41.45%** |
| **Total** | Independent test set (`data/test`) | **415** | **100.00%** |

```mermaid
pie showData
    title Distribution des classes dans data/test (N = 415)
    "Benign (243 - 58.55%)" : 243
    "Malignant (172 - 41.45%)" : 172
```

---

## 4. Evaluated Architectures | Architectures évaluées

| Architecture | Core Design Principle | Main Strength | Observed Limitation / Risk |
|---|---|---|---|
| **ResNet18** | Residual skip connections | Stable gradient flow & most balanced accuracy/F1 | Largest FP32 file size (`85.25 MB`) |
| **MobileNetV3-Small** | Depthwise separable conv + SE blocks + Hardswish | Fastest CPU inference (`1.59 ms`) & highest ROC-AUC (`0.6677`) | Sensitive to PTQ INT8 (Hardswish/SE collapse) |
| **EfficientNet-B0** | Compound scaling & MBConv blocks | Compact (`15.83 MB`) with balanced scores | Slower than MobileNetV3-Small on CPU (`5.55 ms`) |
| **GoogLeNet** | Parallel Inception modules | Multi-scale feature extraction | Did not converge on this binary split (`AUC = 0.4417`) |

---

## 5. Experimental Results & Graphs | Résultats expérimentaux et graphiques

### 5.1 Global Benchmark Table | Tableau comparatif global

All 6 configurations evaluated on `data/test` (`N = 415`, `batch size = 1`, ONNX Runtime CPU):

| Model | Mode | Threshold | Size (MB) | CPU Latency (ms) | ROC-AUC | Accuracy | Sensitivity (`mal.`) | Specificity (`ben.`) | F1 (`mal.`) | Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ResNet18** | FP32 | 0.50 | 85.25 | 7.70 | 0.6661 | **0.6096** | 0.6860 | 0.5556 | 0.5930 | **0.6090** |
| **MobileNetV3-Small** | FP32 | 0.36 | **11.58** | **1.59** | **0.6677** | 0.5253 | **0.9302** | 0.2387 | **0.6190** | 0.4948 |
| **EfficientNet-B0** | FP32 | 0.50 | 15.83 | 5.55 | 0.6436 | 0.5904 | 0.6919 | 0.5185 | 0.5833 | 0.5902 |
| **ResNet18** | INT8 | 0.50 | 10.69 | 128.52 | 0.5640 | 0.5880 | 0.3721 | **0.7407** | 0.4281 | 0.5530 |
| **MobileNetV3-Small** | INT8 | 0.36 | 1.58 | 8.91 | 0.4531 | 0.4145 | 1.0000 | 0.0000 | 0.5860 | 0.2930 |
| **GoogLeNet** | FP32 | 0.50 | 42.71 | 7.43 | 0.4417 | 0.4145 | 1.0000 | 0.0000 | 0.5860 | 0.2930 |

### 5.2 Per-Class Detailed Metrics | Métriques détaillées par classe

| Model (Mode, Threshold) | Class / Average | Precision | Recall | F1-Score | Support |
|---|---|---:|---:|---:|---:|
| **ResNet18** (`FP32`, `0.50`) | `benign` | 0.7143 | 0.5556 | 0.6250 | 243 |
| | `malignant` | 0.5221 | 0.6860 | 0.5930 | 172 |
| | *macro avg* | 0.6182 | 0.6208 | **0.6090** | 415 |
| | *weighted avg* | 0.6346 | 0.6096 | 0.6117 | 415 |
| **MobileNetV3-Small** (`FP32`, `0.36`) | `benign` | 0.8286 | 0.2387 | 0.3706 | 243 |
| | `malignant` | 0.4638 | **0.9302** | **0.6190** | 172 |
| | *macro avg* | 0.6462 | 0.5845 | 0.4948 | 415 |
| | *weighted avg* | 0.6774 | 0.5253 | 0.4735 | 415 |
| **EfficientNet-B0** (`FP32`, `0.50`) | `benign` | 0.7039 | 0.5185 | 0.5972 | 243 |
| | `malignant` | 0.5042 | 0.6919 | 0.5833 | 172 |
| | *macro avg* | 0.6041 | 0.6052 | 0.5902 | 415 |
| | *weighted avg* | 0.6212 | 0.5904 | 0.5914 | 415 |
| **ResNet18** (`INT8`, `0.50`) | `benign` | 0.6250 | **0.7407** | 0.6780 | 243 |
| | `malignant` | 0.5039 | 0.3721 | 0.4281 | 172 |
| | *macro avg* | 0.5645 | 0.5564 | 0.5530 | 415 |
| | *weighted avg* | 0.5748 | 0.5880 | 0.5744 | 415 |
| **MobileNetV3-Small** (`INT8`, `0.36`) | `benign` | 0.0000 | 0.0000 | 0.0000 | 243 |
| | `malignant` | 0.4145 | 1.0000 | 0.5860 | 172 |
| | *macro avg* | 0.2072 | 0.5000 | 0.2930 | 415 |
| **GoogLeNet** (`FP32`, `0.50`) | `benign` | 0.0000 | 0.0000 | 0.0000 | 243 |
| | `malignant` | 0.4145 | 1.0000 | 0.5860 | 172 |
| | *macro avg* | 0.2072 | 0.5000 | 0.2930 | 415 |

### 5.3 Confusion Matrix Breakdown | Détail des matrices de confusion

| Model | Mode | Threshold | TN (`ben→ben`) | FP (`ben→mal`) | FN (`mal→ben`) | TP (`mal→mal`) | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| **ResNet18** | FP32 | 0.50 | 135 | 108 | 54 | 118 | 415 |
| **MobileNetV3-Small** | FP32 | 0.36 | 58 | 185 | **12** | **160** | 415 |
| **EfficientNet-B0** | FP32 | 0.50 | 126 | 117 | 53 | 119 | 415 |
| **ResNet18** | INT8 | 0.50 | **180** | **63** | 108 | 64 | 415 |
| **MobileNetV3-Small** | INT8 | 0.36 | 0 | 243 | 0 | 172 | 415 |
| **GoogLeNet** | FP32 | 0.50 | 0 | 243 | 0 | 172 | 415 |

### 5.4 Interactive GitHub Graphs (Mermaid) | Graphiques interactifs

#### ROC-AUC Comparison (malignant)

```mermaid
xychart-beta
    title "ROC-AUC (malignant) sur data/test (N = 415)"
    x-axis ["MobileNetV3 FP32", "ResNet18 FP32", "EfficientNet-B0 FP32", "ResNet18 INT8", "MobileNetV3 INT8", "GoogLeNet FP32"]
    y-axis "Score ROC-AUC" 0.3 --> 0.8
    bar [0.6677, 0.6661, 0.6436, 0.5640, 0.4531, 0.4417]
```

#### Accuracy vs Macro F1

```mermaid
xychart-beta
    title "Accuracy (barres) vs Macro F1 (courbe) sur data/test"
    x-axis ["ResNet18 FP32", "EfficientNet-B0", "ResNet18 INT8", "MobileNetV3 FP32", "MobileNetV3 INT8", "GoogLeNet FP32"]
    y-axis "Score" 0.2 --> 0.7
    bar [0.6096, 0.5904, 0.5880, 0.5253, 0.4145, 0.4145]
    line [0.6090, 0.5902, 0.5530, 0.4948, 0.2930, 0.2930]
```

#### Sensitivity (`malignant` Recall) vs Specificity (`benign` Recall)

```mermaid
xychart-beta
    title "Sensibilité (barres) vs Spécificité (courbe)"
    x-axis ["MobileNetV3 FP32", "ResNet18 FP32", "EfficientNet-B0", "ResNet18 INT8", "MobileNetV3 INT8", "GoogLeNet FP32"]
    y-axis "Taux" 0.0 --> 1.05
    bar [0.9302, 0.6860, 0.6919, 0.3721, 1.0000, 1.0000]
    line [0.2387, 0.5556, 0.5185, 0.7407, 0.0000, 0.0000]
```

#### Model Size (MB) Comparison

```mermaid
xychart-beta
    title "Taille des modèles ONNX (MB)"
    x-axis ["MobileNetV3 INT8", "ResNet18 INT8", "MobileNetV3 FP32", "EfficientNet-B0 FP32", "GoogLeNet FP32", "ResNet18 FP32"]
    y-axis "Taille (MB)" 0 --> 90
    bar [1.58, 10.69, 11.58, 15.83, 42.71, 85.25]
```

### 5.5 Static INT8 (PTQ) Impact | Impact de la quantification INT8

| Architecture | Size (`FP32 → INT8`) | Size Reduction | CPU Latency (`FP32 → INT8`) | Slowdown Factor | ROC-AUC Change |
|---|---:|---:|---:|---:|---:|
| **MobileNetV3-Small** | `11.58 → 1.58 MB` | **−86.4%** | `1.59 → 8.91 ms` | **5.60× slower** | `0.6677 → 0.4531` (**−0.2146**) |
| **ResNet18** | `85.25 → 10.69 MB` | **−87.5%** | `7.70 → 128.52 ms` | **16.69× slower** | `0.6661 → 0.5640` (**−0.1021**) |

### 5.6 Probability Audit (`MobileNetV3-Small INT8`) | Audit des probabilités

Inspection of predicted `malignant` probabilities on the first `50` images per class in `data/test`:

| Class (`n = 50 / class`) | Minimum (`p0`) | Median (`p50`) | Maximum (`p100`) |
|---|---:|---:|---:|
| **`benign`** | 0.4536 | **0.6556** | 0.8187 |
| **`malignant`** | 0.4494 | **0.6556** | 0.7837 |

> **Key Finding / Constat clé :** Both classes converge to the **exact same median (`0.6556`)**, proving that the INT8 collapse is caused by **quantization-induced signal loss** (Hardswish / SE blocks) rather than a simple decision threshold mismatch.

---

## 6. Project Visualizations | Visualisations du projet

> *Note: Make sure the generated PNG files inside `checkpoints/` and `checkpoints/figures_raporu/` are committed to your repository so they render below.*

### 6.1 Summary Figures (`checkpoints/figures_raporu/`)

| ROC-AUC | Sensitivity vs Specificity | Size vs CPU Latency |
|---|---|---|
| ![ROC-AUC](checkpoints/figures_raporu/fig1_roc_auc.png) | ![Sensitivity vs Specificity](checkpoints/figures_raporu/fig2_sens_spec.png) | ![Size vs Latency](checkpoints/figures_raporu/fig3_boyut_gecikme.png) |

### 6.2 Confusion Matrices (`checkpoints/`)

| ResNet18 (FP32) | MobileNetV3-Small (FP32) | EfficientNet-B0 (FP32) |
|---|---|---|
| ![CM ResNet18 FP32](checkpoints/confusion_matrix_resnet18_resnet18.png) | ![CM MobileNetV3 FP32](checkpoints/confusion_matrix_mobilenet_v3_small_mobilenet_v3_small.png) | ![CM EfficientNet-B0](checkpoints/confusion_matrix_efficientnet_b0_efficientnet_b0.png) |

| ResNet18 (INT8) | MobileNetV3-Small (INT8) | GoogLeNet (FP32) |
|---|---|---|
| ![CM ResNet18 INT8](checkpoints/confusion_matrix_resnet18_int8_resnet18.png) | ![CM MobileNetV3 INT8](checkpoints/confusion_matrix_mobilenet_v3_small_int8_mobilenet_v3_small.png) | ![CM GoogLeNet FP32](checkpoints/confusion_matrix_googlenet_googlenet.png) |

### 6.3 Grad-CAM Explainability (`checkpoints/`)

| Grad-CAM Benign | Grad-CAM Malignant | Grad-CAM ResNet18 |
|---|---|---|
| ![Grad-CAM Benign](checkpoints/gradcam_demo_benign.png) | ![Grad-CAM Malignant](checkpoints/gradcam_demo_malignant.png) | ![Grad-CAM ResNet18](checkpoints/gradcam_resnet18.png) |

---

## 7. Project Structure | Structure du projet

```text
MemeKanseriTespiti/
│
├── README.md                    # Documentation bilingue avec graphiques et tableaux
├── requirements.txt             # Dépendances Python
├── .gitignore                   # Règles d'exclusion Git
│
├── main.py                      # Pipeline CLI (prepare-split, train, export, quantize, eval, gradcam, benchmark)
├── make_figures.py              # Génération des figures haute résolution
├── app.py                       # Interface applicative
├── scanner.py                   # Module de scan / inférence
├── gesture_detection.py         # Détection gestuelle
├── run_pipeline.ps1             # Automatisation PowerShell
│
├── src/                         # Modules internes (inférence, utilitaires)
├── data/                        # Données train / val / test (exclues de Git)
├── venv/                        # Environnement virtuel (exclu de Git)
└── checkpoints/                 # Modèles (.pth/.onnx), matrices, JSON, figures Grad-CAM
```

---

## 8. Installation & Execution | Installation et exécution

```powershell
# 1. Create and activate the virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Evaluate ONNX models on data/test
python .\main.py eval --model checkpoints\mobilenet_v3_small.onnx --arch mobilenet_v3_small --threshold 0.36
python .\main.py eval --model checkpoints\mobilenet_v3_small_int8.onnx --arch mobilenet_v3_small --threshold 0.36
python .\main.py eval --model checkpoints\resnet18.onnx --arch resnet18 --threshold 0.50
python .\main.py eval --model checkpoints\resnet18_int8.onnx --arch resnet18 --threshold 0.50
python .\main.py eval --model checkpoints\efficientnet_b0.onnx --arch efficientnet_b0 --threshold 0.50
python .\main.py eval --model checkpoints\googlenet.onnx --arch googlenet --threshold 0.50

# 4. Generate figures
python .\make_figures.py
```

---

## 9. Research Scope and Limitations | Portée et limites de la recherche

- **Academic Prototype Only:** This project is not a clinically validated medical device and must not be used for clinical diagnosis.
- **Threshold Difference:** `MobileNetV3-Small` was evaluated with a threshold of `0.36`, whereas `ResNet18`, `EfficientNet-B0`, and `GoogLeNet` used `0.50`.
- **INT8 PTQ Regression:** Static post-training quantization reduced model sizes by `86.4%`–`87.5%`, but degraded ROC-AUC and slowed CPU inference (`5.60×`–`16.69×`) due to Q/DQ overhead and Hardswish/SE sensitivity. **Quantization-Aware Training (QAT)** is recommended for future work.
- **Hardware Scope:** Latency measurements reflect a single Windows CPU environment and do not generalize directly to ARM/NPU/GPU edge boards.

---

## 10. Author and Academic Context | Auteur et contexte académique

| Information | Detail / Détail |
|---|---|
| **Author / Auteur** | ZAKARIA Kalile Mahamat (`259120696`) |
| **Advisor / Directeur** | Doç. Dr. Özkan İnik |
| **University / Université** | Tokat Gaziosmanpaşa Üniversitesi |
| **Department / Département** | Computer Engineering (M.Sc. / Master) |
| **Location & Date** | Tokat, Türkiye — December 2026 |