# Detection du Cancer du Sein (CBIS-DDSM) - Benchmark Edge AI, Quantification ONNX INT8 et Grad-CAM

Pipeline modulaire d'apprentissage profond en PyTorch et ONNX Runtime pour la classification binaire (`benign` vs `malignant`) d'images mammographiques issues du jeu de donnees **CBIS-DDSM** (*Curated Breast Imaging Subset of DDSM*), avec analyse comparative des compromis Edge AI (precision clinique, taille disque et latence CPU) et explicabilite visuelle **Grad-CAM**.

- **Auteur :** ZAKARIA KALILE MAHAMAT (Etudiant en Master en Genie Informatique)
- **Encadrement :** Doc. Dr. Ozkan INIK (Tokat Gaziosmanpasa Universitesi)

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