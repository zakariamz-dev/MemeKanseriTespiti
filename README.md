# Breast Cancer Detection Using Deep Learning and ONNX

## Detection du cancer du sein par Deep Learning et ONNX

---

## 1. Results Summary | Resume des resultats (`data/test`, N = 415)

| Model | Precision | Threshold | Size (MB) | Latency (ms) | ROC-AUC | Accuracy | Benign Recall | Malignant Recall | Malignant F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Small | FP32 | 0.36 | 11.58 | 1.59 | 0.6677 | 52.53% | 23.87% | 93.02% | 0.6190 |
| MobileNetV3-Small | INT8 | 0.36 | 1.58 | 8.91 | 0.4531 | 41.45% | 0.00% | 100.00% | 0.5860 |
| ResNet18 | FP32 | 0.50 | 85.25 | 7.70 | 0.6661 | 60.96% | 55.56% | 68.60% | 0.5930 |
| ResNet18 | INT8 | 0.50 | 10.69 | 128.52 | 0.5640 | 58.80% | 74.07% | 37.21% | 0.4281 |
| GoogLeNet | FP32 | 0.50 | 42.71 | 7.43 | 0.4417 | 41.45% | 0.00% | 100.00% | 0.5860 |
| EfficientNet-B0 | FP32 | 0.50 | 15.83 | 5.55 | 0.6436 | 59.04% | 51.85% | 69.19% | 0.5833 |

---

## 2. Figures and Confusion Matrices | Graphiques et matrices de confusion

### Comparative Charts | Graphiques comparatifs

| ROC-AUC | Sensitivity vs Specificity | Size vs Latency |
|---|---|---|
| ![ROC-AUC](checkpoints/figures_raporu/fig1_roc_auc.png) | ![Sensitivity vs Specificity](checkpoints/figures_raporu/fig2_sens_spec.png) | ![Size vs Latency](checkpoints/figures_raporu/fig3_boyut_gecikme.png) |

### Confusion Matrices | Matrices de confusion

| MobileNetV3-Small (FP32) | MobileNetV3-Small (INT8) | ResNet18 (FP32) |
|---|---|---|
| ![MobileNet FP32](checkpoints/confusion_matrix_mobilenet_v3_small_mobilenet_v3_small.png) | ![MobileNet INT8](checkpoints/confusion_matrix_mobilenet_v3_small_int8_mobilenet_v3_small.png) | ![ResNet18 FP32](checkpoints/confusion_matrix_resnet18_resnet18.png) |

| ResNet18 (INT8) | GoogLeNet (FP32) | EfficientNet-B0 (FP32) |
|---|---|---|
| ![ResNet18 INT8](checkpoints/confusion_matrix_resnet18_int8_resnet18.png) | ![GoogLeNet FP32](checkpoints/confusion_matrix_googlenet_googlenet.png) | ![EfficientNet-B0 FP32](checkpoints/confusion_matrix_efficientnet_b0_efficientnet_b0.png) |
