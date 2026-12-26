from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

out_dir = Path("checkpoints/figures_raporu")
out_dir.mkdir(parents=True, exist_ok=True)
plt.rcParams["figure.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

models = [
    "MobileNetV3-Small\n(FP32)",
    "ResNet18\n(FP32)",
    "EfficientNet-B0\n(FP32)",
    "ResNet18\n(INT8)",
    "MobileNetV3-Small\n(INT8)",
    "GoogLeNet\n(FP32)",
]
auc = [0.6677, 0.6661, 0.6436, 0.5640, 0.4531, 0.4417]
sens = [0.9302, 0.6860, 0.6919, 0.3721, 1.0000, 1.0000]
spec = [0.2387, 0.5556, 0.5185, 0.7407, 0.0000, 0.0000]
size_mb = [11.58, 85.25, 15.83, 10.69, 1.58, 42.71]
lat_ms = [1.59, 7.70, 5.55, 128.52, 8.91, 7.43]

# 1. ROC-AUC
fig, ax = plt.subplots(figsize=(9, 4.8))
bars = ax.barh(models[::-1], auc[::-1], color="#1f77b4")
ax.axvline(0.5, linestyle="--", color="#888888", linewidth=1, label="Rastgele (0.50)")
ax.set_xlabel("ROC-AUC (malignant)")
ax.set_title("data/test (N=415) ROC-AUC Karşılaştırması")
ax.set_xlim(0, 0.8)
for b in bars:
    w = b.get_width()
    ax.text(w + 0.012, b.get_y() + b.get_height()/2, f"{w:.4f}", va="center", fontsize=9)
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(out_dir / "fig1_roc_auc.png")
plt.close()

# 2. Duyarlılık vs Özgüllük
x = np.arange(len(models))
width = 0.36
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(x - width/2, sens, width, label="Duyarlılık (Recall malignant)")
ax.bar(x + width/2, spec, width, label="Özgüllük (Recall benign)")
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=15, ha="right")
ax.set_ylabel("Oran")
ax.set_ylim(0, 1.15)
ax.set_title("Sınıf Bazında Duyarlılık ve Özgüllük (data/test)")
ax.legend()
plt.tight_layout()
plt.savefig(out_dir / "fig2_sens_spec.png")
plt.close()

# 3. Boyut vs CPU Gecikmesi (balon = ROC-AUC)
fig, ax = plt.subplots(figsize=(8.8, 5.2))
sc = ax.scatter(size_mb, lat_ms, s=[a * 450 for a in auc], alpha=0.8)
ax.set_yscale("log")
ax.set_xlabel("Model Boyutu (MB)")
ax.set_ylabel("CPU Gecikmesi (ms, log ölçek)")
ax.set_title("Boyut - Gecikme Dengesi (Balon Boyutu = ROC-AUC)")
for label, sx, ly in zip(models, size_mb, lat_ms):
    ax.annotate(label.replace("\n", " "), (sx, ly), textcoords="offset points", xytext=(6, 4), fontsize=8)
plt.tight_layout()
plt.savefig(out_dir / "fig3_boyut_gecikme.png")
plt.close()
print("Kaydedildi:", out_dir)