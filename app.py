import json
from pathlib import Path
import cv2
import numpy as np
import streamlit as st

from src.inference import EdgeClassifier

st.set_page_config(page_title="Edge Med-Imaging Classifier", layout="wide")
st.title("Classification d'Imagerie Médicale (Edge AI + Grad-CAM)")

ckpt_files = sorted(Path("checkpoints").glob("*.*"))
valid_models = [p for p in ckpt_files if p.suffix.lower() in {".onnx", ".pth", ".pt"}]

if not valid_models:
    st.warning("Aucun modèle trouvé dans `checkpoints/`. Lancez d'abord `python main.py train` puis `export`.")
    st.stop()

selected_model = st.selectbox("Modèle (`checkpoints/`)", valid_models, format_func=lambda p: p.name)
arch = st.selectbox("Architecture", ["efficientnet_b0", "mobilenet_v3_small", "googlenet", "resnet18"])

default_th = 0.5
meta_path = Path("checkpoints") / f"{arch}_meta.json"
if meta_path.exists():
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    default_th = float(meta.get("best_threshold", 0.5))

threshold = st.slider("Seuil de décision (`malignant`)", min_value=0.10, max_value=0.90, value=float(np.clip(default_th, 0.10, 0.90)), step=0.01)
show_gradcam = st.checkbox("Afficher Grad-CAM (explicabilité visuelle)", value=True)

uploaded = st.file_uploader("Charger une image (échographie / mammographie)", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])

if uploaded is not None:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    frame_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    clf = EdgeClassifier(selected_model, arch=arch, pos_threshold=threshold)
    result = clf.predict_frame(frame_bgr, with_gradcam=show_gradcam)

    cols = st.columns(3 if (show_gradcam and result["gradcam_bgr"] is not None) else 2)
    with cols[0]:
        st.image(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), caption="Image originale", use_container_width=True)

    if show_gradcam and result["gradcam_bgr"] is not None:
        with cols[1]:
            cam_rgb = cv2.cvtColor(result["gradcam_bgr"], cv2.COLOR_BGR2RGB)
            st.image(cam_rgb, caption=f"Grad-CAM ({result['label']})", use_container_width=True)
        info_col = cols[2]
    else:
        info_col = cols[1]
        if show_gradcam and result["gradcam_bgr"] is None:
            st.info("Grad-CAM nécessite un checkpoint `.pth` (ou un fichier `.pth` du même nom à côté du `.onnx` dans `checkpoints/`).")

    with info_col:
        st.metric("Prédiction", str(result["label"]))
        st.metric("Confiance", f"{float(result['confidence']) * 100:.2f} %")
        st.metric("Latence d'inférence", f"{float(result['latency_ms']):.2f} ms")
        st.json(result["probabilities"])