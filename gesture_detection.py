import argparse
from pathlib import Path
import time
import cv2

from src.inference import EdgeClassifier


def run_scanner(model_path: Path, arch: str, source: str | int, img_size: int) -> None:
    clf = EdgeClassifier(model_path, arch=arch, img_size=img_size)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la source vidéo : {source}")

    scan_active = True
    prev_t = time.perf_counter()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.perf_counter()
        dt = now - prev_t
        prev_t = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        display = frame.copy()
        if scan_active:
            res = clf.predict_frame(frame)
            text = f"{res['label']} ({float(res['confidence'])*100:.1f}%) | {float(res['latency_ms']):.1f} ms"
        else:
            text = "Scan en pause [Appuyez sur 's' pour reprendre]"

        cv2.putText(display, f"{text} | FPS: {fps:.1f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Edge Med-Imaging Scanner", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            scan_active = not scan_active

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scanner vidéo temps réel OpenCV + EdgeClassifier")
    parser.add_argument("--model", required=True, help="Chemin vers un modèle .onnx ou .pth")
    parser.add_argument("--arch", default="efficientnet_b0")
    parser.add_argument("--source", default="0", help="Index caméra (0) ou chemin vidéo")
    parser.add_argument("--img-size", type=int, default=224)
    args = parser.parse_args()

    src: str | int = int(args.source) if args.source.isdigit() else args.source
    run_scanner(Path(args.model), args.arch, src, args.img_size)