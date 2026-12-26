import argparse
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
import numpy as np


def parse_source(source: str) -> Any:
    return int(source) if source.isdigit() else source


def open_camera(source: Any, width: int = 1280, height: int = 720) -> cv2.VideoCapture:
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    cap: Optional[cv2.VideoCapture] = None

    for backend in backends:
        candidate = (
            cv2.VideoCapture(source, backend)
            if isinstance(source, int)
            else cv2.VideoCapture(source)
        )
        if candidate.isOpened():
            cap = candidate
            break
        candidate.release()

    if cap is None or not cap.isOpened():
        raise RuntimeError(f"Camera error / Erreur camera: {source}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def ensure_output_dir(output_dir: str) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_snapshot(frame: np.ndarray, out_dir: Path, prefix: str = "scan") -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    file_path = out_dir / f"{prefix}_{timestamp}.png"
    cv2.imwrite(str(file_path), frame)
    return file_path


def detect_motion(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    min_area: int,
    diff_threshold: int,
) -> Tuple[bool, list]:
    delta = cv2.absdiff(prev_gray, curr_gray)
    _, thresh = cv2.threshold(delta, diff_threshold, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(thresh, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            x, y, w, h = cv2.boundingRect(cnt)
            boxes.append((x, y, w, h))

    return len(boxes) > 0, boxes


def get_save_button_rect(frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
    btn_w, btn_h = 116, 30
    margin = 12
    x2 = frame_w - margin
    y2 = frame_h - margin
    x1 = max(0, x2 - btn_w)
    y1 = max(0, y2 - btn_h)
    return x1, y1, x2, y2


def draw_rounded_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    radius: int = 8,
    thickness: int = -1,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    r = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))

    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in [(x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)]:
            cv2.circle(img, (cx, cy), r, color, -1)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)


def draw_save_button(
    frame: np.ndarray,
    btn_rect: Tuple[int, int, int, int],
    hover: bool,
    flash_active: bool,
    theme: str = "emerald",
) -> None:
    bx1, by1, bx2, by2 = btn_rect
    palettes = {
        "emerald": ((22, 163, 74), (74, 222, 128), (21, 128, 61)),
        "amber": ((14, 158, 245), (103, 232, 249), (2, 132, 199)),
        "coral": ((68, 68, 239), (254, 202, 202), (185, 28, 28)),
    }
    base_bg, border_fg, hover_bg = palettes.get(theme, palettes["emerald"])
    fill = (16, 185, 129) if flash_active else (hover_bg if hover else base_bg)

    # Ombre legere sous le bouton
    shadow = frame.copy()
    draw_rounded_rect(shadow, (bx1 + 1, by1 + 2), (bx2 + 1, by2 + 2), (8, 12, 10), radius=7, thickness=-1)
    cv2.addWeighted(shadow, 0.45, frame, 0.55, 0, frame)

    # Fond arrondi + bordure nette
    overlay = frame.copy()
    draw_rounded_rect(overlay, (bx1, by1), (bx2, by2), fill, radius=7, thickness=-1)
    alpha = 0.94 if (hover or flash_active) else 0.88
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
    draw_rounded_rect(frame, (bx1, by1), (bx2, by2), border_fg, radius=7, thickness=1)

    # Petit point indicateur + texte centre
    dot_color = (255, 255, 255) if flash_active else (220, 255, 235)
    cv2.circle(frame, (bx1 + 12, (by1 + by2) // 2), 3, dot_color, -1, cv2.LINE_AA)

    label = "Saved / OK" if flash_active else "Save / Enreg"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.40
    thickness = 1
    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
    tx = bx1 + 21 + max(0, ((bx2 - bx1 - 24) - tw) // 2)
    ty = by1 + (by2 - by1 + th) // 2
    cv2.putText(frame, label, (tx, ty), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    motion_detected: bool,
    num_zones: int,
    scan_y: int,
    scan_active: bool,
    fps: float,
    saved_count: int,
    last_saved: str,
    btn_rect: Tuple[int, int, int, int],
    hover: bool,
    flash_active: bool,
    btn_theme: str,
) -> np.ndarray:
    h, w = frame.shape[:2]

    green = (40, 220, 40)
    red = (45, 45, 240)
    blue = (255, 130, 40)
    light_blue = (255, 195, 120)

    if scan_active:
        cv2.line(frame, (0, scan_y), (w, scan_y), green, 2)

    status_text = (
        f"MOUVEMENT / MOTION ({num_zones})"
        if motion_detected
        else "SURVEILLANCE / NO MOTION"
    )
    scan_label = "ACTIF / ON" if scan_active else "PAUSE / OFF"
    meta_text = f"Scanner: {scan_label} | FPS: {fps:.1f} | Saves: {saved_count}"
    saved_text = f"Saved: {last_saved}" if last_saved else ""

    (tw1, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
    (tw2, _), _ = cv2.getTextSize(meta_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    (tw3, _), _ = cv2.getTextSize(saved_text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1) if saved_text else ((0, 0), 0)

    pad_x = 12
    pad_y = 10
    panel_w = min(max(tw1, tw2, tw3) + pad_x * 2, w - 20)
    panel_h = (66 if saved_text else 46) + pad_y

    x0, y0 = 10, 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (14, 18, 16), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), green, 1)
    cv2.line(frame, (x0 + 1, y0 + 4), (x0 + 1, y0 + panel_h - 4), red, 3)

    cv2.putText(frame, status_text, (x0 + pad_x, y0 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, red, 2, cv2.LINE_AA)
    cv2.putText(frame, meta_text, (x0 + pad_x, y0 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, blue, 1, cv2.LINE_AA)
    if saved_text:
        cv2.putText(frame, saved_text, (x0 + pad_x, y0 + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.42, light_blue, 1, cv2.LINE_AA)

    draw_save_button(frame, btn_rect, hover=hover, flash_active=flash_active, theme=btn_theme)
    return frame


def is_window_closed(window_name: str) -> bool:
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Scanner / Motion (FR / EN)")
    parser.add_argument("--source", default="0")
    parser.add_argument("--output-dir", default="scans")
    parser.add_argument("--min-area", type=int, default=1500)
    parser.add_argument("--threshold", type=int, default=25)
    parser.add_argument("--auto-save", action="store_true")
    parser.add_argument("--cooldown", type=float, default=2.0)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--btn-theme", choices=["emerald", "amber", "coral"], default="emerald")
    args = parser.parse_args()

    out_dir = ensure_output_dir(args.output_dir)
    cap = open_camera(parse_source(args.source))

    prev_gray: Optional[np.ndarray] = None
    scan_y = 0
    scan_dir = 1
    scan_active = True
    saved_count = 0
    last_saved = ""
    last_auto_save = 0.0
    flash_until = 0.0
    prev_time = time.perf_counter()
    fps = 0.0

    ui_state = {
        "btn_rect": (0, 0, 0, 0),
        "hover": False,
        "save_requested": False,
    }

    def on_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
        bx1, by1, bx2, by2 = ui_state["btn_rect"]
        inside = bx1 <= x <= bx2 and by1 <= y <= by2
        ui_state["hover"] = inside
        if event == cv2.EVENT_LBUTTONDOWN and inside:
            ui_state["save_requested"] = True

    window_name = "Scanner / Motion"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    green = (40, 220, 40)

    try:
        while True:
            if is_window_closed(window_name):
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            if args.mirror:
                frame = cv2.flip(frame, 1)

            gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)
            motion_detected = False
            boxes = []

            if prev_gray is not None and prev_gray.shape == gray.shape:
                motion_detected, boxes = detect_motion(prev_gray, gray, args.min_area, args.threshold)
            prev_gray = gray

            for (x, y, w, h) in boxes:
                cv2.rectangle(frame, (x, y), (x + w, y + h), green, 2)

            h_frame, w_frame = frame.shape[:2]
            if scan_active:
                scan_y += scan_dir * 6
                if scan_y >= h_frame - 1:
                    scan_y = h_frame - 1
                    scan_dir = -1
                elif scan_y <= 0:
                    scan_y = 0
                    scan_dir = 1

            now = time.perf_counter()
            if args.auto_save and motion_detected and (now - last_auto_save >= args.cooldown):
                saved_path = save_snapshot(frame, out_dir, prefix="motion")
                saved_count += 1
                last_saved = saved_path.name
                last_auto_save = now
                flash_until = now + 0.5
                print(f"Saved / Enregistre: {saved_path}")

            dt = now - prev_time
            prev_time = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)

            btn_rect = get_save_button_rect(w_frame, h_frame)
            ui_state["btn_rect"] = btn_rect

            display = draw_hud(
                frame,
                motion_detected,
                len(boxes),
                scan_y,
                scan_active,
                fps,
                saved_count,
                last_saved,
                btn_rect,
                hover=ui_state["hover"],
                flash_active=(now < flash_until),
                btn_theme=args.btn_theme,
            )
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or is_window_closed(window_name):
                break
            if key in (ord("s"), ord("S")) or ui_state["save_requested"]:
                ui_state["save_requested"] = False
                saved_path = save_snapshot(display, out_dir, prefix="scan_manual")
                saved_count += 1
                last_saved = saved_path.name
                flash_until = time.perf_counter() + 0.5
                print(f"Saved / Enregistre: {saved_path}")
            elif key in (ord("b"), ord("B")):
                scan_active = not scan_active
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
