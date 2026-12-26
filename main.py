import argparse
import json
from pathlib import Path
import random
import shutil

import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

from src.inference import (
    EdgeClassifier,
    build_pytorch_arch,
    get_eval_transform,
    get_train_transform,
    preprocess_bgr_frame,
)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class FolderCalibrationReader(CalibrationDataReader):
    """Provides unlabeled real images to calibrate INT8 static quantization.
    Fournit des images réelles (sans labels) pour calibrer la quantification statique INT8.
    """

    def __init__(self, img_paths: list[Path], input_name: str, img_size: int = 224) -> None:
        self.input_name = input_name
        self._samples = []
        for p in img_paths:
            frame = cv2.imread(str(p))
            if frame is not None:
                self._samples.append({self.input_name: preprocess_bgr_frame(frame, img_size=img_size)})
        self._iter = iter(self._samples)

    def get_next(self):
        return next(self._iter, None)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_trainable_phase(model: nn.Module, arch: str, phase: str) -> None:
    """phase='warmup': trains only the classification head; phase='finetune': unfreezes deep blocks.
    phase='warmup' : entraîne uniquement la tête ; phase='finetune' : dégèle les blocs profonds.
    """
    arch = arch.lower()
    for p in model.parameters():
        p.requires_grad = False

    if arch == "resnet18":
        for p in model.fc.parameters():
            p.requires_grad = True
        if phase == "finetune":
            for p in model.layer4.parameters():
                p.requires_grad = True
    elif arch == "googlenet":
        for p in model.fc.parameters():
            p.requires_grad = True
        if phase == "finetune" and hasattr(model, "inception5b"):
            for p in model.inception5b.parameters():
                p.requires_grad = True
    elif arch in ("mobilenet_v3_small", "efficientnet_b0"):
        for p in model.classifier.parameters():
            p.requires_grad = True
        if phase == "finetune" and hasattr(model, "features"):
            for p in model.features[-2:].parameters():
                p.requires_grad = True


def collect_probs_and_targets(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pos_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list, targets_list = [], []
    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.to(device, non_blocking=True)
            logits = model(imgs)
            probs = torch.softmax(logits, dim=1)[:, pos_idx].cpu().numpy()
            probs_list.append(probs)
            targets_list.append(targets.numpy())
    return np.concatenate(probs_list), np.concatenate(targets_list)


def find_best_threshold(
    y_true: np.ndarray,
    y_prob_pos: np.ndarray,
    pos_idx: int,
    min_recall: float = 0.65,
) -> tuple[float, float, float]:
    """Finds a threshold maximizing F1 while targeting a minimum recall on the positive class.
    Recherche un seuil maximisant le F1 tout en ciblant un rappel minimum sur la classe positive.
    """
    y_bin = (y_true == pos_idx).astype(int)
    best_th = 0.5
    best_f1 = -1.0
    best_rec = 0.0

    for th in np.linspace(0.15, 0.85, 71):
        y_pred_bin = (y_prob_pos >= th).astype(int)
        rec = float(recall_score(y_bin, y_pred_bin, zero_division=0))
        f1 = float(f1_score(y_bin, y_pred_bin, zero_division=0))
        if rec >= min_recall and f1 > best_f1:
            best_f1 = f1
            best_rec = rec
            best_th = float(th)

    if best_f1 < 0.0:
        for th in np.linspace(0.15, 0.85, 71):
            y_pred_bin = (y_prob_pos >= th).astype(int)
            rec = float(recall_score(y_bin, y_pred_bin, zero_division=0))
            f1 = float(f1_score(y_bin, y_pred_bin, zero_division=0))
            score = 0.5 * rec + 0.5 * f1
            if score > best_f1:
                best_f1 = score
                best_rec = rec
                best_th = float(th)

    return best_th, best_rec, best_f1


def save_confusion_matrix_artifacts(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
    output_dir: Path,
    model_tag: str,
    threshold: float,
    roc_auc: float,
) -> tuple[Path, Path]:
    """Generates and saves raw/normalized confusion matrices (300 DPI) and a JSON summary.
    Génère et sauvegarde la matrice de confusion (brute + normalisée, 300 DPI) et un résumé JSON.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    labels_idx = list(range(len(class_names)))

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels_idx)
    cm_norm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels_idx, normalize="true")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)

    disp_raw = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp_raw.plot(ax=axes[0], cmap="Blues", colorbar=False, values_format="d")
    axes[0].set_title(f"Counts / Effectifs (threshold={threshold:.2f})")

    disp_norm = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=class_names)
    disp_norm.plot(ax=axes[1], cmap="Blues", colorbar=False, values_format=".2f")
    axes[1].set_title("Row-Normalized Recall / Rappel normalisé")

    fig.suptitle(
        f"CBIS-DDSM Test Confusion Matrix — {model_tag} (AUC={roc_auc:.4f})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()

    fig_path = output_dir / f"confusion_matrix_{model_tag}.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    summary = {
        "model_tag": model_tag,
        "threshold": float(threshold),
        "roc_auc": float(roc_auc),
        "support_total": int(cm.sum()),
        "confusion_matrix": cm.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "sensitivity_recall_positive": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "specificity_negative": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
    }
    json_path = output_dir / f"eval_summary_{model_tag}.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return fig_path, json_path


def eval_onnx_on_test(
    onnx_path: Path,
    arch: str,
    img_size: int,
    threshold: float,
    positive_class: str,
) -> dict:
    test_dir = Path("data/test")
    clf = EdgeClassifier(
        onnx_path,
        arch=arch,
        img_size=img_size,
        pos_threshold=threshold,
        positive_class=positive_class,
    )

    y_true, y_pred, y_prob_pos, latencies = [], [], [], []
    for class_idx, class_name in enumerate(clf.class_names):
        class_folder = test_dir / class_name
        if not class_folder.exists():
            continue
        for img_path in sorted(class_folder.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
                continue
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            res = clf.predict_frame(frame)
            y_true.append(class_idx)
            y_pred.append(clf.class_names.index(str(res["label"])))
            pos_key = clf.class_names[clf.pos_idx]
            y_prob_pos.append(res["probabilities"][pos_key])
            latencies.append(float(res["latency_ms"]))

    acc = float((np.array(y_true) == np.array(y_pred)).mean()) if y_true else 0.0
    y_bin = [1 if y == clf.pos_idx else 0 for y in y_true]
    rec_pos = float(recall_score(y_bin, [1 if p == clf.pos_idx else 0 for p in y_pred], zero_division=0)) if y_true else 0.0
    f1_pos = float(f1_score(y_bin, [1 if p == clf.pos_idx else 0 for p in y_pred], zero_division=0)) if y_true else 0.0
    auc = float(roc_auc_score(y_bin, y_prob_pos)) if len(set(y_bin)) > 1 else 0.5
    mean_lat = float(np.mean(latencies)) if latencies else 0.0

    # Includes associated .onnx.data file size to reflect actual FP32 footprint
    # Inclut la taille d'un éventuel fichier .onnx.data associé pour refléter l'empreinte FP32 réelle
    total_bytes = onnx_path.stat().st_size if onnx_path.exists() else 0
    ext_data = Path(f"{onnx_path}.data")
    if ext_data.exists():
        total_bytes += ext_data.stat().st_size
    size_mb = total_bytes / (1024 * 1024)

    return {
        "accuracy": acc,
        "recall_pos": rec_pos,
        "f1_pos": f1_pos,
        "roc_auc": auc,
        "latency_ms": mean_lat,
        "size_mb": size_mb,
        "y_true": y_true,
        "y_pred": y_pred,
        "class_names": clf.class_names,
    }


def cmd_prepare_split(args: argparse.Namespace) -> None:
    """Creates data/val (default 15% of data/train) if data/val does not exist yet.
    Crée data/val (par défaut 15% de data/train) si data/val n'existe pas encore.
    """
    set_seed(args.seed)
    data_dir = Path("data")
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    if val_dir.exists() and any(val_dir.rglob("*")):
        print("data/val already exists and is not empty. No changes made. / Le dossier data/val existe déjà et n'est pas vide. Aucune modification effectuée.")
        return

    moved_total = 0
    for class_dir in sorted(train_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        files = [f for f in sorted(class_dir.iterdir()) if f.is_file() and f.suffix.lower() in IMG_EXTS]
        random.shuffle(files)
        n_val = max(1, int(len(files) * args.val_ratio))
        target_class_dir = val_dir / class_dir.name
        target_class_dir.mkdir(parents=True, exist_ok=True)
        for f in files[:n_val]:
            shutil.move(str(f), str(target_class_dir / f.name))
            moved_total += 1

    print(f"Validation split created in data/val ({moved_total} images moved). / Split de validation créé dans data/val ({moved_total} images déplacées depuis data/train).")


def cmd_train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_dir = Path("data/train")
    val_dir = Path("data/val")
    if not val_dir.exists():
        raise FileNotFoundError(
            "data/val not found. Run first: python main.py prepare-split / "
            "Dossier data/val introuvable. Lancez d'abord : python main.py prepare-split"
        )

    train_ds = datasets.ImageFolder(train_dir, transform=get_train_transform(args.img_size))
    val_ds = datasets.ImageFolder(val_dir, transform=get_eval_transform(args.img_size))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    counts = torch.bincount(torch.tensor(train_ds.targets), minlength=len(train_ds.classes)).float()
    class_weights = (counts.sum() / (len(train_ds.classes) * counts.clamp(min=1.0))).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    pos_idx = (
        train_ds.classes.index(args.positive_class)
        if args.positive_class in train_ds.classes
        else len(train_ds.classes) - 1
    )

    model = build_pytorch_arch(args.arch, num_classes=len(train_ds.classes), pretrained=True).to(device)

    best_score = -1.0
    best_state = None
    best_th = 0.5

    phases = [
        ("warmup", args.warmup_epochs, args.warmup_lr),
        ("finetune", args.finetune_epochs, args.finetune_lr),
    ]

    for phase_name, num_epochs, lr in phases:
        set_trainable_phase(model, args.arch, phase_name)
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr,
            weight_decay=1e-4,
        )

        for epoch in range(1, num_epochs + 1):
            model.train()
            running_loss = 0.0
            for imgs, targets in train_loader:
                imgs, targets = imgs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(imgs), targets)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * imgs.size(0)

            train_loss = running_loss / max(len(train_ds), 1)
            val_probs, val_targets = collect_probs_and_targets(model, val_loader, device, pos_idx)
            y_bin = (val_targets == pos_idx).astype(int)

            try:
                val_auc = float(roc_auc_score(y_bin, val_probs))
            except ValueError:
                val_auc = 0.5

            th, val_rec, val_f1 = find_best_threshold(
                val_targets, val_probs, pos_idx, min_recall=args.min_recall
            )
            val_score = 0.5 * val_auc + 0.5 * val_f1

            print(
                f"[{args.arch} | {phase_name} | Ep {epoch:02d}/{num_epochs:02d}] "
                f"train_loss={train_loss:.4f} | val_auc={val_auc:.4f} | "
                f"val_recall={val_rec:.4f} | val_f1={val_f1:.4f} | best_th={th:.2f}"
            )

            if val_score > best_score:
                best_score = val_score
                best_th = th
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    ckpt_path = out_dir / f"{args.arch}.pth"
    torch.save(
        {
            "model_state_dict": best_state if best_state is not None else model.state_dict(),
            "classes": train_ds.classes,
            "arch": args.arch,
            "best_threshold": best_th,
            "positive_class": args.positive_class,
        },
        ckpt_path,
    )

    meta_path = out_dir / f"{args.arch}_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "arch": args.arch,
                "classes": train_ds.classes,
                "best_threshold": best_th,
                "positive_class": args.positive_class,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Checkpoint saved / Checkpoint enregistré : {ckpt_path} (calibrated threshold / seuil calibré = {best_th:.2f})")


def cmd_export(args: argparse.Namespace) -> None:
    ckpt_path = Path(args.checkpoint)
    out_onnx = ckpt_path.with_suffix(".onnx")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    classes = ckpt.get("classes", ["benign", "malignant"])

    model = build_pytorch_arch(args.arch, num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, args.img_size, args.img_size, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(out_onnx),
        dynamo=False,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
    )
    print(f"Standalone ONNX exported / Modèle ONNX autonome exporté : {out_onnx}")


def cmd_quantize(args: argparse.Namespace) -> None:
    """Quantizes an FP32 ONNX model to INT8 (QOperator if supported, otherwise dynamic).
    Quantifie un modèle ONNX FP32 vers INT8 (QOperator si possible, sinon dynamique).
    """
    fp32_path = Path(args.model)
    if not fp32_path.exists():
        raise FileNotFoundError(f"ONNX model not found / Modèle ONNX introuvable : {fp32_path}")

    out_int8 = Path(args.output) if args.output else fp32_path.with_name(f"{fp32_path.stem}_int8.onnx")
    out_int8.parent.mkdir(parents=True, exist_ok=True)

    calib_files = [
        p for p in Path("data/train").rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ]
    random.Random(args.seed).shuffle(calib_files)
    calib_files = calib_files[: args.calib_samples]

    mode_used = "qoperator_int8"
    try:
        sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        reader = FolderCalibrationReader(calib_files, input_name=input_name, img_size=args.img_size)
        quantize_static(
            model_input=str(fp32_path),
            model_output=str(out_int8),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QOperator,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QInt8,
        )
    except Exception as exc:
        print(f"[INFO] Static QOperator quantization unavailable ({exc}) -> falling back to dynamic INT8 / repli sur quantification dynamique INT8.")
        mode_used = "dynamic_int8"
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(out_int8),
            weight_type=QuantType.QInt8,
        )

    fp32_bytes = fp32_path.stat().st_size + (Path(f"{fp32_path}.data").stat().st_size if Path(f"{fp32_path}.data").exists() else 0)
    fp32_mb = fp32_bytes / (1024 * 1024)
    int8_mb = out_int8.stat().st_size / (1024 * 1024)
    print(f"Quantization ({mode_used}) complete / terminée : {out_int8}")
    print(f"FP32 Size / Taille FP32 : {fp32_mb:.2f} MB -> INT8 Size / Taille INT8 : {int8_mb:.2f} MB")


def cmd_eval(args: argparse.Namespace) -> None:
    threshold = args.threshold
    if threshold is None:
        base_arch = args.arch
        meta_candidate = Path(args.model).with_name(f"{base_arch}_meta.json")
        if meta_candidate.exists():
            meta = json.loads(meta_candidate.read_text(encoding="utf-8"))
            threshold = float(meta.get("best_threshold", 0.5))
        else:
            threshold = 0.5

    print(f"Evaluating on data/test / Évaluation sur data/test (threshold/seuil {args.positive_class} = {threshold:.2f})")
    metrics = eval_onnx_on_test(
        Path(args.model),
        arch=args.arch,
        img_size=args.img_size,
        threshold=threshold,
        positive_class=args.positive_class,
    )
    print(
        classification_report(
            metrics["y_true"],
            metrics["y_pred"],
            target_names=metrics["class_names"],
            digits=4,
            zero_division=0,
        )
    )
    print(
        f"ROC-AUC ({args.positive_class}) : {metrics['roc_auc']:.4f} | "
        f"Latency / Latence : {metrics['latency_ms']:.2f} ms | Size / Taille : {metrics['size_mb']:.2f} MB"
    )

    if metrics["y_true"]:
        model_tag = f"{Path(args.model).stem}_{args.arch}"
        fig_path, json_path = save_confusion_matrix_artifacts(
            y_true=metrics["y_true"],
            y_pred=metrics["y_pred"],
            class_names=metrics["class_names"],
            output_dir=Path("checkpoints"),
            model_tag=model_tag,
            threshold=threshold,
            roc_auc=metrics["roc_auc"],
        )
        print(f"Confusion matrix saved / Matrice de confusion enregistrée : {fig_path}")
        print(f"Evaluation summary saved / Résumé JSON enregistré : {json_path}")


def cmd_gradcam(args: argparse.Namespace) -> None:
    img_path = Path(args.image)
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found / Image introuvable : {img_path}")

    frame = cv2.imread(str(img_path))
    if frame is None:
        raise RuntimeError(f"Unable to read image / Impossible de lire l'image : {img_path}")

    clf = EdgeClassifier(
        Path(args.model),
        arch=args.arch,
        img_size=args.img_size,
        pos_threshold=args.threshold,
        positive_class=args.positive_class,
    )
    res = clf.predict_frame(frame, with_gradcam=True)
    print(f"Prediction / Prédiction : {res['label']} | Confidence / Confiance : {float(res['confidence']) * 100:.2f}%")

    if res["gradcam_bgr"] is None:
        print("Grad-CAM unavailable: provide a .pth file or place the matching .pth next to the .onnx. / Grad-CAM indisponible : fournissez un fichier .pth ou placez le .pth correspondant à côté du .onnx.")
        return

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), res["gradcam_bgr"])
    print(f"Grad-CAM heatmap saved / Carte Grad-CAM enregistrée : {out_path}")


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Runs train -> export -> (optional INT8) -> eval over a list of architectures.
    Exécute train -> export -> (optionnel INT8) -> eval sur une liste d'architectures.
    """
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    for arch in args.archs:
        print(f"\n==================== BENCHMARK : {arch} ====================")
        train_args = argparse.Namespace(
            arch=arch,
            warmup_epochs=args.warmup_epochs,
            finetune_epochs=args.finetune_epochs,
            warmup_lr=args.warmup_lr,
            finetune_lr=args.finetune_lr,
            batch_size=args.batch_size,
            img_size=args.img_size,
            positive_class=args.positive_class,
            min_recall=args.min_recall,
            seed=args.seed,
        )
        cmd_train(train_args)

        ckpt_path = ckpt_dir / f"{arch}.pth"
        cmd_export(argparse.Namespace(checkpoint=str(ckpt_path), arch=arch, img_size=args.img_size))

        onnx_path = ckpt_dir / f"{arch}.onnx"
        meta_path = ckpt_dir / f"{arch}_meta.json"
        th = 0.5
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            th = float(meta.get("best_threshold", 0.5))

        fp32_m = eval_onnx_on_test(onnx_path, arch, args.img_size, th, args.positive_class)
        if fp32_m["y_true"]:
            save_confusion_matrix_artifacts(
                y_true=fp32_m["y_true"],
                y_pred=fp32_m["y_pred"],
                class_names=fp32_m["class_names"],
                output_dir=ckpt_dir,
                model_tag=f"{arch}_fp32",
                threshold=th,
                roc_auc=fp32_m["roc_auc"],
            )
        summary.append({
            "arch": arch,
            "precision_mode": "FP32",
            "threshold": round(th, 4),
            "size_mb": round(fp32_m["size_mb"], 2),
            "accuracy": round(fp32_m["accuracy"], 4),
            "recall_pos": round(fp32_m["recall_pos"], 4),
            "f1_pos": round(fp32_m["f1_pos"], 4),
            "roc_auc": round(fp32_m["roc_auc"], 4),
            "latency_ms": round(fp32_m["latency_ms"], 2),
        })

        if args.quantize_int8:
            int8_path = ckpt_dir / f"{arch}_int8.onnx"
            cmd_quantize(argparse.Namespace(
                model=str(onnx_path),
                output=str(int8_path),
                img_size=args.img_size,
                calib_samples=args.calib_samples,
                seed=args.seed,
            ))
            int8_m = eval_onnx_on_test(int8_path, arch, args.img_size, th, args.positive_class)
            if int8_m["y_true"]:
                save_confusion_matrix_artifacts(
                    y_true=int8_m["y_true"],
                    y_pred=int8_m["y_pred"],
                    class_names=int8_m["class_names"],
                    output_dir=ckpt_dir,
                    model_tag=f"{arch}_int8",
                    threshold=th,
                    roc_auc=int8_m["roc_auc"],
                )
            summary.append({
                "arch": arch,
                "precision_mode": "INT8",
                "threshold": round(th, 4),
                "size_mb": round(int8_m["size_mb"], 2),
                "accuracy": round(int8_m["accuracy"], 4),
                "recall_pos": round(int8_m["recall_pos"], 4),
                "f1_pos": round(int8_m["f1_pos"], 4),
                "roc_auc": round(int8_m["roc_auc"], 4),
                "latency_ms": round(int8_m["latency_ms"], 2),
            })

    report_json = ckpt_dir / "benchmark_results.json"
    report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_csv = ckpt_dir / "benchmark_results.csv"
    if summary:
        headers = list(summary[0].keys())
        lines = [",".join(headers)]
        for row in summary:
            lines.append(",".join(str(row[h]) for h in headers))
        report_csv.write_text("\n".join(lines), encoding="utf-8")

    print(f"\n==================== COMPARATIVE SUMMARY / RÉSUMÉ COMPARATIF ====================")
    for row in summary:
        print(
            f"{row['arch']:20s} | {row['precision_mode']:4s} | {row['size_mb']:6.2f} MB | "
            f"acc={row['accuracy']:.4f} | recall={row['recall_pos']:.4f} | "
            f"f1={row['f1_pos']:.4f} | auc={row['roc_auc']:.4f} | lat={row['latency_ms']:.2f} ms"
        )
    print(f"\nReports saved / Rapports enregistrés : {report_json} and/et {report_csv}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Medical Imaging Edge AI CLI Pipeline / Pipeline CLI Imagerie Médicale Edge AI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_split = sub.add_parser("prepare-split", help="Create data/val from data/train / Crée data/val depuis data/train")
    p_split.add_argument("--val-ratio", type=float, default=0.15)
    p_split.add_argument("--seed", type=int, default=42)
    p_split.set_defaults(func=cmd_prepare_split)

    p_train = sub.add_parser("train", help="2-phase training with threshold calibration / Entraînement 2 phases avec calibration")
    p_train.add_argument(
        "--arch",
        default="efficientnet_b0",
        choices=["resnet18", "googlenet", "mobilenet_v3_small", "efficientnet_b0"],
    )
    p_train.add_argument("--warmup-epochs", type=int, default=5)
    p_train.add_argument("--finetune-epochs", type=int, default=20)
    p_train.add_argument("--warmup-lr", type=float, default=1e-3)
    p_train.add_argument("--finetune-lr", type=float, default=5e-5)
    p_train.add_argument("--batch-size", type=int, default=16)
    p_train.add_argument("--img-size", type=int, default=224)
    p_train.add_argument("--positive-class", default="malignant")
    p_train.add_argument("--min-recall", type=float, default=0.65)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.set_defaults(func=cmd_train)

    p_exp = sub.add_parser("export", help="Export .pth checkpoint to .onnx / Exporte un checkpoint .pth vers .onnx")
    p_exp.add_argument("--checkpoint", required=True)
    p_exp.add_argument("--arch", default="efficientnet_b0")
    p_exp.add_argument("--img-size", type=int, default=224)
    p_exp.set_defaults(func=cmd_export)

    p_quant = sub.add_parser("quantize", help="Quantize ONNX FP32 to INT8 / Quantifie un modèle ONNX FP32 vers INT8")
    p_quant.add_argument("--model", required=True)
    p_quant.add_argument("--output", default=None)
    p_quant.add_argument("--img-size", type=int, default=224)
    p_quant.add_argument("--calib-samples", type=int, default=80)
    p_quant.add_argument("--seed", type=int, default=42)
    p_quant.set_defaults(func=cmd_quantize)

    p_eval = sub.add_parser("eval", help="Evaluate .onnx or .pth on data/test / Évalue un modèle sur data/test")
    p_eval.add_argument("--model", required=True)
    p_eval.add_argument("--arch", default="efficientnet_b0")
    p_eval.add_argument("--img-size", type=int, default=224)
    p_eval.add_argument("--positive-class", default="malignant")
    p_eval.add_argument("--threshold", type=float, default=None)
    p_eval.set_defaults(func=cmd_eval)

    p_cam = sub.add_parser("gradcam", help="Generate Grad-CAM heatmap / Génère une carte Grad-CAM")
    p_cam.add_argument("--model", required=True)
    p_cam.add_argument("--image", required=True)
    p_cam.add_argument("--arch", default="efficientnet_b0")
    p_cam.add_argument("--img-size", type=int, default=224)
    p_cam.add_argument("--threshold", type=float, default=0.44)
    p_cam.add_argument("--positive-class", default="malignant")
    p_cam.add_argument("--output", default="checkpoints/gradcam_out.png")
    p_cam.set_defaults(func=cmd_gradcam)

    p_bench = sub.add_parser("benchmark", help="Benchmark multiple architectures / Compare plusieurs architectures")
    p_bench.add_argument(
        "--archs",
        nargs="+",
        default=["resnet18", "mobilenet_v3_small", "googlenet"],
        choices=["resnet18", "googlenet", "mobilenet_v3_small", "efficientnet_b0"],
    )
    p_bench.add_argument("--warmup-epochs", type=int, default=5)
    p_bench.add_argument("--finetune-epochs", type=int, default=20)
    p_bench.add_argument("--warmup-lr", type=float, default=1e-3)
    p_bench.add_argument("--finetune-lr", type=float, default=5e-5)
    p_bench.add_argument("--batch-size", type=int, default=16)
    p_bench.add_argument("--img-size", type=int, default=224)
    p_bench.add_argument("--positive-class", default="malignant")
    p_bench.add_argument("--min-recall", type=float, default=0.65)
    p_bench.add_argument("--quantize-int8", action="store_true")
    p_bench.add_argument("--calib-samples", type=int, default=80)
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.set_defaults(func=cmd_benchmark)

    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
