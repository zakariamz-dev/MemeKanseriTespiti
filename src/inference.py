from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from torchvision import models, transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transform(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transform(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def preprocess_bgr_frame(frame_bgr: np.ndarray, img_size: int = 224) -> np.ndarray:
    """Convertit une image OpenCV BGR en tenseur NCHW float32 normalisé."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    tensor = resized.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    norm = (tensor - mean) / std
    nchw = np.transpose(norm, (2, 0, 1))[np.newaxis, ...]
    return np.ascontiguousarray(nchw, dtype=np.float32)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def build_pytorch_arch(arch: str, num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    arch = arch.lower()
    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "googlenet":
        if pretrained:
            model = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT)
            model.aux_logits = False
        else:
            model = models.googlenet(weights=None, aux_logits=False, init_weights=True)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Architecture non supportée : {arch}")
    return model


def get_target_conv_layer(model: nn.Module, arch: str) -> nn.Module:
    """Retourne la dernière couche convolutionnelle pertinente pour Grad-CAM."""
    arch = arch.lower()
    if arch == "resnet18":
        return model.layer4[-1]
    if arch == "googlenet":
        return model.inception5b
    if arch in ("mobilenet_v3_small", "efficientnet_b0"):
        return model.features[-1]
    raise ValueError(f"Couche Grad-CAM non définie pour : {arch}")


class GradCAMExplainer:
    """Calcule une carte Grad-CAM et une superposition BGR pour une classe donnée."""

    def __init__(self, model: nn.Module, target_layer: nn.Module, device: torch.device) -> None:
        self.model = model
        self.target_layer = target_layer
        self.device = device
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        self._fwd_handle = self.target_layer.register_forward_hook(self._forward_hook)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        self._activations = out.detach()

    def _backward_hook(
        self,
        _module: nn.Module,
        _grad_in: Tuple[Optional[torch.Tensor], ...],
        grad_out: Tuple[Optional[torch.Tensor], ...],
    ) -> None:
        if grad_out[0] is not None:
            self._gradients = grad_out[0].detach()

    def generate_heatmap(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """Retourne une carte normalisée [0, 1] de taille (H, W) correspondant à input_tensor."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        x = input_tensor.clone().detach().to(self.device).requires_grad_(True)
        logits = self.model(x)
        score = logits[0, class_idx]
        score.backward()

        if self._activations is None or self._gradients is None:
            h, w = x.shape[-2], x.shape[-1]
            return np.zeros((h, w), dtype=np.float32)

        weights = torch.mean(self._gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self._activations, dim=1, keepdim=False)
        cam = torch.relu(cam)[0].cpu().numpy()

        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        h, w = x.shape[-2], x.shape[-1]
        cam_resized = cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        return np.clip(cam_resized, 0.0, 1.0)

    def overlay_bgr(
        self,
        frame_bgr: np.ndarray,
        input_tensor: torch.Tensor,
        class_idx: int,
        alpha: float = 0.4,
    ) -> np.ndarray:
        """Superpose la carte thermique JET sur l'image d'origine en format BGR."""
        h, w = frame_bgr.shape[:2]
        heatmap_small = self.generate_heatmap(input_tensor, class_idx)
        heatmap_full = cv2.resize(heatmap_small, (w, h), interpolation=cv2.INTER_CUBIC)
        heatmap_uint8 = np.uint8(255.0 * np.clip(heatmap_full, 0.0, 1.0))
        colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        blended = cv2.addWeighted(frame_bgr, 1.0 - alpha, colored, alpha, 0.0)
        return blended

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()


class EdgeClassifier:
    """Charge un modèle .onnx (via ONNX Runtime) ou .pth (via PyTorch), prédit et génère Grad-CAM."""

    def __init__(
        self,
        model_path: Path,
        arch: str = "efficientnet_b0",
        class_names: List[str] | None = None,
        img_size: int = 224,
        pos_threshold: float = 0.5,
        positive_class: str = "malignant",
    ) -> None:
        self.model_path = Path(model_path)
        self.arch = arch
        self.img_size = img_size
        self.pos_threshold = float(pos_threshold)
        self.positive_class = positive_class
        self.backend = self.model_path.suffix.lower()

        default_classes = class_names or ["benign", "malignant"]
        self._cam_model: Optional[nn.Module] = None
        self._cam_explainer: Optional[GradCAMExplainer] = None
        self._cam_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.backend == ".onnx":
            available = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
            self.session = ort.InferenceSession(str(self.model_path), providers=providers or ["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
            self.class_names = default_classes

            base_stem = self.model_path.stem.replace("_int8", "")
            pth_candidate = self.model_path.with_name(f"{base_stem}.pth")
            if pth_candidate.exists():
                self._init_cam_from_pth(pth_candidate)

        elif self.backend in (".pth", ".pt"):
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(self.model_path, map_location=self.device)
            if isinstance(ckpt, dict) and "classes" in ckpt:
                self.class_names = list(ckpt["classes"])
            else:
                self.class_names = default_classes

            self.model = build_pytorch_arch(self.arch, num_classes=len(self.class_names), pretrained=False).to(self.device)
            state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            self.model.load_state_dict(state_dict)
            self.model.eval()

            self._cam_model = self.model
            self._cam_device = self.device
            self._cam_explainer = GradCAMExplainer(
                self._cam_model,
                get_target_conv_layer(self._cam_model, self.arch),
                self._cam_device,
            )
        else:
            raise ValueError(f"Format de modèle non supporté : {self.backend}")

        if self.positive_class in self.class_names:
            self.pos_idx = self.class_names.index(self.positive_class)
        else:
            self.pos_idx = len(self.class_names) - 1

    def _init_cam_from_pth(self, pth_path: Path) -> None:
        ckpt = torch.load(pth_path, map_location=self._cam_device)
        if isinstance(ckpt, dict) and "classes" in ckpt:
            self.class_names = list(ckpt["classes"])
        cam_net = build_pytorch_arch(self.arch, num_classes=len(self.class_names), pretrained=False).to(self._cam_device)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        cam_net.load_state_dict(state_dict)
        cam_net.eval()
        self._cam_model = cam_net
        self._cam_explainer = GradCAMExplainer(
            self._cam_model,
            get_target_conv_layer(self._cam_model, self.arch),
            self._cam_device,
        )

    def predict_frame(self, frame_bgr: np.ndarray, with_gradcam: bool = False) -> Dict[str, object]:
        x_np = preprocess_bgr_frame(frame_bgr, img_size=self.img_size)
        t0 = time.perf_counter()

        if self.backend == ".onnx":
            logits = self.session.run(None, {self.input_name: x_np})[0]
            probs = softmax_np(logits)[0]
        else:
            with torch.no_grad():
                x_pt = torch.from_numpy(x_np).to(self.device)
                logits = self.model(x_pt).cpu().numpy()
                probs = softmax_np(logits)[0]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        pos_prob = float(probs[self.pos_idx])

        if len(self.class_names) == 2 and pos_prob >= self.pos_threshold:
            pred_idx = self.pos_idx
        elif len(self.class_names) == 2:
            pred_idx = 1 - self.pos_idx
        else:
            pred_idx = int(np.argmax(probs))

        label = self.class_names[pred_idx] if pred_idx < len(self.class_names) else str(pred_idx)

        gradcam_bgr: Optional[np.ndarray] = None
        if with_gradcam and self._cam_explainer is not None:
            x_tensor = torch.from_numpy(x_np)
            gradcam_bgr = self._cam_explainer.overlay_bgr(frame_bgr, x_tensor, class_idx=pred_idx, alpha=0.4)

        return {
            "label": label,
            "confidence": float(probs[pred_idx]),
            "probabilities": {
                (self.class_names[i] if i < len(self.class_names) else str(i)): float(p)
                for i, p in enumerate(probs)
            },
            "latency_ms": latency_ms,
            "gradcam_bgr": gradcam_bgr,
        }
