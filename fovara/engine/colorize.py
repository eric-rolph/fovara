from __future__ import annotations

import threading

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import get_device
from ..models_registry import get_model_file_paths, is_model_installed


class SIGGRAPHGenerator(nn.Module):
    """Richard Zhang et al. SIGGRAPH 2017 real-time automatic colorization network."""

    def __init__(self, norm_layer: type[nn.Module] = nn.BatchNorm2d, classes: int = 529) -> None:
        super().__init__()
        self.l_cent = 50.0
        self.l_norm = 100.0
        self.ab_norm = 110.0

        self.model1 = nn.Sequential(
            nn.Conv2d(4, 64, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(True),
            norm_layer(64),
        )
        self.model2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(True),
            norm_layer(128),
        )
        self.model3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(True),
            norm_layer(256),
        )
        self.model4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(True),
            norm_layer(512),
        )
        self.model5 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, dilation=2, stride=1, padding=2, bias=True),
            nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, dilation=2, stride=1, padding=2, bias=True),
            nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, dilation=2, stride=1, padding=2, bias=True),
            nn.ReLU(True),
            norm_layer(512),
        )
        self.model6 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, dilation=2, stride=1, padding=2, bias=True),
            nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, dilation=2, stride=1, padding=2, bias=True),
            nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, dilation=2, stride=1, padding=2, bias=True),
            nn.ReLU(True),
            norm_layer(512),
        )
        self.model7 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(True),
            norm_layer(512),
        )
        self.model8up = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1, bias=True),
        )
        self.model3short8 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=True),
        )
        self.model8 = nn.Sequential(
            nn.ReLU(True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(True),
            norm_layer(256),
        )
        self.model9up = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=True),
        )
        self.model2short9 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=True),
        )
        self.model9 = nn.Sequential(
            nn.ReLU(True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(True),
            norm_layer(128),
        )
        self.model10up = nn.Sequential(
            nn.ConvTranspose2d(128, 128, kernel_size=4, stride=2, padding=1, bias=True),
        )
        self.model1short10 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=True),
        )
        self.model10 = nn.Sequential(
            nn.ReLU(True),
            nn.Conv2d(128, 128, kernel_size=3, dilation=1, stride=1, padding=1, bias=True),
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.model_class = nn.Sequential(
            nn.Conv2d(256, classes, kernel_size=1, padding=0, dilation=1, stride=1, bias=True),
        )
        self.model_out = nn.Sequential(
            nn.Conv2d(128, 2, kernel_size=1, padding=0, dilation=1, stride=1, bias=True),
            nn.Tanh(),
        )
        self.upsample4 = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)

    def normalize_l(self, in_l: torch.Tensor) -> torch.Tensor:
        return (in_l - self.l_cent) / self.l_norm

    def unnormalize_ab(self, in_ab: torch.Tensor) -> torch.Tensor:
        return in_ab * self.ab_norm

    def forward(
        self,
        input_A: torch.Tensor,
        input_B: torch.Tensor | None = None,
        mask_B: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_B is None:
            input_B = torch.zeros(input_A.shape[0], 2, input_A.shape[2], input_A.shape[3], device=input_A.device, dtype=input_A.dtype)
        if mask_B is None:
            mask_B = torch.zeros(input_A.shape[0], 1, input_A.shape[2], input_A.shape[3], device=input_A.device, dtype=input_A.dtype)

        conv1_2 = self.model1(torch.cat((self.normalize_l(input_A), input_B / self.ab_norm, mask_B), dim=1))
        conv2_2 = self.model2(conv1_2[:, :, ::2, ::2])
        conv3_3 = self.model3(conv2_2[:, :, ::2, ::2])
        conv4_3 = self.model4(conv3_3[:, :, ::2, ::2])
        conv5_3 = self.model5(conv4_3)
        conv6_3 = self.model6(conv5_3)
        conv7_3 = self.model7(conv6_3)

        conv8_up = self.model8up(conv7_3) + self.model3short8(conv3_3)
        conv8_3 = self.model8(conv8_up)
        conv9_up = self.model9up(conv8_3) + self.model2short9(conv2_2)
        conv9_3 = self.model9(conv9_up)
        conv10_up = self.model10up(conv9_3) + self.model1short10(conv1_2)
        conv10_2 = self.model10(conv10_up)
        out_reg = self.model_out(conv10_2)
        return self.unnormalize_ab(out_reg)


_LOCK = threading.Lock()
_CACHE: tuple[SIGGRAPHGenerator, torch.device] | None = None


def _get_model(device: torch.device) -> SIGGRAPHGenerator:
    global _CACHE
    with _LOCK:
        if _CACHE is not None and _CACHE[1] == device:
            return _CACHE[0]
        if not is_model_installed("colorize"):
            raise FileNotFoundError("Colorize model (SIGGRAPH17) is not installed.")
        path = get_model_file_paths("colorize")[0]
        model = SIGGRAPHGenerator()
        sd = torch.load(str(path), map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
        model.to(device)
        model.eval()
        _CACHE = (model, device)
        return model


def colorize_image(
    rgb: np.ndarray,
    *,
    vibrance: float = 1.0,
    device: torch.device | None = None,
) -> np.ndarray:
    """Colorize an image in CIE Lab space while keeping the native L channel untouched."""
    dev = device or get_device()
    model = _get_model(dev)

    h, w = rgb.shape[:2]
    lab_orig = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2Lab)
    l_orig = lab_orig[:, :, 0]

    # Run model at 256x256 canonical size
    l_256 = cv2.resize(l_orig, (256, 256), interpolation=cv2.INTER_AREA)
    t_l = torch.from_numpy(l_256).unsqueeze(0).unsqueeze(0).to(device=dev, dtype=torch.float32)

    with torch.inference_mode():
        pred_ab_256 = model(t_l)
        pred_ab = F.interpolate(pred_ab_256, size=(h, w), mode="bicubic", align_corners=False)

    ab = pred_ab.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
    vib = float(np.clip(vibrance, 0.0, 1.8))
    ab = np.clip(ab * vib, -127.0, 127.0)

    lab_out = np.empty_like(lab_orig)
    lab_out[:, :, 0] = l_orig
    lab_out[:, :, 1:] = ab
    rgb_out = cv2.cvtColor(lab_out, cv2.COLOR_Lab2RGB)
    return np.ascontiguousarray(np.clip(rgb_out, 0.0, 1.0), dtype=np.float32)


def unload_colorize_model() -> None:
    global _CACHE
    with _LOCK:
        _CACHE = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
