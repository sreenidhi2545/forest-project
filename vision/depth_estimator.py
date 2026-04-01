import torch
import cv2
import numpy as np
from torchvision.transforms import Compose, Normalize, ToTensor
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"

_midas_model = None
_midas_transform = None


def load_midas():
    global _midas_model, _midas_transform

    if _midas_model is None:
        # Load MiDaS small model (DPT-Hybrid)
        model_type = "DPT_Hybrid"  # fast + accurate

        _midas_model = torch.hub.load("intel-isl/MiDaS", model_type)
        _midas_model.to(device)
        _midas_model.eval()

        _midas_transform = torch.hub.load("intel-isl/MiDaS", "transforms").dpt_transform

    return _midas_model, _midas_transform


def run_depth(image_bgr):
    """
    INPUT:
        - image_bgr: cv2 image
    OUTPUT:
        - depth_map: scaled depth map (numpy array)
    """

    model, transform = load_midas()

    # Convert BGR → RGB and PIL
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)

    # Transform
    input_batch = transform(img_pil).to(device)

    # Predict
    with torch.no_grad():
        prediction = model(input_batch)

        # Resize to original image size
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img_rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = prediction.cpu().numpy()

    # Normalize to 0–1 for processing
    depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-6)

    return depth_map


def compute_slope(depth_map):
    """
    Computes rough slope % from depth map.
    """
    gy, gx = np.gradient(depth_map)
    slope = np.sqrt(gx * gx + gy * gy)
    slope_percent = float(np.mean(slope) * 100)
    return slope_percent
