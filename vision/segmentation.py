import torch
import torchvision.transforms as T
from torchvision import models
import cv2
import numpy as np

# Load DeepLabv3 model (pretrained on COCO)
# This gives segmentation for person, soil-looking regions, vegetation, water, etc.
# You will map the classes to your demo classes.
device = "cuda" if torch.cuda.is_available() else "cpu"

_model = None
_preprocess = T.Compose([
    T.ToPILImage(),
    T.Resize((512, 512)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
])


def load_model():
    global _model
    if _model is None:
        _model = models.segmentation.deeplabv3_resnet50(pretrained=True)
        _model = _model.to(device)
        _model.eval()
    return _model


def run_segmentation(image_bgr):
    """
    INPUT:
        - image_bgr (cv2 image)
    OUTPUT:
        - mask: a 2D array with your classes (soil=1, vegetation=2, water=3)
    """

    model = load_model()

    # Convert BGR → RGB
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # Preprocess for DeepLab
    inp = _preprocess(img_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(inp)["out"][0]  # [C x H x W]

    # Prediction: class per pixel
    default_mask = out.argmax(0).cpu().numpy()

    # -----------------------------
    # Map COCO classes → Your Demo Classes
    # -----------------------------
    # COCO index hints:
    #   0 = background
    #   15 = person
    #   16 = vegetation
    #   87 = soil/earth-like class in DeepLab (not perfect)
    #   9/10/11 = water classes (boat/water context)
    #
    # You can refine later — this mapping is for demo.
    mask = np.zeros_like(default_mask, dtype=np.uint8)

    # vegetation (DeepLab class 16)
    mask[default_mask == 16] = 2

    # "soil-like" mapping (approx):
    # We consider ground/background as soil for demo
    mask[default_mask == 0] = 1  # soil class

    # water approximation:
    water_classes = [9, 10, 11]
    for wc in water_classes:
        mask[default_mask == wc] = 3

    return mask
