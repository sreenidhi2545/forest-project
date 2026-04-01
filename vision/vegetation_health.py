import cv2
import numpy as np

def compute_VARI(image_rgb):
    """
    VARI index for vegetation from normal RGB image.
    VARI = (G - R) / (G + R - B)
    """
    R = image_rgb[:, :, 2].astype(float)
    G = image_rgb[:, :, 1].astype(float)
    B = image_rgb[:, :, 0].astype(float)

    numerator = (G - R)
    denominator = (G + R - B + 1e-6)

    vari = numerator / denominator
    vari = np.clip(vari, -1, 1)

    return vari


def compute_health(image_bgr, seg_mask):
    """
    INPUT:
        - image_bgr: cv2 image
        - seg_mask: segmentation mask where vegetation = 2
    OUTPUT:
        - health score (0–100)
    """

    # Extract vegetation pixels
    veg_pixels = image_bgr[seg_mask == 2]

    if len(veg_pixels) < 50:
        return 40  # low vegetation = lower health score

    # Convert BGR → RGB
    img_rgb = cv2.cvtColor(veg_pixels, cv2.COLOR_BGR2RGB)

    # Calculate VARI
    vari_map = compute_VARI(img_rgb)

    # Average vegetation health
    mean_vari = float(np.mean(vari_map))

    # Map VARI (-1 to 1) → Health (0 to 100)
    health_score = int((mean_vari + 1) * 50)

    # Clamp to bounds
    health_score = max(0, min(100, health_score))

    return health_score
