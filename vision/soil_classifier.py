import cv2
import numpy as np

# Simple soil classifier based on color & texture heuristics
# Works for demo — no model training required.


def classify_soil(image_bgr, seg_mask):
    """
    INPUT:
        - image_bgr (cv2 image)
        - seg_mask (from segmentation.py), where soil = 1
    OUTPUT:
        - soil_type (string)
    """

    # Extract soil-only pixels
    soil_pixels = image_bgr[seg_mask == 1]

    if len(soil_pixels) < 50:
        return "Unknown Soil (Not enough data)"

    # Convert to HSV for better color analysis
    hsv = cv2.cvtColor(soil_pixels, cv2.COLOR_BGR2HSV)

    # Compute average values
    h_mean = hsv[:, 0].mean()
    s_mean = hsv[:, 1].mean()
    v_mean = hsv[:, 2].mean()

    # Compute texture roughness using Laplacian variance
    gray = cv2.cvtColor(soil_pixels, cv2.COLOR_BGR2GRAY)
    texture = cv2.Laplacian(gray, cv2.CV_64F).var()

    # ---------------------------------------
    # Soil Classification Rules (Demo Logic)
    # ---------------------------------------

    # Black Cotton Soil (dark, low brightness, moderate saturation)
    if v_mean < 80 and texture < 150:
        return "Black Cotton Soil"

    # Red Soil (high hue, high saturation)
    if h_mean > 5 and h_mean < 25 and s_mean > 70:
        return "Red Soil"

    # Laterite Soil (orange-brown)
    if 10 < h_mean < 30 and 50 < s_mean < 120:
        return "Laterite Soil"

    # Sandy Soil (bright, low saturation, high texture)
    if v_mean > 150 and texture > 200:
        return "Sandy Soil"

    # Default fallback
    return "Unknown Soil (Visual Estimate)"
