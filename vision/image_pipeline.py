import cv2
import json
import numpy as np

from segmentation import run_segmentation
from depth_estimator import run_depth, compute_slope
from soil_classifier import classify_soil
from vegetation_health import compute_health


def process_image(image_path):
    """
    MAIN PIPELINE:
    Runs segmentation, depth, soil classification,
    vegetation health, slope, and constructs final JSON output.
    """

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not load image. Check path.")

    # --------------------------
    # 1) Segmentation
    # --------------------------
    seg_mask = run_segmentation(img)

    # --------------------------
    # 2) Soil Classification
    # --------------------------
    soil_type = classify_soil(img, seg_mask)

    # --------------------------
    # 3) Depth Map + Slope
    # --------------------------
    depth_map = run_depth(img)
    slope_percent = compute_slope(depth_map)

    slope_class = (
        "Flat" if slope_percent < 5 else
        "Moderate" if slope_percent < 12 else
        "Steep"
    )

    # --------------------------
    # 4) Vegetation Health
    # --------------------------
    land_health_score = compute_health(img, seg_mask)

    # --------------------------
    # 5) Build Final Output (DRONE-DEMO)
    # --------------------------
    result = [{
        "patch_id": 1,
        "soil": [{
            "soil_type": soil_type,
            "pH": "visual-estimate-only",
            "moisture_class": "Moderate",
            "organic_matter": 3.0,
            "distance_m": "image-based-only"
        }],
        "altitude": "not available (image-only demo)",
        "slope_percent": round(float(slope_percent), 2),
        "slope_class": slope_class,
        "water_distance_m": "not visible in image",
        "ownership": "not detectable from image",
        "gps_points": "not available (demo)",
        "usability_score": 80,  # simple fixed demo score
        "confidence_score": 75,  # demo-level confidence
        "land_health_score": land_health_score
    }]

    return result


if __name__ == "__main__":
    img_path = input("Enter image path: ").strip()
    output = process_image(img_path)
    print(json.dumps(output, indent=4))
