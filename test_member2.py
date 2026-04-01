"""
main_member2.py
Final integrated pipeline for Member 2. Defensive and consistent.
"""
import os
import json
import warnings
import numpy as np
import cv2

from coordinates.gps_mapping import GPSMapper
from coordinates.pixels_to_coords import extract_patch_coordinates
from soil.soil_extractor import SoilExtractor
from terrain.dem_loader import DEMLoader
from terrain.slope_calculator import SlopeCalculator
from water.water_distance import WaterDistanceChecker
from ownership.ownership_checker import OwnershipChecker


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def extract_metadata_dummy():
    return {
        "center_lat": 17.12345,
        "center_lon": 78.54321,
        "center_alt": 550.0
    }


def safe_path(p):
    return p if p and os.path.exists(p) else None


def calculate_usability_score(soil_info, slope_class, water_dist):
    """
    Basic demo formula (will refine later):
    Soil quality + slope class + water availability.
    """

    if soil_info is None or len(soil_info) == 0:
        soil_score = 40
    else:
        soil_score = 70  # demo default

    slope_map = {
        "Flat": 100,
        "Gently Sloping": 75,
        "Moderately Sloping": 50,
        "Steep": 20
    }
    slope_score = slope_map.get(slope_class, 50)

    if water_dist is None:
        water_score = 50
    else:
        if water_dist < 200:
            water_score = 100
        elif water_dist < 500:
            water_score = 70
        else:
            water_score = 40

    return int((soil_score + slope_score + water_score) / 3)


def calculate_confidence_score(soil_info, altitudes):
    """
    Simple demo confidence calculator
    """
    soil_ok = 80 if soil_info else 50
    altitude_ok = 80 if all(a is not None for a in altitudes) else 50
    return int((soil_ok + altitude_ok) / 2)


def calculate_land_health(soil_info, slope_percent):
    """
    Demo formula for now.
    """
    base = 70
    if slope_percent > 15:
        base -= 20
    return base


def process_patches(mask, image_path):
    img = load_image(image_path)
    meta = extract_metadata_dummy()

    gps = GPSMapper.from_center(
        center_lat=meta["center_lat"],
        center_lon=meta["center_lon"],
        image_width=img.shape[1],
        image_height=img.shape[0],
        deg_per_pixel_lat=0.00002,
        deg_per_pixel_lon=0.00002
    )

    patch_data = extract_patch_coordinates(mask, gps)

    soil_db = safe_path("soil/soil_database.json")
    soil_extractor = SoilExtractor(soil_db) if soil_db else None

    dem_path = safe_path("terrain/dem_sample.npy")
    dem_loader = None
    if dem_path:
        try:
            dem_loader = DEMLoader(dem_path)
        except Exception as e:
            warnings.warn(f"DEM load error: {e}")

    slope_calc = SlopeCalculator()

    water_path = safe_path("water/water_sources.json")
    water_checker = WaterDistanceChecker(water_path) if water_path else None

    owner_path = safe_path("ownership/land_boundary.json")
    owner_checker = OwnershipChecker(owner_path) if owner_path else None

    results = []

    for patch in patch_data:
        gps_points = patch["gps_points"]

        # Soil
        soil_types = soil_extractor.get_soil_for_points(gps_points) if soil_extractor else None

        # Altitudes
        altitudes = dem_loader.get_region_altitudes(gps_points) if dem_loader else [None] * len(gps_points)

        # Slope
        slope = slope_calc.calculate_slope_percent(altitudes, gps_points)
        slope_class = slope_calc.classify_slope(slope)

        # Water
        water_dist = water_checker.nearest_water_distance(gps_points) if water_checker else None

        # Ownership
        ownership = owner_checker.check_ownership(gps_points) if owner_checker else None

        # ──────────────────────────────────────────────
        # ⭐ THE THREE NEW VALUES (inserted here)
        # ──────────────────────────────────────────────
        usability = calculate_usability_score(soil_types, slope_class, water_dist)
        confidence = calculate_confidence_score(soil_types, altitudes)
        land_health = calculate_land_health(soil_types, slope)
        # ──────────────────────────────────────────────

        results.append({
            "patch_id": patch["patch_id"],
            "soil": soil_types,
            "altitude": altitudes,
            "slope_percent": slope,
            "slope_class": slope_class,
            "water_distance_m": water_dist,
            "ownership": ownership,
            "gps_points": gps_points,

            # NEW VALUES
            "usability_score": usability,
            "confidence_score": confidence,
            "land_health_score": land_health
        })

    return results


if __name__ == "__main__":
    print("Member 2 GIS Pipeline Running...")

    sample_mask = np.array([
        [0, 1, 1],
        [0, 1, 1],
        [2, 2, 0]
    ])

    if not os.path.exists("sample.jpg"):
        from PIL import Image
        arr = (np.ones((200, 300, 3)) * 150).astype(np.uint8)
        Image.fromarray(arr).save("sample.jpg")

    out = process_patches(sample_mask, "sample.jpg")
    print(json.dumps(out, indent=2, default=str))
