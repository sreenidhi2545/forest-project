"""
main_member2.py
Main pipeline for Member 2 (GIS, Soil, Slope, Ownership, Water analysis).

This file integrates:
- Pixel → GPS mapping
- Soil extraction
- DEM / Altitude loading
- Slope calculation
- Water distance checking
- Ownership verification
"""

import cv2
import numpy as np

# Importing all modules from your folder structure
from coordinates.gps_mapping import GPSMapper
from coordinates.pixels_to_coords import extract_patch_coordinates
from soil.soil_extractor import SoilExtractor
from terrain.dem_loader import DEMLoader
from terrain.slope_calculator import SlopeCalculator
from water.water_distance import WaterDistanceChecker
from ownership.ownership_checker import OwnershipChecker


# ---------------------------------------------------
# STEP 1 — IMAGE LOADER
# ---------------------------------------------------
def load_image(path):
    """
    Loads an image using OpenCV (RGB format).
    """
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Cannot load image: {path}")

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------
# STEP 2 — DUMMY METADATA (REPLACED LATER WHEN EXIF IS GIVEN)
# ---------------------------------------------------
def extract_metadata_dummy():
    """
    Temporary placeholder function.
    When actual images arrive with EXIF GPS data, this will be replaced.

    For now we assume the reference GPS coordinates of the image.
    """

    return {
        "top_left": (17.12400, 78.54200),
        "top_right": (17.12400, 78.54400),
        "bottom_left": (17.12200, 78.54200)
    }


# ---------------------------------------------------
# STEP 3 — MAIN GIS PROCESSING PIPELINE
# ---------------------------------------------------
def process_patches(mask, image_path):
    """
    Full geo-processing for patches detected by Member 1.

    Input:
        mask (numpy array): segmentation output from Member 1
        image_path (str): image used for mapping

    Output:
        List of dict — full GIS results
    """

    # 1. Load image
    img = load_image(image_path)

    # 2. Load dummy metadata (later replaced by EXIF)
    meta = extract_metadata_dummy()

    # 3. Init GPS Mapper (final version)
    gps = GPSMapper(
        top_left_gps=meta["top_left"],
        top_right_gps=meta["top_right"],
        bottom_left_gps=meta["bottom_left"],
        image_width=img.shape[1],
        image_height=img.shape[0]
    )

    # 4. Convert mask patch pixels → GPS points
    patch_data = extract_patch_coordinates(mask, gps)

    # 5. Initialize all GIS modules
    soil_extractor = SoilExtractor("soil/soil_database.json")
    dem = DEMLoader("terrain/dem_sample.npy")  # Using NumPy DEM
    slope_calc = SlopeCalculator()
    water_checker = WaterDistanceChecker("water/water_sources.json")
    owner_checker = OwnershipChecker("ownership/land_boundary.json")

    results = []

    # 6. Process each patch
    for patch in patch_data:

        gps_points = patch["gps_points"]

        # Soil extraction
        soil_types = soil_extractor.get_soil_for_points(gps_points)

        # Altitude extraction
        altitudes = dem.get_region_altitudes(gps_points)

        # Slope calculation
        slope = slope_calc.calculate_slope_percent(altitudes, gps_points)
        slope_class = slope_calc.classify_slope(slope)

        # Water proximity
        water_dist = water_checker.nearest_water_distance(gps_points)

        # Land ownership
        owner = owner_checker.check_ownership(gps_points)

        # Store final results
        results.append({
            "patch_id": patch["patch_id"],
            "soil": soil_types,
            "altitude": altitudes,
            "slope_percent": slope,
            "slope_class": slope_class,
            "water_distance_m": water_dist,
            "ownership": owner,
            "gps_points": gps_points
        })

    return results


# ---------------------------------------------------
# DIRECT RUN TEST
# ---------------------------------------------------
if __name__ == "__main__":
    print("Member 2 GIS Pipeline Running...")

    sample_mask = np.array([
        [0, 1, 1],
        [0, 1, 1],
        [2, 2, 0]
    ])

    output = process_patches(sample_mask, "sample.jpg")
    print(output)
