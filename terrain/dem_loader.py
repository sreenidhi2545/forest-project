"""
dem_loader.py
Lightweight DEM loader using numpy .npy and a small metadata JSON.
Safe for Windows (no GDAL).
"""
import numpy as np
import json
import os

class DEMLoader:
    def __init__(self, dem_path: str):
        if not dem_path.endswith(".npy"):
            raise ValueError("DEM must be a .npy file")

        if not os.path.exists(dem_path):
            raise FileNotFoundError(f"DEM file not found: {dem_path}")

        meta_path = dem_path.replace(".npy", "_meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"DEM metadata not found: {meta_path}")

        try:
            self.dem_data = np.load(dem_path)
        except Exception as e:
            raise RuntimeError(f"Error loading DEM array: {e}")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        # top-left lat/lon and per-pixel resolutions (degrees)
        self.lat0 = float(meta["lat0"])
        self.lon0 = float(meta["lon0"])
        self.lat_res = float(meta["lat_res"])
        self.lon_res = float(meta["lon_res"])

    def get_altitude(self, lat: float, lon: float):
        # Convert (lat,lon) to DEM indices, assuming lat decreases downward
        row = int(round((self.lat0 - lat) / self.lat_res))
        col = int(round((lon - self.lon0) / self.lon_res))

        if row < 0 or col < 0 or row >= self.dem_data.shape[0] or col >= self.dem_data.shape[1]:
            return None

        return float(self.dem_data[row, col])

    def get_region_altitudes(self, gps_points):
        return [self.get_altitude(lat, lon) for (lat, lon) in gps_points]
