"""
soil_extractor.py
Robust soil extractor. Exposes:
- SoilExtractor(soil_db_path)
- get_soil_info(lat, lon)
- get_soil_for_points(gps_points)
"""
import json
import math
from typing import Optional, Dict, List, Tuple

class SoilExtractor:
    def __init__(self, soil_db_path: str):
        try:
            with open(soil_db_path, "r", encoding="utf-8") as f:
                self.soil_data = json.load(f)
        except Exception as e:
            raise RuntimeError(f"Error loading Soil database '{soil_db_path}': {e}")

        if not isinstance(self.soil_data, list):
            raise RuntimeError("Soil database must be a JSON list of records")

    def _haversine_distance(self, lat1, lon1, lat2, lon2) -> float:
        R = 6371000.0
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = math.sin(dlat/2.0)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2.0)**2
        c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
        return R * c

    def get_soil_info(self, lat: float, lon: float) -> Optional[Dict]:
        if not self.soil_data:
            return None
        best = None
        min_d = float("inf")
        for rec in self.soil_data:
            try:
                rlat = float(rec.get("lat"))
                rlon = float(rec.get("lon"))
            except Exception:
                continue
            d = self._haversine_distance(lat, lon, rlat, rlon)
            if d < min_d:
                min_d = d
                best = rec
        if best is None:
            return None
        return {
            "soil_type": best.get("soil_type"),
            "pH": best.get("pH"),
            "moisture_class": best.get("moisture_class"),
            "organic_matter": best.get("organic_matter"),
            "distance_m": min_d
        }

    def get_soil_for_points(self, gps_points: List[Tuple[float,float]]) -> List[Optional[Dict]]:
        return [self.get_soil_info(lat, lon) for (lat, lon) in gps_points]

# Quick local test when running this file directly (optional)
if __name__ == "__main__":
    print("Running quick SoilExtractor self-test...")
    # don't crash if no db — create sample
    import os
    sample_db = "soil/soil_database.json"
    if not os.path.exists(sample_db):
        os.makedirs(os.path.dirname(sample_db), exist_ok=True)
        sample = [
            {"lat": 17.2023, "lon": 78.4021, "soil_type": "Loamy", "pH": 6.5, "moisture_class": "Medium", "organic_matter": "High"},
            {"lat": 17.2489, "lon": 78.4499, "soil_type": "Sandy", "pH": 6.8, "moisture_class": "Low", "organic_matter": "Low"}
        ]
        with open(sample_db, "w", encoding="utf-8") as f:
            json.dump(sample, f, indent=2)

    se = SoilExtractor(sample_db)
    points = [(17.2023,78.4021),(17.2489,78.4499),(0,0)]
    print("Input points:", points)
    for i, out in enumerate(se.get_soil_for_points(points)):
        print(" Point", i, ":", out)
