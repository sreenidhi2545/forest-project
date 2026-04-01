"""
water_distance.py
Simple nearest-water lookup using a local JSON of water point coordinates.
If no file provided or empty, methods return None.
"""

import json
import math
from typing import List, Tuple, Optional

def haversine_meters(a: Tuple[float,float], b: Tuple[float,float]) -> float:
    R = 6371000.0
    lat1, lon1 = math.radians(a[0]), math.radians(a[1])
    lat2, lon2 = math.radians(b[0]), math.radians(b[1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    aa = math.sin(dlat/2.0)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2.0)**2
    cc = 2 * math.atan2(math.sqrt(aa), math.sqrt(1-aa))
    return R * cc

class WaterDistanceChecker:
    def __init__(self, water_json_path: Optional[str] = None):
        self.water_points: List[Tuple[float,float]] = []
        if water_json_path:
            try:
                with open(water_json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                # Expect list of {"lat":..., "lon":...} or list of [lat,lon]
                for rec in data:
                    if isinstance(rec, dict):
                        self.water_points.append((float(rec.get("lat")), float(rec.get("lon"))))
                    elif isinstance(rec, (list, tuple)) and len(rec) >= 2:
                        self.water_points.append((float(rec[0]), float(rec[1])))
            except Exception:
                # keep empty and return None from methods
                self.water_points = []

    def nearest_water_distance(self, gps_points: List[Tuple[float,float]]) -> Optional[float]:
        """
        For a list of GPS points (patch), return the minimum distance (meters)
        to any water point. If no water points known, returns None.
        """
        if not self.water_points:
            return None

        min_dist = float("inf")
        for p in gps_points:
            for w in self.water_points:
                d = haversine_meters(p, w)
                if d < min_dist:
                    min_dist = d
        return float(min_dist) if min_dist != float("inf") else None
