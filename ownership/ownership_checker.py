"""
ownership_checker.py
Simple lookup using polygon membership from local JSON.
We implement a very lightweight point-in-polygon test (ray-casting).
Expect a JSON like:
{"government_zone": [[lat,lon],[lat,lon],...], "private_zone": [...] }
"""
import json
import os
from typing import List, Tuple, Optional

def _point_in_poly(x: float, y: float, poly: List[Tuple[float,float]]) -> bool:
    # ray-casting algorithm
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i][1], poly[i][0]  # lon, lat (x=lon,y=lat)
        xj, yj = poly[j][1], poly[j][0]
        intersect = ((yi > y) != (yj > y)) and \
                    (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        if intersect:
            inside = not inside
        j = i
    return inside

class OwnershipChecker:
    def __init__(self, boundary_json_path: Optional[str]):
        self.boundaries = {}
        if not boundary_json_path or not os.path.exists(boundary_json_path):
            return
        try:
            with open(boundary_json_path, "r", encoding="utf-8") as f:
                self.boundaries = json.load(f)
        except Exception:
            self.boundaries = {}

    def check_ownership(self, gps_points: List[Tuple[float,float]]) -> Optional[str]:
        """
        Returns 'Government', 'Private', or None if unknown.
        If any point lies in private zone, return 'Private' (conservative).
        """
        if not self.boundaries:
            return None

        # prepare polygons as list of (lat,lon) tuples
        gov = self.boundaries.get("government_zone", [])
        priv = self.boundaries.get("private_zone", [])

        # convert to expected format (list of (lat,lon))
        gov_poly = [(p[0], p[1]) for p in gov] if gov else []
        priv_poly = [(p[0], p[1]) for p in priv] if priv else []

        for (lat, lon) in gps_points:
            if priv_poly and _point_in_poly(lon, lat, priv_poly):
                return "Private"
            if gov_poly and _point_in_poly(lon, lat, gov_poly):
                return "Government"

        return None
