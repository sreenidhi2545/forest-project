"""
slope_calculator.py
Two helpers:
- calculate_slope_percent: pairwise point slope heuristic
- classify_slope
"""
import numpy as np
from typing import List, Tuple

class SlopeCalculator:
    def __init__(self):
        pass

    def _latlon_to_meters(self, lat1, lon1, lat2, lon2):
        # Haversine approximate
        R = 6378137.0
        dlat = np.radians(lat2 - lat1)
        dlon = np.radians(lon2 - lon1)
        a = np.sin(dlat/2.0)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2.0)**2
        c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
        return R * c

    def calculate_slope_percent(self, altitudes: List[float], gps_points: List[Tuple[float,float]]) -> float:
        if not altitudes or not gps_points or len(altitudes) < 2:
            return 0.0

        slopes = []
        for i in range(1, len(gps_points)):
            a1 = altitudes[i-1]
            a2 = altitudes[i]
            if a1 is None or a2 is None:
                continue
            (lat1, lon1) = gps_points[i-1]
            (lat2, lon2) = gps_points[i]
            horiz = self._latlon_to_meters(lat1, lon1, lat2, lon2)
            if horiz == 0:
                continue
            vert = abs(a2 - a1)
            slopes.append((vert / horiz) * 100.0)

        if not slopes:
            return 0.0
        return float(np.median(slopes))

    def classify_slope(self, slope_percent: float) -> str:
        if slope_percent < 3:
            return "Flat"
        elif slope_percent < 8:
            return "Gently Sloping"
        elif slope_percent < 15:
            return "Moderately Sloping"
        else:
            return "Steep"
