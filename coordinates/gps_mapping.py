"""
gps_mapping.py
Pixel <-> GPS mapping utilities.
Supports two ways to initialize:
 - from corner coordinates (tl,tr,bl)
 - from center + degrees-per-pixel approximate mapping (from_center)
"""
from typing import Tuple

class GPSMapper:
    def __init__(self,
                 top_left_gps: Tuple[float,float],
                 top_right_gps: Tuple[float,float],
                 bottom_left_gps: Tuple[float,float],
                 image_width: int,
                 image_height: int):
        self.tl = top_left_gps
        self.tr = top_right_gps
        self.bl = bottom_left_gps
        self.w = int(image_width)
        self.h = int(image_height)

    @classmethod
    def from_center(cls, center_lat: float, center_lon: float,
                    image_width: int, image_height: int,
                    deg_per_pixel_lat: float = 1e-5,
                    deg_per_pixel_lon: float = 1e-5):
        """
        Build a mapper when you only have the image center and a rough degrees-per-pixel.
        deg_per_pixel_lat/lon = degrees covered by each pixel (approx).
        """
        half_w_deg = (image_width * deg_per_pixel_lon) / 2.0
        half_h_deg = (image_height * deg_per_pixel_lat) / 2.0

        # top-left
        tl = (center_lat + half_h_deg, center_lon - half_w_deg)
        # top-right
        tr = (center_lat + half_h_deg, center_lon + half_w_deg)
        # bottom-left
        bl = (center_lat - half_h_deg, center_lon - half_w_deg)

        return cls(tl, tr, bl, image_width, image_height)

    def pixel_to_gps(self, x: int, y: int):
        """
        Convert pixel (x,y) to (lat,lon).
        Uses bilinear interpolation between corners.
        """
        # clamp
        x = max(0, min(self.w-1, int(x)))
        y = max(0, min(self.h-1, int(y)))

        nx = x / max(1.0, (self.w - 1))
        ny = y / max(1.0, (self.h - 1))

        # interpolate lat
        top_lat = self.tl[0] + nx * (self.tr[0] - self.tl[0])
        left_lat = self.tl[0] + ny * (self.bl[0] - self.tl[0])
        lat = (top_lat + left_lat) / 2.0

        # interpolate lon
        top_lon = self.tl[1] + nx * (self.tr[1] - self.tl[1])
        left_lon = self.tl[1] + ny * (self.bl[1] - self.tl[1])
        lon = (top_lon + left_lon) / 2.0

        return float(lat), float(lon)
