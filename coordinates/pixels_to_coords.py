"""
pixels_to_coords.py
Convert labeled mask patches into GPS points via GPSMapper.
This version extracts patch boundaries (contours) and converts contour points
to GPS instead of every single pixel to reduce load.
Requires: numpy, optionally cv2 for contour detection (best).
"""

import numpy as np

def extract_patch_coordinates(mask_image, gps_mapper, use_contours=True):
    """
    mask_image: 2D numpy array with integers: 0=background, 1..N patch ids
    gps_mapper: GPSMapper instance (with pixel_to_gps(x,y))
    """
    if mask_image is None:
        raise ValueError("mask image is None")

    if not isinstance(mask_image, np.ndarray):
        raise TypeError("mask must be numpy array")

    # get unique patches
    patch_ids = np.unique(mask_image)
    patch_ids = patch_ids[patch_ids != 0]

    results = []

    try:
        import cv2
        can_contour = True
    except Exception:
        can_contour = False

    for pid in patch_ids:
        ys, xs = np.where(mask_image == pid)

        if len(xs) == 0:
            continue

        pixel_points = list(zip(xs.tolist(), ys.tolist()))

        # try to reduce points using contour (if cv2 available)
        gps_points = []
        if can_contour and use_contours:
            # build binary mask for this patch
            patch_mask = (mask_image == pid).astype('uint8') * 255
            contours, _ = cv2.findContours(patch_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            pts = []
            for c in contours:
                for p in c:
                    x, y = int(p[0][0]), int(p[0][1])
                    pts.append((x, y))
            if not pts:
                pts = pixel_points[:min(200, len(pixel_points))]  # fallback sample
            chosen_pixels = pts
        else:
            # fallback: sample up to 200 pixels equally spaced
            if len(pixel_points) > 200:
                step = max(1, len(pixel_points)//200)
                chosen_pixels = pixel_points[::step]
            else:
                chosen_pixels = pixel_points

        for (px, py) in chosen_pixels:
            lat, lon = gps_mapper.pixel_to_gps(px, py)
            gps_points.append((lat, lon))

        results.append({
            "patch_id": int(pid),
            "pixel_points": chosen_pixels,
            "gps_points": gps_points
        })

    return results
