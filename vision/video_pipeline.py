import cv2
import json
import numpy as np
import os

from image_pipeline import process_image


def process_video(video_path, frame_interval=30):
    """
    Process a video file and run the image pipeline on sampled frames.
    """

    # Check valid video file extensions
    valid_ext = (".mp4", ".avi", ".mov", ".mkv")
    if not video_path.lower().endswith(valid_ext):
        raise ValueError(f"Invalid file type.\nExpected a VIDEO ({valid_ext}), got: {video_path}")

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    frame_results = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            temp_path = "temp_frame.jpg"
            cv2.imwrite(temp_path, frame)

            result = process_image(temp_path)
            frame_results.append(result[0])

        frame_count += 1

    cap.release()

    if len(frame_results) == 0:
        return {"error": "No frames processed from the video."}

    avg_slope = np.mean([r["slope_percent"] for r in frame_results])

    soil_types = [r["soil"][0]["soil_type"] for r in frame_results]
    dominant_soil = max(set(soil_types), key=soil_types.count)

    avg_health = int(np.mean([r["land_health_score"] for r in frame_results]))

    final_output = [{
        "patch_id": 1,
        "soil": [{
            "soil_type": dominant_soil,
            "pH": "visual-estimate-only",
            "moisture_class": "Moderate",
            "organic_matter": 3.0,
            "distance_m": "video-based-only"
        }],
        "altitude": "not available (video demo)",
        "slope_percent": float(avg_slope),
        "slope_class": (
            "Flat" if avg_slope < 5 else
            "Moderate" if avg_slope < 12 else
            "Steep"
        ),
        "water_distance_m": "not visible in video",
        "ownership": "not detectable (video demo)",
        "gps_points": "not available (demo)",
        "usability_score": 80,
        "confidence_score": 75,
        "land_health_score": avg_health
    }]

    return final_output


if __name__ == "__main__":
    video_path = input("Enter video path (example: ../assets/videos/video1.mp4): ").strip()
    output = process_video(video_path)
    print(json.dumps(output, indent=4))