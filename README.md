# Forest Project

Python-based land analysis project that combines:

- GIS-style patch analysis (pixel-to-GPS, soil lookup, slope, water distance, ownership)
- Vision-based demo analysis for images/videos (segmentation, depth-based slope, soil and vegetation health)

## Project Highlights

- Patch-level geospatial processing pipeline in `main_member2.py`
- Extended/defensive GIS pipeline in `test_member2.py`
- Vision demo pipeline for single images in `vision/image_pipeline.py`
- Vision demo pipeline for videos in `vision/video_pipeline.py`
- Local JSON/NumPy data sources for soil, water, terrain DEM, and ownership boundary

## Folder Structure

```text
forest project/
|- main_member2.py
|- test_member2.py
|- sample.jpg
|- dem_sample.npy
|- soil_database.json
|- coordinates/
|- soil/
|- terrain/
|- water/
|- ownership/
|- vision/
|- assets/
```

## Requirements

Core GIS pipeline:

- Python 3.10+
- `numpy`
- `opencv-python`

Vision pipeline (optional, heavier):

- `torch`
- `torchvision`
- `Pillow`

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install numpy opencv-python pillow
```

If you also want the vision models:

```powershell
pip install torch torchvision
```

## Run

Run GIS pipeline (basic):

```powershell
python main_member2.py
```

Run GIS pipeline (extended demo scores):

```powershell
python test_member2.py
```

Run image vision pipeline:

```powershell
python vision\image_pipeline.py
```

Run video vision pipeline:

```powershell
python vision\video_pipeline.py
```

## What the GIS Output Includes

For each detected patch, output includes:

- `patch_id`
- `soil`
- `altitude`
- `slope_percent`
- `slope_class`
- `water_distance_m`
- `ownership`
- `gps_points`

`test_member2.py` additionally includes:

- `usability_score`
- `confidence_score`
- `land_health_score`

## Notes

- Current metadata in the GIS pipeline is dummy/placeholder and should be replaced with real EXIF or map metadata.
- DEM and boundary lookups are local-file based and return `None` when coordinates fall outside available data.
- Vision model outputs are demo-oriented heuristics and may need retraining/calibration for production use.

## Sample Data Included

- Sample image: `sample.jpg`
- DEM files: `dem_sample.npy`, `terrain/dem_sample.npy`, `terrain/dem_sample_meta.json`
- Water points: `water/water_sources.json`
- Soil data: `soil/soil_database.json`, `soil_database.json`
- Ownership polygons: `ownership/land_boundary.json`

