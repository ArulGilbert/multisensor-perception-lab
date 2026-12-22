# Multisensor Perception Lab

A long-term learning and engineering project on **robotics perception**: understanding how LiDAR and cameras see the world, and building the algorithms that turn raw sensor data into objects, tracks and scene understanding.

The work is done milestone by milestone on the **nuScenes v1.0-mini** dataset. The emphasis is on *understanding*: algorithms are implemented from first principles where practical (using libraries only for fundamentals such as linear algebra and KD-tree queries), tested on small synthetic cases before real data, visualised, and documented in notebooks.

> **Status in one line:** LiDAR loading, coordinate transformations, and RANSAC ground segmentation are implemented and documented. Euclidean clustering (KD-tree + BFS) with a range-dependent `eps`, a size and height filter, and an IoU-based evaluation against nuScenes annotations is implemented. It has been tested on a synthetic set and on two real scans, but only **one annotated scan** has been evaluated, so the comparisons are a hint, not a measurement. Everything under "Planned" is future work.

## Contents

- [Objectives](#objectives)
- [Current progress](#current-progress)
- [Repository structure](#repository-structure)
- [Environment and setup](#environment-and-setup)
- [Dataset](#dataset)
- [Implemented modules and scripts](#implemented-modules-and-scripts)
- [Notebooks](#notebooks)
- [Visual results](#visual-results)
- [Roadmap](#roadmap)
- [Engineering practices](#engineering-practices)

## Objectives

The current focus is the first major project: **LiDAR-based 3D perception on nuScenes**. Broader areas the repository is intended to grow into:

- LiDAR point-cloud processing, segmentation and clustering
- Camera-LiDAR calibration and projection
- 3D object detection
- Multi-object tracking
- Camera-LiDAR sensor fusion
- Later topics: visual SLAM, ROS 2, mobile-robot navigation, simulation (CARLA), physical AI

## Current progress

| Area | State | Evidence |
|---|---|---|
| Dataset exploration (scenes, samples, calibration, ego pose, annotations) | Done | `scripts/explore_dataset.py`, `notebooks/01_nuscenes_dataset.ipynb` |
| LiDAR loading and inspection (format, ranges, rings, density vs range) | Done | `src/dataset/pointcloud.py`, `scripts/inspect_lidar.py`, `notebooks/03_lidar_scan.ipynb` |
| Coordinate frames, homogeneous transforms, LiDAR to camera chain | Done (code is in a script and the notebook, not yet in `src/calibration/`) | `scripts/explore_dataset.py`, `notebooks/02_coordinate_transforms.ipynb` |
| Ground segmentation: orientation-constrained RANSAC + SVD refinement | Done, tested on a synthetic cloud and 5 real scans | `src/detection/ground_segmentation.py`, `scripts/test_*.py`, `notebooks/04_ground_segmentation.ipynb` |
| Euclidean clustering (KD-tree + BFS) | **Works, with a range-dependent `eps`, a size and height-above-road filter, and point-IoU evaluation (TP/FP/FN) on one annotated scan.** Known limits: most distant objects have too few points, close objects can be swallowed into structures, one scan only | `src/detection/clustering.py`, `src/detection/evaluation.py`, `scripts/test_clustering_*.py`, `notebooks/05_euclidean_clustering.ipynb` |
| 3D box fitting (oriented box from a cluster: yaw search, size prior) | **Works for cars, not for pedestrians.** Graded against annotations on about 50 scans: with the closeness criterion and size prior, 63% of cars from real clusters (89% from perfect clusters) reach IoU 0.5; pedestrian yaw is not recoverable. Most objects (about 600 of 950 cars) have under 10 points and are not graded | `src/detection/box_fitting.py`, `scripts/test_box_fitting*.py`, `scripts/evaluate_boxes.py`, `notebooks/06_bounding_box_fitting.ipynb` |
| Tracking, fusion, dashboard | Planned | none yet |

**What "tested" means here:** ground segmentation was validated on one synthetic dataset and five scans spread across the 404 LiDAR sweeps in v1.0-mini. That is a sanity check, not a robustness study. There are no automated unit tests yet (`tests/` does not exist).

## Repository structure

```text
multisensor-perception-lab/
├── assets/
│   └── screenshots/              # Figures used by the notebooks, grouped by topic
│       ├── coordinate_transforms/
│       ├── bounding_box_fitting/
│       ├── dataset_exploration/
│       ├── ground_segmentation/  # includes Open3D captures and camera_views/*.json
│       └── lidar_visualization/
├── configs/
│   └── nuscenes_config.yaml      # dataset version/root and sensor channel names
├── data/                         # NOT in Git. Place nuScenes here (see below)
│   └── raw/nuscenes/
├── notebooks/                    # One documentation notebook per topic
├── scripts/                      # Runnable experiments (run from the repo root)
├── src/
│   ├── calibration/              # transforms.py is an empty placeholder
│   ├── dataset/                  # pointcloud.py: LiDAR loader
│   ├── detection/                # ground_segmentation.py; clustering.py; evaluation.py; box_fitting.py
│   ├── fusion/                   # empty, planned
│   ├── tracking/                 # empty, planned
│   └── visualization/            # empty, planned
├── requirements.txt
└── README.md
```

`src/` holds reusable library code; `scripts/` holds experiments that call it. The `__init__.py` files turn the directories into importable packages (`from src.detection.ground_segmentation import ...`).

## Environment and setup

Verified against the repository's current environment:

- **OS:** Windows
- **Python:** 3.11.9, virtual environment in `.venv/` (excluded from Git)
- **Key pinned versions:** `numpy==1.26.4`, `scipy==1.17.1`, `open3d==0.20.0`, `nuscenes-devkit==1.2.0`, `matplotlib==3.11.2`, `pyquaternion==0.9.9`

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Notes:

- `requirements.txt` is a full `pip freeze` of the working environment (including Jupyter and unrelated packages), saved as UTF-16. It is kept as-is because it works for the current setup.
- NumPy is pinned below 2.0; the project previously hit compatibility problems between `nuscenes-devkit 1.2.0` and NumPy 2.x.
- Both `opencv-python` and `opencv-python-headless` appear in `requirements.txt`.

**Running scripts.** Scripts import from `src`, so run them from the repository root as modules:

```powershell
python -m scripts.test_ransac_plane            # synthetic ground-segmentation test
python -m scripts.test_ground_multiple_scans   # 5 real scans, prints a results table
python -m scripts.test_nuscenes_ground         # one real scan, opens several Open3D windows
```

(Scripts that open Open3D windows need a display and block until the window is closed.)

**Notebooks** locate the repository root automatically, so Jupyter can be started from anywhere inside the repo.

## Dataset

[nuScenes](https://www.nuscenes.org/) **v1.0-mini**: 10 scenes (about 20 s each), 404 keyframe samples, 31,206 `sample_data` records, 18,538 3D box annotations, recorded with a 32-beam roof LiDAR, 6 cameras and 5 radars.

The data is not committed. Download v1.0-mini from the nuScenes site and extract it so that the layout is:

```text
data/raw/nuscenes/
├── maps/
├── samples/     # LIDAR_TOP/*.pcd.bin, CAM_*/*.jpg, RADAR_*/...
├── sweeps/
└── v1.0-mini/   # JSON metadata tables
```

(The location is configured in `configs/nuscenes_config.yaml` and hard-coded as `data/raw/nuscenes` in the scripts.)

LiDAR files are raw float32 arrays with five values per point (x, y, z, intensity, ring), read with `np.fromfile(path, dtype=np.float32).reshape(-1, 5)`. For the `LIDAR_TOP` sensor frame, calibration shows **x right, y forward, z up**, tilted about 1.4 degrees relative to the vehicle. See `notebooks/03_lidar_scan.ipynb` and `notebooks/02_coordinate_transforms.ipynb`.

## Implemented modules and scripts

### `src/`

| File | Contents |
|---|---|
| `src/dataset/pointcloud.py` | `load_lidar_points(nusc, sample, channel)` returns an (N, 5) array and the `sample_data` record |
| `src/detection/ground_segmentation.py` | `fit_plane_ransac(points, ...)`: RANSAC with a 15 degree orientation constraint, SVD refinement and inlier recomputation. `refine_plane_svd(points)`. `plane_angle_from_vertical(plane)` |
| `src/detection/clustering.py` | `euclidean_clustering(points, eps, min_size, max_size)`: `cKDTree` radius queries with our own BFS; `eps` is one number or one per point; returns a list of index arrays. `range_based_eps(points)`: one `eps` per point that grows with range |
| `src/detection/evaluation.py` | `points_in_box`, `filter_clusters` (size and height above the road), `evaluate` (IoU matching to annotated cars and pedestrians, TP/FP/FN, precision and recall) |
| `src/detection/box_fitting.py` | `fit_min_area_box(points, criterion="area" or "closeness")`: oriented top-down box by searching the yaw (7 numbers: centre, size, yaw). `apply_size_prior(fit, kind)`: grows a partial-view box away from the sensor to a typical car or pedestrian size. `box_corners_2d`, `box_iou_2d`, `compare_to_annotation` |
| `src/calibration/transforms.py` | Empty (the transform helpers currently live in `scripts/explore_dataset.py` and the notebook) |

### `scripts/`

| Script | Purpose |
|---|---|
| `explore_dataset.py` | Walks nuScenes tables, builds the 4x4 transforms and the LiDAR to camera chain |
| `inspect_lidar.py` | LiDAR statistics, distance bands, density, vertical distribution, Open3D view |
| `analyze_lidar.py` | Vertical histogram and near-origin point analysis |
| `test_ransac_plane.py` | RANSAC on a synthetic plane plus obstacles |
| `test_nuscenes_ground.py` | Unconstrained/constrained RANSAC on a real scan, with Open3D visualisations |
| `test_ground_multiple_scans.py` | Ground segmentation on five evenly spaced scans |
| `segment_ground.py` | Empty placeholder |
| `test_clustering_synthetic.py` | Clustering on two blobs, noise and the far-pedestrian case, with known answers |
| `test_clustering_nuscenes.py` | Crop, ground removal, range-based clustering, height filter, annotation matching and precision/recall on one annotated scan, with an Open3D view |
| `test_box_fitting.py` | Box fit on synthetic cars with known yaw, size and centre, including the two-sided L-shape |
| `test_box_fitting_real.py` | Fits boxes to the real clusters of one annotated scan and prints centre, size, yaw errors and box IoU |
| `evaluate_boxes.py` | The same grading on every 8th scan of v1.0-mini, with medians and success rates per class and variant |

## Notebooks

| Notebook | Topic | Status |
|---|---|---|
| `01_nuscenes_dataset.ipynb` | nuScenes tables, token relationships, annotations, sensor timing | Complete |
| `02_coordinate_transforms.ipynb` | Frames, rigid transforms, homogeneous matrices, quaternions, LiDAR to camera chain, validation by projection | Complete |
| `03_lidar_scan.ipynb` | LiDAR file format, frame, rings, beam geometry, density vs range | Complete |
| `04_ground_segmentation.ipynb` | Plane geometry, RANSAC, SVD refinement, failure case, orientation constraint, validation | Complete |
| `00_early_notes.ipynb` | Early free-form notes (dataset layout, first transform derivation) | Informal notes, superseded by the notebooks above |
| `05_euclidean_clustering.ipynb` | KD-tree, BFS, parameters, precision/recall, real scans, size and height filters, range-dependent `eps`, IoU evaluation, limitations | Complete for one annotated scan |
| `06_bounding_box_fitting.ipynb` | Seven box numbers, yaw, cos/sin and turned axes, minimum-area search, L-shape bias, real clusters vs annotations, size prior, many-scan grading, closeness criterion | Complete |

The notebooks were executed with outputs saved, and write their figures to `assets/screenshots/<topic>/`.

## Visual results

**LiDAR points projected onto the front camera** using the full LiDAR to ego to global to ego to camera chain (validation of the transform maths):

![LiDAR projected onto CAM_FRONT](assets/screenshots/coordinate_transforms/lidar_projected_on_cam_front.png)

**Ground segmentation: unconstrained RANSAC picks a steep non-ground plane; the orientation constraint fixes it** (grey = other, green = inliers):

![Unconstrained vs constrained RANSAC](assets/screenshots/ground_segmentation/unconstrained_vs_constrained.png)

**Point density falls steeply with range**, the main motivation for the upcoming clustering experiments:

![Point density versus range](assets/screenshots/lidar_visualization/point_density_vs_range.png)

## Roadmap

**Completed**

- [x] Repository setup, nuScenes mini dataset, configuration
- [x] Dataset structure exploration
- [x] Coordinate frames and transformations
- [x] LiDAR loading, inspection and visualisation
- [x] RANSAC ground segmentation with SVD refinement and orientation constraint
- [x] Euclidean clustering (KD-tree + BFS), range-dependent `eps`, IoU evaluation
- [x] Oriented 3D box fitting, evaluated against annotations on about 50 scans

**In progress**

- [ ] Clustering and box fitting: Euclidean clustering and oriented box fitting (size prior, closeness yaw) are done and graded on about 50 scans. Still to do: reduce cluster fragmentation of cars (63% vs 89% success with perfect clusters) and stop fitting pedestrian yaw

**Planned** (in rough order)

- [ ] Move transform helpers into `src/calibration/transforms.py` and add unit tests
- [ ] Preprocessing: crop the ego vehicle's own returns, range limits
- [ ] Camera intrinsics and a proper LiDAR-camera projection module
- [ ] Multi-object tracking
- [ ] Camera-LiDAR sensor fusion
- [ ] Interactive Streamlit dashboard (scenes, images, point clouds, boxes, tracks) as the final integration step
- [ ] Later topics: visual SLAM / ORB-SLAM3, ROS 2, navigation, CARLA simulation

## Engineering practices

- **Modular code:** reusable logic in `src/`, experiments in `scripts/`, explanations in `notebooks/`.
- **Understand first:** each algorithm is derived and tested on small or synthetic data before it is applied to real scans; intermediate results are visualised.
- **Reproducibility:** random processes use fixed seeds (RANSAC uses `random_state=42` by default); notebooks regenerate their tables and figures from code.
- **Honest validation:** limitations and failure cases are documented next to the results.
- **Documentation:** every major topic gets a notebook with theory, implementation, experiments, figures and takeaways. Figures are saved under `assets/screenshots/`.
- **Not yet in place:** automated tests and continuous integration. Adding unit tests for the `src/` modules is on the roadmap.
