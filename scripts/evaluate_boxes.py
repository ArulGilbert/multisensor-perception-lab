import time
from collections import defaultdict

import numpy as np
from nuscenes.nuscenes import NuScenes

from src.detection.box_fitting import apply_size_prior, compare_to_annotation, fit_min_area_box
from src.detection.clustering import euclidean_clustering, range_based_eps
from src.detection.evaluation import points_in_box
from src.detection.ground_segmentation import fit_plane_ransac

STEP = 8                                     # use every 8th scan (about 50 of 404)
CRITERION = "closeness"                           # run once with "area", once with "closeness"

nusc = NuScenes(version="v1.0-mini", dataroot="data/raw/nuscenes", verbose=False)
results = defaultdict(list)                  # (kind, variant) -> [(centre, yaw, iou), ...]
skipped = defaultdict(int)                   # annotated objects with under 10 points

start = time.perf_counter()
samples = nusc.sample[::STEP]

for i, sample in enumerate(samples):
    # 1. load the scan and its annotated boxes
    path, boxes, _ = nusc.get_sample_data(sample["data"]["LIDAR_TOP"])
    points = np.fromfile(path, dtype=np.float32).reshape(-1, 5)[:, :3]
    points = points[np.linalg.norm(points, axis=1) > 1.0]

    # 2. ground removal and clustering
    plane, ground_mask = fit_plane_ransac(
        points, num_iterations=1000, distance_threshold=0.15, max_angle_degrees=15
    )
    non_ground = points[~ground_mask]
    clusters = euclidean_clustering(non_ground, eps=range_based_eps(non_ground),
                                    min_size=10, max_size=5000)
    label = np.full(len(non_ground), -1)
    for k, cl in enumerate(clusters):
        label[cl] = k

    # 3. grade every annotated car and pedestrian
    for box in boxes:
        if not box.name.startswith(("vehicle.car", "human.pedestrian")):
            continue
        kind = "car" if "car" in box.name else "ped"
        inside = points_in_box(non_ground, box)
        if inside.sum() < 10:
            skipped[kind] += 1
            continue

        k = np.bincount(label[inside] + 1).argmax() - 1      # best cluster for this object
        fits = {"in box": fit_min_area_box(non_ground[inside], criterion=CRITERION)}
        if k >= 0:
            fits["cluster"] = fit_min_area_box(non_ground[clusters[k]], criterion=CRITERION)
        for name in list(fits):
            fits[name + "+prior"] = apply_size_prior(fits[name], kind)

        for name, fit in fits.items():
            centre, _, _, yaw, iou = compare_to_annotation(fit, box)
            results[(kind, name)].append((centre, yaw, iou))

    print(f"scan {i + 1}/{len(samples)}  ({time.perf_counter() - start:.0f} s)")

# 4. summary per class and variant
print(f"\nskipped (under 10 points inside): {dict(skipped)}\n")
print(f"{'class':5s} {'variant':14s} {'n':>4s} {'centre':>7s} {'yaw':>6s} {'IoU':>5s} {'IoU>=0.5':>9s}")
for (kind, name), rows in sorted(results.items()):
    r = np.array(rows)
    print(f"{kind:5s} {name:14s} {len(r):4d} {np.median(r[:, 0]):7.2f} "
          f"{np.median(r[:, 1]):6.1f} {np.median(r[:, 2]):5.2f} {(r[:, 2] >= 0.5).mean():9.0%}")