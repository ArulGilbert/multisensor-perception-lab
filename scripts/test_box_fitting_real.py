from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from shapely.geometry import Polygon

from src.detection.box_fitting import apply_size_prior, box_corners_2d, fit_min_area_box
from src.detection.clustering import euclidean_clustering, range_based_eps
from src.detection.evaluation import points_in_box
from src.detection.ground_segmentation import fit_plane_ransac

SAMPLE_TOKEN = "3950bd41f74548429c0f7700ff3d8269"
LIDAR_FILE = "n008-2018-08-01-15-16-36-0400__LIDAR_TOP__1533151604048025.pcd.bin"

# 1. same pipeline as before: load, crop, remove ground, cluster
lidar_path = Path("data/raw/nuscenes/samples/LIDAR_TOP") / LIDAR_FILE
points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)[:, :3]
points = points[np.linalg.norm(points, axis=1) > 1.0]
plane, ground_mask = fit_plane_ransac(
    points, num_iterations=1000, distance_threshold=0.15, max_angle_degrees=15
)
non_ground = points[~ground_mask]
clusters = euclidean_clustering(non_ground, eps=range_based_eps(non_ground), min_size=10, max_size=5000)

label = np.full(len(non_ground), -1)          # cluster index of every point, -1 if none
for k, cl in enumerate(clusters):
    label[cl] = k

# 2. annotated boxes (LiDAR frame)
nusc = NuScenes(version="v1.0-mini", dataroot="data/raw/nuscenes", verbose=False)
sample = nusc.get("sample", SAMPLE_TOKEN)
_, boxes, _ = nusc.get_sample_data(sample["data"]["LIDAR_TOP"])


def box_iou_2d(a, b):
    """Top-down IoU of two boxes given as (cx, cy, length, width, yaw_deg)."""
    pa, pb = Polygon(box_corners_2d(*a)), Polygon(box_corners_2d(*b))
    inter = pa.intersection(pb).area
    return inter / (pa.area + pb.area - inter)


def compare(fit, box):
    """Errors between a fitted box and an annotated box."""
    length, width, height = box.wlh[1], box.wlh[0], box.wlh[2]
    R = box.rotation_matrix
    gt_yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))    # direction of the length axis

    centre_err = np.linalg.norm(fit["center"][:2] - box.center[:2])
    yaw_err = abs(fit["yaw"] - gt_yaw) % 180              # front/back cannot be told apart
    yaw_err = min(yaw_err, 180 - yaw_err)
    iou = box_iou_2d(
        (fit["center"][0], fit["center"][1], fit["size"][0], fit["size"][1], fit["yaw"]),
        (box.center[0], box.center[1], length, width, gt_yaw),
    )
    return centre_err, fit["size"][0] - length, fit["size"][1] - width, yaw_err, iou


print("columns: centre error (m), length error, width error, yaw error (deg), box IoU\n")

for box in boxes:
    if not box.name.startswith(("vehicle.car", "human.pedestrian")):
        continue
    kind = "car" if "car" in box.name else "ped"
    dist = np.linalg.norm(box.center[:2])
    inside = points_in_box(non_ground, box)
    if inside.sum() < 10:
        continue                                         # too few points to fit anything

    # (a) fit to the best cluster, (b) fit to all points inside the annotated box
    k = np.bincount(label[inside] + 1).argmax() - 1
    rows = []
    if k >= 0:
        rows.append(("cluster", len(clusters[k]), fit_min_area_box(non_ground[clusters[k]])))
    rows.append(("in box", inside.sum(), fit_min_area_box(non_ground[inside])))

    rows += [(name + "+prior", n, apply_size_prior(fit, kind)) for name, n, fit in rows]

    for name, n, fit in rows:
        ce, le, we, ye, iou = compare(fit, box)
        print(f"{kind} {dist:5.1f} m  {name:14s} {n:4d} pts  "
              f"centre {ce:4.2f}  length {le:+5.2f}  width {we:+5.2f}  "
              f"yaw {ye:5.1f}  IoU {iou:4.2f}")