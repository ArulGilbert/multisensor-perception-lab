import time
from pathlib import Path

import numpy as np
import open3d as o3d
from nuscenes.nuscenes import NuScenes

from src.detection.clustering import euclidean_clustering, range_based_eps
from src.detection.evaluation import evaluate, filter_clusters, points_in_box
from src.detection.ground_segmentation import fit_plane_ransac

SAMPLE_TOKEN = "3950bd41f74548429c0f7700ff3d8269"
LIDAR_FILE = "n008-2018-08-01-15-16-36-0400__LIDAR_TOP__1533151604048025.pcd.bin"
IOU_THRESHOLD = 0.5

# 1. load the scan (x, y, z, intensity, ring), keep xyz
lidar_path = Path("data/raw/nuscenes/samples/LIDAR_TOP") / LIDAR_FILE
points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)[:, :3]
print("total points:", len(points))

# 2. crop the car-roof returns within 1 m of the sensor
points = points[np.linalg.norm(points, axis=1) > 1.0]
print("after crop:", len(points))

# 3. remove the ground
plane, ground_mask = fit_plane_ransac(
    points, num_iterations=1000, distance_threshold=0.15, max_angle_degrees=15
)
non_ground = points[~ground_mask]
print("non-ground points:", len(non_ground))
print("ground points:", ground_mask.sum())

# 4. cluster the non-ground points (range-based eps) and time it
start = time.perf_counter()
clusters = euclidean_clustering(non_ground, eps=range_based_eps(non_ground), min_size=10, max_size=5000)
elapsed = time.perf_counter() - start

sizes = sorted((len(c) for c in clusters), reverse=True)
print(f"clusters: {len(clusters)}  (took {elapsed:.2f} s)")
print("sizes:", sizes)
print("points in clusters:", sum(sizes), "of", len(non_ground))

# effect of a fixed eps
for eps in [0.3, 0.5, 0.8, 1.2]:
    result = euclidean_clustering(non_ground, eps=eps, min_size=10, max_size=5000)
    s = sorted((len(c) for c in result), reverse=True)
    print(f"eps={eps}: {len(result)} clusters, largest {s[:3]}, "
          f"clustered {sum(s)} of {len(non_ground)}")

# 5. size of each cluster in metres (bounding box)
extents = np.array([non_ground[c].max(axis=0) - non_ground[c].min(axis=0)
                    for c in clusters])
length = extents[:, :2].max(axis=1)   # longest horizontal side
height = extents[:, 2]                # thickness: highest z minus lowest z

# 6. height of each cluster above the ground plane
a, b, c, d = plane
if c < 0:                             # make the plane normal point up
    a, b, c, d = -a, -b, -c, -d
above = (non_ground @ np.array([a, b, c]) + d) / np.sqrt(a * a + b * b + c * c)
bottom = np.array([above[cl].min() for cl in clusters])
top = np.array([above[cl].max() for cl in clusters])

# 7. annotated boxes (already in the LiDAR frame)
nusc = NuScenes(version="v1.0-mini", dataroot="data/raw/nuscenes", verbose=False)
sample = nusc.get("sample", SAMPLE_TOKEN)
_, boxes, _ = nusc.get_sample_data(sample["data"]["LIDAR_TOP"])

# label[i] = index of the cluster that point i belongs to, -1 if none
label = np.full(len(non_ground), -1)
for k, cl in enumerate(clusters):
    label[cl] = k

covered = []   # (kind, distance, cluster index) for every object that has a cluster
for box in boxes:
    if not box.name.startswith(("vehicle.car", "human.pedestrian")):
        continue
    dist = np.linalg.norm(box.center[:2])
    inside = points_in_box(non_ground, box)
    kind = "car" if "car" in box.name else "ped"
    if inside.sum() == 0:
        print(f"{kind} {dist:5.1f} m  no non-ground points inside")
        continue
    k = np.bincount(label[inside] + 1).argmax() - 1   # most common cluster in the box
    if k < 0:
        print(f"{kind} {dist:5.1f} m  {inside.sum():3d} points inside, none clustered")
    else:
        covered.append((kind, dist, k))
        print(f"{kind} {dist:5.1f} m  {inside.sum():3d} points inside, cluster {k}: "
              f"{len(clusters[k])} pts, length {length[k]:.1f} m, thickness {height[k]:.2f} m")

# do the two close pedestrians separate at a smaller eps?
close_peds = [bx for bx in boxes
              if bx.name.startswith("human.pedestrian") and np.linalg.norm(bx.center[:2]) < 10]

for eps in [0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
    result = euclidean_clustering(non_ground, eps=eps, min_size=10, max_size=5000)
    lab = np.full(len(non_ground), -1)
    for k, cl in enumerate(result):
        lab[cl] = k
    ids = [np.bincount(lab[points_in_box(non_ground, bx)] + 1).argmax() - 1 for bx in close_peds]
    if -1 in ids:
        state = "at least one pedestrian not clustered"
    elif ids[0] == ids[1]:
        state = "same cluster"
    else:
        state = "different clusters"
    print(f"eps={eps}: clusters {ids} -> {state}")


def report(name, result):
    lab = np.full(len(non_ground), -1)
    for k, cl in enumerate(result):
        lab[cl] = k
    covered_count = 0
    for box in boxes:
        if not box.name.startswith(("vehicle.car", "human.pedestrian")):
            continue
        inside = points_in_box(non_ground, box)
        if inside.sum() == 0:
            continue
        k = np.bincount(lab[inside] + 1).argmax() - 1
        if k >= 0:
            covered_count += 1
            print(f"    {name.strip()}: {np.linalg.norm(box.center[:2]):5.1f} m, "
                  f"{inside.sum()} points in box, cluster has {len(result[k])}")
    ids = [np.bincount(lab[points_in_box(non_ground, bx)] + 1).argmax() - 1 for bx in close_peds]
    print(f"{name}: {len(result)} clusters, {sum(len(cl) for cl in result)} clustered points, "
          f"{covered_count} of 30 objects covered, close pedestrians in clusters {ids}")


variants = {
    "fixed 0.5": euclidean_clustering(non_ground, eps=0.5, min_size=10, max_size=5000),
    "fixed 0.3": euclidean_clustering(non_ground, eps=0.3, min_size=10, max_size=5000),
    "range-based": euclidean_clustering(non_ground, eps=range_based_eps(non_ground),
                                        min_size=10, max_size=5000),
}

for name, result in variants.items():
    report(name, result)

# 8. evaluation: match clusters to annotated cars and pedestrians by point-set IoU
print(f"\nevaluation at IoU threshold {IOU_THRESHOLD}")
for name, result in variants.items():
    for stage, cls in [("all clusters", result),
                       ("after filter", filter_clusters(non_ground, result, plane))]:
        r = evaluate(non_ground, cls, boxes, iou_threshold=IOU_THRESHOLD)
        print(f"{name:12s} {stage:13s} TP {r['tp']} FP {r['fp']} FN {r['fn']} | "
              f"precision {r['precision']:.2f}, recall {r['recall']:.2f}, "
              f"recall of {r['detectable']} detectable {r['recall_detectable']:.2f}")

print("\nrange-based, after filter, for different IoU thresholds:")
best = filter_clusters(non_ground, variants["range-based"], plane)
for thr in [0.3, 0.5, 0.7]:
    r = evaluate(non_ground, best, boxes, iou_threshold=thr)
    print(f"IoU threshold {thr}: TP {r['tp']} FP {r['fp']} FN {r['fn']}")

# 9. height above ground: real objects versus the flattest clusters
print("\nannotated objects that have a cluster (height above the road):")
for kind, dist, k in covered:
    print(f"{kind} {dist:5.1f} m  cluster {k}: bottom {bottom[k]:.2f} m, top {top[k]:.2f} m")

print("\nten clusters whose top is lowest above the road:")
for k in np.argsort(top)[:10]:
    print(f"cluster {k}: {len(clusters[k]):3d} pts, bottom {bottom[k]:.2f} m, "
          f"top {top[k]:.2f} m, length {length[k]:.1f} m")

print("\nclusters kept for different minimum 'top' values:")
for min_top in [0.2, 0.3, 0.5, 0.8, 1.0]:
    keep = (length <= 12.0) & (height <= 4.0) & (top >= min_top)
    print(f"top >= {min_top}: keep {keep.sum()} of {len(clusters)}")

# 10. size and height filter
is_object = (length <= 12.0) & (height <= 4.0) & (top >= 0.3)
print("object-sized clusters:", is_object.sum(), "of", len(clusters))

# 11. view: object clusters random colours, rejected structures red, unclustered grey
rng = np.random.default_rng(0)
colors = np.full((len(non_ground), 3), 0.6)
for cl, ok in zip(clusters, is_object):
    colors[cl] = rng.random(3) if ok else [1.0, 0.0, 0.0]

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(non_ground)
pcd.colors = o3d.utility.Vector3dVector(colors)

axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=3.0)
o3d.visualization.draw_geometries([pcd, axes], window_name="Euclidean clusters")
