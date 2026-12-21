import numpy as np


def points_in_box(points, box):
    local = (points - box.center) @ box.rotation_matrix           # points in the box's own axes
    half = np.array([box.wlh[1], box.wlh[0], box.wlh[2]]) / 2     # length, width, height
    return np.all(np.abs(local) <= half, axis=1)


def filter_clusters(points, clusters, plane, max_length=12.0, max_height=4.0, min_top=0.3):
    """Keep clusters that are object-sized and rise above the road."""
    a, b, c, d = plane
    if c < 0:                                                      # make the normal point up
        a, b, c, d = -a, -b, -c, -d
    above = (points @ np.array([a, b, c]) + d) / np.sqrt(a * a + b * b + c * c)

    kept = []
    for cl in clusters:
        extent = points[cl].max(axis=0) - points[cl].min(axis=0)
        if extent[:2].max() <= max_length and extent[2] <= max_height and above[cl].max() >= min_top:
            kept.append(cl)
    return kept


def evaluate(points, clusters, boxes, iou_threshold=0.5, min_points=10):
    """Match clusters to annotated cars and pedestrians by point-set IoU."""
    objects = [b for b in boxes if b.name.startswith(("vehicle.car", "human.pedestrian"))]

    # one boolean row per cluster: which points belong to it
    cluster_masks = np.zeros((len(clusters), len(points)), dtype=bool)
    for i, cl in enumerate(clusters):
        cluster_masks[i, cl] = True

    matched = np.zeros(len(clusters), dtype=bool)
    tp = detectable = detectable_tp = 0

    for box in objects:
        obj = points_in_box(points, box)                           # points owned by this object
        shared = (cluster_masks & obj).sum(axis=1)
        union = (cluster_masks | obj).sum(axis=1)
        iou = shared / union

        is_match = len(iou) > 0 and iou.max() >= iou_threshold
        if is_match:
            matched[iou.argmax()] = True
            tp += 1

        if obj.sum() >= min_points:                                # object has enough points to find
            detectable += 1
            detectable_tp += int(is_match)

    fp = int((~matched).sum())
    fn = len(objects) - tp
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / len(objects),
        "detectable": detectable,
        "recall_detectable": detectable_tp / detectable if detectable else 0.0,
    }