
import numpy as np


def refine_plane_svd(points):
    """Refine a plane using the SVD of its inlier points."""

    if len(points) < 3:
        raise ValueError("At least 3 points are required.")

    centroid = np.mean(points, axis=0)
    centered_points = points - centroid

    _, _, vh = np.linalg.svd(
        centered_points,
        full_matrices=False
    )

    normal = vh[-1]
    normal = normal / np.linalg.norm(normal)

    d = -np.dot(normal, centroid)

    return np.append(normal, d)


def plane_angle_from_vertical(plane):
    """Calculate the angle between the plane normal and Z-axis."""

    normal = plane[:3]
    normal = normal / np.linalg.norm(normal)

    cos_angle = np.clip(abs(normal[2]), 0.0, 1.0)

    return np.degrees(np.arccos(cos_angle))


def fit_plane_ransac(
    points,
    num_iterations=500,
    distance_threshold=0.15,
    random_state=42,
    max_angle_degrees=15
):
    """
    Fit a plane using orientation-constrained RANSAC.

    Only planes whose normals are within max_angle_degrees
    of the vertical Z-axis are considered.
    """

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Points must have shape (N, 3).")

    if len(points) < 3:
        raise ValueError("At least 3 points are required.")

    if not np.all(np.isfinite(points)):
        raise ValueError("Points contain non-finite values.")

    rng = np.random.default_rng(random_state)

    best_plane = None
    best_inliers = None
    best_count = 0

    for _ in range(num_iterations):

        # 1. Randomly select three points
        indices = rng.choice(len(points), 3, replace=False)
        p1, p2, p3 = points[indices]

        # 2. Calculate plane normal using cross product
        v1 = p2 - p1
        v2 = p3 - p1

        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)

        # Skip degenerate samples
        if norm < 1e-6:
            continue

        normal = normal / norm

        # 3. Apply ground-orientation constraint
        angle = plane_angle_from_vertical(
            np.append(normal, 0.0)
        )

        if angle > max_angle_degrees:
            continue

        # 4. Calculate plane equation
        d = -np.dot(normal, p1)
        plane = np.append(normal, d)

        # 5. Calculate distances from all points to plane
        distances = np.abs(
            points @ normal + d
        )

        # 6. Identify inliers
        inliers = distances < distance_threshold
        inlier_count = np.count_nonzero(inliers)

        # 7. Keep the plane with maximum inliers
        if inlier_count > best_count:
            best_count = inlier_count
            best_plane = plane
            best_inliers = inliers

    if best_plane is None:
        raise RuntimeError(
            "No valid plane found. Try increasing max_angle_degrees."
        )

    # 8. Refine the best plane using SVD
    refined_plane = refine_plane_svd(points[best_inliers])

    refined_angle = plane_angle_from_vertical(refined_plane)

    if refined_angle > max_angle_degrees:
        raise RuntimeError(
            "Refined plane violates the orientation constraint. "
            "Try adjusting max_angle_degrees."
        )

    # 9. Recalculate inliers using the refined plane
    normal = refined_plane[:3]
    d = refined_plane[3]

    distances = np.abs(points @ normal + d)
    refined_inliers = distances < distance_threshold

    return refined_plane, refined_inliers
