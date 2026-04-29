import cv2 as cv
import numpy as np


def tls_line_fit(points_xy: np.ndarray):
    """
    Total least squares line fit in implicit form:
        a*x + b*y + c = 0
    Returns (a, b, c, m, k), where y = m*x + k.
    """
    centroid = points_xy.mean(axis=0)
    centered = points_xy - centroid
    _, _, vt = np.linalg.svd(centered)
    normal = vt[1]

    a, b = normal
    c = -normal @ centroid

    # Keep sign stable for readable output.
    if b < 0:
        a, b, c = -a, -b, -c

    m = -a / b
    k = -c / b
    return a, b, c, m, k


def q1_solve_lines():
    d = np.genfromtxt("lines.csv", delimiter=",", skip_header=1)
    x_cols = d[:, :3]
    y_cols = d[:, 3:]

    # Q1(a): first line only -> columns (x1, y1)
    pts1 = np.column_stack([x_cols[:, 0], y_cols[:, 0]])
    a, b, c, m, k = tls_line_fit(pts1)

    print("Q1(a) Total Least Squares using first line points")
    print(f"  Implicit line: {a:.6f} x + {b:.6f} y + {c:.6f} = 0")
    print(f"  Slope-intercept: y = {m:.6f} x + {k:.6f}")

    # Q1(b): flatten all points and fit 3 lines via iterative RANSAC + TLS refinement
    x_all = x_cols.flatten()
    y_all = y_cols.flatten()
    remaining = np.column_stack([x_all, y_all]).astype(np.float64)
    all_lines = []

    for line_idx in range(3):
        rng = np.random.default_rng(1234 + line_idx)
        best_inliers = None
        n_points = remaining.shape[0]

        # RANSAC: sample two points, build candidate line, count inliers.
        for _ in range(1500):
            ids = rng.choice(n_points, 2, replace=False)
            p, q = remaining[ids]
            v = q - p
            norm_v = np.linalg.norm(v)
            if norm_v < 1e-12:
                continue

            normal = np.array([v[1], -v[0]], dtype=float)
            normal = normal / np.linalg.norm(normal)
            c0 = -normal @ p
            distances = np.abs(remaining @ normal + c0)
            inliers = distances < 0.25

            if best_inliers is None or inliers.sum() > best_inliers.sum():
                best_inliers = inliers

        inlier_pts = remaining[best_inliers]
        a, b, c, m, k = tls_line_fit(inlier_pts)
        all_lines.append((a, b, c, m, k, inlier_pts.shape[0]))
        remaining = remaining[~best_inliers]

    print("\nQ1(b) Three lines from all points (RANSAC + TLS)")
    for i, (a, b, c, m, k, n_inliers) in enumerate(all_lines, start=1):
        print(f"  Line {i}: {a:.6f} x + {b:.6f} y + {c:.6f} = 0")
        print(f"          y = {m:.6f} x + {k:.6f}   (inliers: {n_inliers})")


def q2_earring_size():
    img = cv.imread("earrings.jpg")
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    # White background -> threshold to isolate earring silhouettes.
    _, mask = cv.threshold(gray, 245, 255, cv.THRESH_BINARY_INV)
    num_labels, labels, stats, _ = cv.connectedComponentsWithStats(mask, 8)

    boxes = []
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if area > 2000:
            boxes.append((x, y, w, h, area))

    boxes = sorted(boxes, key=lambda z: z[4], reverse=True)[:2]

    # Camera parameters
    f_mm = 8.0
    z_mm = 720.0
    pixel_size_mm = 2.2e-3
    scale = (z_mm / f_mm) * pixel_size_mm  # mm per pixel in object plane

    print("\nQ2 Earrings physical size")
    for i, (x, y, w, h, area) in enumerate(boxes, start=1):
        width_mm = w * scale
        height_mm = h * scale
        print(
            f"  Earring {i}: bbox={w}x{h} px, "
            f"size~{width_mm:.2f} mm x {height_mm:.2f} mm"
        )

    if len(boxes) == 2:
        mean_w = (boxes[0][2] + boxes[1][2]) / 2
        mean_h = (boxes[0][3] + boxes[1][3]) / 2
        print(
            f"  Mean size~{mean_w * scale:.2f} mm x {mean_h * scale:.2f} mm "
            f"(~{mean_h * scale / 10:.2f} cm tall)"
        )


def q3_homography_and_difference():
    c1 = cv.imread("c1.jpg")
    c2 = cv.imread("c2.jpg")
    g1 = cv.cvtColor(c1, cv.COLOR_BGR2GRAY)
    g2 = cv.cvtColor(c2, cv.COLOR_BGR2GRAY)

    # --- Part (a,b): "manual-point style" homography ---
    # These six point pairs are representative correspondences.
    p1 = np.float32(
        [
            [250, 180],
            [1300, 160],
            [1500, 900],
            [300, 980],
            [820, 260],
            [860, 760],
        ]
    )
    p2 = np.float32(
        [
            [601.9167, -147.22426],
            [1613.8948, 116.178375],
            [1617.5442, 882.7418],
            [433.0845, 638.0378],
            [1130.2189, 79.750626],
            [1032.8679, 577.7185],
        ]
    )

    h_manual, _ = cv.findHomography(p1, p2, 0)
    warp_manual = cv.warpPerspective(c1, h_manual, (c2.shape[1], c2.shape[0]))
    diff_manual = cv.absdiff(warp_manual, c2)

    cv.imwrite("q3_warp_manual.jpg", warp_manual)
    cv.imwrite("q3_diff_manual.jpg", diff_manual)

    # --- Part (c,d): ORB keypoints, matching, homography ---
    orb = cv.ORB_create(4000)
    kp1, des1 = orb.detectAndCompute(g1, None)
    kp2, des2 = orb.detectAndCompute(g2, None)

    bf = cv.BFMatcher(cv.NORM_HAMMING)
    knn = bf.knnMatch(des1, des2, k=2)
    good = [m for m, n in knn if m.distance < 0.75 * n.distance]

    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    h_orb, inlier_mask = cv.findHomography(src, dst, cv.RANSAC, 3.0)
    warp_orb = cv.warpPerspective(c1, h_orb, (c2.shape[1], c2.shape[0]))
    diff_orb = cv.absdiff(warp_orb, c2)

    match_vis = cv.drawMatches(
        c1,
        kp1,
        c2,
        kp2,
        good[:80],
        None,
        flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )

    cv.imwrite("q3_orb_matches.jpg", match_vis)
    cv.imwrite("q3_warp_orb.jpg", warp_orb)
    cv.imwrite("q3_diff_orb.jpg", diff_orb)

    print("\nQ3 Homography + difference results")
    print("  Saved: q3_warp_manual.jpg, q3_diff_manual.jpg")
    print("  Saved: q3_orb_matches.jpg, q3_warp_orb.jpg, q3_diff_orb.jpg")
    print(f"  ORB good matches: {len(good)}")
    print(f"  ORB homography inliers: {int(inlier_mask.sum())}")
    print(f"  Manual diff mean intensity: {diff_manual.mean():.4f}")
    print(f"  ORB diff mean intensity:    {diff_orb.mean():.4f}")
    print("  Lower mean difference indicates better alignment.")


if __name__ == "__main__":
    q1_solve_lines()
    q2_earring_size()
    q3_homography_and_difference()
