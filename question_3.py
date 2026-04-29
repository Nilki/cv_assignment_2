import cv2 as cv
import numpy as np


def draw_points(image, points, title):
    out = image.copy()
    for i, (x, y) in enumerate(points, start=1):
        cv.circle(out, (int(x), int(y)), 13, (0, 255, 255), -1)
        cv.putText(
            out,
            str(i),
            (int(x) + 16, int(y) - 16),
            cv.FONT_HERSHEY_SIMPLEX,
            1.4,
            (0, 0, 0),
            6,
            cv.LINE_AA,
        )
        cv.putText(
            out,
            str(i),
            (int(x) + 16, int(y) - 16),
            cv.FONT_HERSHEY_SIMPLEX,
            1.4,
            (0, 255, 255),
            3,
            cv.LINE_AA,
        )
    cv.putText(
        out,
        title,
        (20, 45),
        cv.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 0, 0),
        4,
        cv.LINE_AA,
    )
    cv.putText(
        out,
        title,
        (20, 45),
        cv.FONT_HERSHEY_SIMPLEX,
        1.2,
        (255, 255, 255),
        2,
        cv.LINE_AA,
    )
    return out


def part_a(c1, c2, p1, p2):
    """Part (a): manually selected points -> homography -> warp."""
    h, _ = cv.findHomography(p1, p2, method=0)
    warped = cv.warpPerspective(c1, h, (c2.shape[1], c2.shape[0]))

    c1_points = draw_points(c1, p1, "c1.jpg - manual points")
    c2_points = draw_points(c2, p2, "c2.jpg - manual points")

    cv.imwrite("q3a_c1_points.png", c1_points)
    cv.imwrite("q3a_c2_points.png", c2_points)
    cv.imwrite("q3a_warped.png", warped)
    return h, warped


def part_b(c2, warped):
    """Part (b): subtract warped image from target image."""
    diff = cv.absdiff(warped, c2)
    diff_gray = cv.cvtColor(diff, cv.COLOR_BGR2GRAY)
    diff_vis = cv.normalize(diff_gray, None, 0, 255, cv.NORM_MINMAX)
    cv.imwrite("q3b_diff.png", diff_vis)
    return float(diff_gray.mean())


def part_c(c1, c2):
    """Part (c): SIFT keypoints/descriptors and matching."""
    g1 = cv.cvtColor(c1, cv.COLOR_BGR2GRAY)
    g2 = cv.cvtColor(c2, cv.COLOR_BGR2GRAY)
    sift = cv.SIFT_create()
    kp1, des1 = sift.detectAndCompute(g1, None)
    kp2, des2 = sift.detectAndCompute(g2, None)

    bf = cv.BFMatcher(cv.NORM_L2, crossCheck=False)
    knn = bf.knnMatch(des1, des2, k=2)
    good_matches = [m for m, n in knn if m.distance < 0.75 * n.distance]
    good_matches = sorted(good_matches, key=lambda m: m.distance)
    draw_n = min(5000, len(good_matches))

    match_vis = cv.drawMatches(
        c1,
        kp1,
        c2,
        kp2,
        good_matches[:draw_n],
        None,
        matchColor=(-1, -1, -1),
        singlePointColor=(-1, -1, -1),
        flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    cv.imwrite("q3c_sift_matches.png", match_vis)
    cv.imwrite("q3c_orb_matches.png", match_vis)
    return kp1, kp2, good_matches, draw_n


def part_d(c1, c2, kp1, kp2, good_matches):
    """
    Part (d): Use matches to estimate homography (RANSAC) and warp/difference.
    Homography is computed from all good_matches using RANSAC.
    """
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches])
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches])

    # Compute homography using RANSAC to reject outliers
    Hm, inlier_mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 4.0)
    warped_m = cv.warpPerspective(c1, Hm, (c2.shape[1], c2.shape[0]))

    diff = cv.absdiff(warped_m, c2)
    diff_gray = cv.cvtColor(diff, cv.COLOR_BGR2GRAY)
    diff_vis = cv.normalize(diff_gray, None, 0, 255, cv.NORM_MINMAX)

    cv.imwrite("q3d_warped_matches.png", warped_m)
    cv.imwrite("q3d_diff_matches.png", diff_vis)

    inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
    mad = float(diff_gray.mean())
    return Hm, inliers, mad


def main():
    c1 = cv.imread("c1.jpg")
    c2 = cv.imread("c2.jpg")
    if c1 is None or c2 is None:
        raise FileNotFoundError("c1.jpg or c2.jpg not found in current folder.")

    # Manually selected corresponding points (same order)
    p1 = np.float32(
        [
            [1231.0823, 230.44888],
            [1789.0111, 679.2178],
            [985.4722, 1510.0466],
            [1297.7911, 2565.26],
            [1319.0167, 560.9611],
            [827.7967, 685.2822],
        ]
    )
    p2 = np.float32(
        [
            [1532.3922, 158.52333],
            [1952.34, 745.33777],
            [953.9211, 1337.7145],
            [981.73224, 2430.6912],
            [1526.83, 508.94333],
            [1023.4489, 495.03778],
        ]
    )

    print("PART (a): manual points -> homography -> warp")
    h, warped = part_a(c1, c2, p1, p2)
    print("  Saved: q3a_c1_points.png, q3a_c2_points.png, q3a_warped.png")

    print("\nPART (b): subtraction difference image")
    mad = part_b(c2, warped)
    print("  Saved: q3b_diff.png")
    print(f"  Mean absolute difference (0-255): {mad:.4f}")

    print("\nPART (c): SIFT keypoints, descriptors, and matches")
    kp1, kp2, good_matches, n_draw = part_c(c1, c2)
    print("  Saved: q3c_sift_matches.png (also mirrored to q3c_orb_matches.png)")
    print(f"  Keypoints - Image 1: {len(kp1)}, Image 2: {len(kp2)}")
    print(f"  Good matches after ratio test: {len(good_matches)}")
    print(f"  Displayed matches: {n_draw}")

    print("\nPART (d): Matches -> homography (RANSAC) -> warp + difference")
    Hm, inliers, mad = part_d(c1, c2, kp1, kp2, good_matches)
    print("  Saved: q3d_warped_matches.png, q3d_diff_matches.png")
    print(f"  Inliers (RANSAC): {inliers}")
    print(f"  Mean absolute difference (0-255): {mad:.4f}")

    print("\nHomography matrix H:")
    print(h)


if __name__ == "__main__":
    main()
