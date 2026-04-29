import cv2 as cv
import numpy as np


def main():
    # Given camera parameters
    f_mm = 8.0
    z_mm = 720.0
    pixel_size_mm = 2.2e-3  # 2.2 um

    # Object-plane scale (mm per pixel)
    mm_per_pixel = (z_mm / f_mm) * pixel_size_mm

    img = cv.imread("earrings.jpg")
    if img is None:
        raise FileNotFoundError("earrings.jpg not found in current folder.")

    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    blur = cv.medianBlur(gray, 5)

    # Detect circles that correspond to earrings
    circles = cv.HoughCircles(
        blur,
        cv.HOUGH_GRADIENT,
        dp=1.2,
        minDist=200,
        param1=100,
        param2=30,
        minRadius=120,
        maxRadius=260,
    )
    if circles is None:
        raise RuntimeError("Could not detect earrings as circles.")

    circles = np.round(circles[0]).astype(int)
    circles = sorted(circles, key=lambda c: c[2], reverse=True)[:2]
    circles = sorted(circles, key=lambda c: c[0])  # left to right

    annotated = img.copy()
    diameters_mm = []

    earring_colors = [(255, 220, 120), (0, 255, 0)]  # light blue, green
    for idx, (x, y, r) in enumerate(circles, start=1):
        diameter_px = 2 * r
        diameter_mm = diameter_px * mm_per_pixel
        diameters_mm.append(diameter_mm)
        color = earring_colors[idx - 1]

        # Draw circle and center
        cv.circle(annotated, (x, y), r, color, 3)
        cv.circle(annotated, (x, y), 4, color, -1)

        label = f"E{idx}: {diameter_mm:.2f} mm"
        cv.putText(
            annotated,
            label,
            (max(15, x - 220), max(30, y - r - 12)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv.LINE_AA,
        )

    mean_d = (diameters_mm[0] + diameters_mm[1]) / 2.0
    summary = f"Mean diameter: {mean_d:.2f} mm (~{mean_d/10:.2f} cm)"
    cv.putText(
        annotated,
        summary,
        (20, 40),
        cv.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2,
        cv.LINE_AA,
    )

    cv.imwrite("q2_output.png", annotated)

    print("Detected 2 earrings")
    for i, (x, y, r) in enumerate(circles, start=1):
        diameter_px = 2 * r
        diameter_mm = diameter_px * mm_per_pixel
        print(f"Earring {i}")
        print(f"Centre (pixels) : ({x}, {y})")
        print(f"Radius (pixels) : {r}")
        print(f"Diameter (pixels): {diameter_px}")
        print(f"Diameter (mm) : {diameter_mm:.2f} mm")
    print(f"Mean diameter (mm): {mean_d:.2f} mm")
    print("Saved annotated output image: q2_output.png")


if __name__ == "__main__":
    main()
