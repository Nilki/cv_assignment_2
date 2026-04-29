import cv2 as cv
import numpy as np


N_POINTS = 6
OUT_FILE = "q3_manual_points.npz"


class PointCollector:
    def __init__(self, window_name, image, n_points):
        self.window_name = window_name
        self.base_image = image
        self.display = image.copy()
        self.n_points = n_points
        self.points = np.zeros((n_points, 2), dtype=np.float32)
        self.idx = 0
        h, w = image.shape[:2]
        self.scale = min(1.0, 1400.0 / float(w), 900.0 / float(h))
        self.min_scale = 0.3
        self.max_scale = 3.0
        self.scale_step = 1.2

    def redraw(self):
        canvas = self.base_image.copy()
        for i in range(self.idx):
            x, y = self.points[i]
            x, y = int(x), int(y)
            cv.circle(canvas, (x, y), 9, (0, 255, 255), -1)
            cv.putText(
                canvas,
                str(i + 1),
                (x + 12, y - 12),
                cv.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 0),
                4,
                cv.LINE_AA,
            )
            cv.putText(
                canvas,
                str(i + 1),
                (x + 12, y - 12),
                cv.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 255),
                2,
                cv.LINE_AA,
            )

        help_text = (
            f"{self.window_name}: click {self.n_points} points | "
            "U=undo | R=reset | +/- zoom | 0=fit | Enter=finish | Esc=cancel"
        )
        scale_text = f"Zoom: {self.scale:.2f}x"
        cv.putText(
            canvas,
            help_text,
            (20, 35),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            4,
            cv.LINE_AA,
        )
        cv.putText(
            canvas,
            help_text,
            (20, 35),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv.LINE_AA,
        )
        cv.putText(
            canvas,
            scale_text,
            (20, 70),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            4,
            cv.LINE_AA,
        )
        cv.putText(
            canvas,
            scale_text,
            (20, 70),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv.LINE_AA,
        )

        self.display = cv.resize(
            canvas, None, fx=self.scale, fy=self.scale, interpolation=cv.INTER_LINEAR
        )

    def on_mouse(self, event, x, y, flags, param):
        if event == cv.EVENT_LBUTTONDOWN and self.idx < self.n_points:
            ix = x / self.scale
            iy = y / self.scale
            h, w = self.base_image.shape[:2]
            ix = float(np.clip(ix, 0, w - 1))
            iy = float(np.clip(iy, 0, h - 1))
            self.points[self.idx] = (ix, iy)
            self.idx += 1
            self.redraw()

    def collect(self):
        cv.namedWindow(self.window_name, cv.WINDOW_NORMAL)
        cv.resizeWindow(self.window_name, 1400, 900)
        cv.setMouseCallback(self.window_name, self.on_mouse)
        self.redraw()

        while True:
            cv.imshow(self.window_name, self.display)
            key = cv.waitKey(20) & 0xFF

            if key == 27:  # ESC
                cv.destroyWindow(self.window_name)
                return None
            if key in (13, 10):  # Enter
                if self.idx == self.n_points:
                    cv.destroyWindow(self.window_name)
                    return self.points.copy()
            if key in (ord("u"), ord("U")):
                if self.idx > 0:
                    self.idx -= 1
                    self.redraw()
            if key in (ord("r"), ord("R")):
                self.idx = 0
                self.redraw()
            if key in (ord("+"), ord("=")):
                self.scale = min(self.max_scale, self.scale * self.scale_step)
                self.redraw()
            if key in (ord("-"), ord("_")):
                self.scale = max(self.min_scale, self.scale / self.scale_step)
                self.redraw()
            if key == ord("0"):
                h, w = self.base_image.shape[:2]
                self.scale = min(1.0, 1400.0 / float(w), 900.0 / float(h))
                self.redraw()

            if self.idx == self.n_points:
                # Auto-finish when all points are selected
                cv.destroyWindow(self.window_name)
                return self.points.copy()


def main():
    c1 = cv.imread("c1.jpg")
    c2 = cv.imread("c2.jpg")
    if c1 is None or c2 is None:
        raise FileNotFoundError("c1.jpg or c2.jpg not found in current folder.")

    print("Select points in c1 (same order you will use for c2).")
    p1_collector = PointCollector("c1 points", c1, N_POINTS)
    p1 = p1_collector.collect()
    if p1 is None:
        print("Cancelled.")
        cv.destroyAllWindows()
        return

    print("Select corresponding points in c2 using exactly same order.")
    p2_collector = PointCollector("c2 points", c2, N_POINTS)
    p2 = p2_collector.collect()
    if p2 is None:
        print("Cancelled.")
        cv.destroyAllWindows()
        return

    np.savez(OUT_FILE, p1=p1, p2=p2)

    print("\nPoints in Image 1 (p1):")
    print(p1)
    print("\nPoints in Image 2 (p2):")
    print(p2)
    print(f"\nSaved to {OUT_FILE}")
    print("Copy p1 and p2 arrays into question_3.py.")

    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
