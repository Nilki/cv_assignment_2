import numpy as np
import matplotlib.pyplot as plt

D = np.genfromtxt("lines.csv", delimiter=",", skip_header=1)
X_all = D[:, :3].flatten()
Y_all = D[:, 3:].flatten()

def tls(x, y):
    xm, ym = x.mean(), y.mean()
    _, _, Vt = np.linalg.svd(np.column_stack([x - xm, y - ym]))
    a, b = Vt[-1]
    c = -(a * xm + b * ym)
    return a, b, c

def ransac(x, y, thresh=0.5, iters=1000):
    best_mask = np.zeros(len(x), dtype=bool)
    rng = np.random.default_rng(0)
    for _ in range(iters):
        i = rng.choice(len(x), 2, replace=False)
        a, b, c = tls(x[i], y[i])
        mask = np.abs(a*x + b*y + c) < thresh
        if mask.sum() > best_mask.sum():
            best_mask = mask
    a, b, c = tls(x[best_mask], y[best_mask])
    return a, b, c, np.abs(a*x + b*y + c) < thresh

# Part (a)
a, b, c = tls(D[:, 0], D[:, 3])
print(f"Part (a): {a:.6f}x {b:+.6f}y {c:+.6f} = 0")
print(f"          y = {-a/b:.6f}x {(-c/b):+.6f}")

# Part (b)
mask = np.ones(len(X_all), dtype=bool)
for i in range(3):
    x, y = X_all[mask], Y_all[mask]
    a, b, c, inliers_local = ransac(x, y)
    print(f"Line {i+1}: {a:+.6f}x {b:+.6f}y {c:+.6f} = 0")
    print(f"         y = {-a/b:.6f}x {(-c/b):+.6f} ({inliers_local.sum()} inliers)")
    global_idx = np.where(mask)[0]
    mask[global_idx[inliers_local]] = False