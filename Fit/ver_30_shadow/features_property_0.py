import numpy as np

X = np.load(r"C:/x_pnl_v.npy"); y = np.load(r"C:/y_pnl_v.npy").ravel(); r = np.load(r"C:/pnl_pnl_v.npy").ravel()
N, L, C = X.shape
print(f"X: {X.shape}, len(y)={len(y)}, len(r)={len(r)}")
assert len(y) == len(r) == N, "Смешаны отрезки: X и таргеты от разных выборок!"

def cc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).mean() / (a.std() * b.std() + 1e-12))

# 1) Профиль метки по сдвигам — теперь с валидными длинами
for k in (-3, -2, -1, 0, 1, 2, 3):
    if k > 0:   v = cc(y[:-k], r[k:])
    elif k < 0: v = cc(y[-k:], r[:k])
    else:       v = cc(y, r)
    print(f"corr(y_t, r_{{t{k:+d}}}) = {v:+.4f}")

# 2) Сдвиговый скан фичей на последнем баре окна, теперь на train
print()
for c in [1, 2, 3, 4, 11, 13, 14]:
    x = X[:, -1, c - 1]
    vals = []
    for k in range(-5, 6):
        if k > 0:   v = cc(x[:-k], y[k:])
        elif k < 0: v = cc(x[-k:], y[:k])
        else:       v = cc(x, y)
        vals.append(f"{k:+d}:{v:+.3f}")
    print(f"f{c:2d}:  " + "  ".join(vals))