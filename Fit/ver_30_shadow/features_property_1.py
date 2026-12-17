import numpy as np

y = np.load(r"C:/y_pnl_v.npy").ravel(); r = np.load(r"C:/pnl_pnl_v.npy").ravel()

def cc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).mean() / (a.std() * b.std() + 1e-12))

# 1) Автокорреляция r_raw — уточняем горизонт перекрытия
print("autocorr r_raw:", "  ".join(f"{k}:{cc(r[:-k], r[k:]):.3f}" for k in range(1, 8)))

# 2) Можно ли восстановить метку как скользящее среднее r_raw
for w in range(5, 26, 2):
    ys = np.convolve(r, np.ones(w) / w, mode="same")
    print(f"MA{w}: corr(y, MA) = {cc(y, ys):.4f}")

# 3) Сколько метки определяется ПРОШЛЫМИ возвратами (без всякой модели)
H = 20
Rlag = np.column_stack([np.roll(r, j) for j in range(1, H + 1)])[H:]
Yt = y[H:]
A = np.column_stack([np.ones(len(Yt)), Rlag])
coef = np.linalg.lstsq(A, Yt, rcond=None)[0]
res = Yt - A @ coef
print(f"R²(y_t | r_{{t-1..t-{H}}}) = {1 - res.var() / Yt.var():.3f}")