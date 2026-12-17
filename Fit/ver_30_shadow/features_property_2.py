import pandas as pd, numpy as np

df = pd.read_csv(r'Input\merged_dataset_m15_h4.csv')   # тут есть hlc
p = df['hlc'].to_numpy()

def cc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).mean() / (a.std() * b.std() + 1e-12))

# 1) Автокорреляция ОДНОБАРОВЫХ возвратов — мера реальной персистентности
r1 = np.log(p[1:] / p[:-1])
print("autocorr r1:", "  ".join(f"{k}:{cc(r1[:-k], r1[k:]):.3f}" for k in range(1, 8)))

# 2) Честный R2: y на ПРОШЛЫХ однобаровых возвратах (без перекрытия с будущим)
H, K = 5, 30
t0, n = K, len(p) - H - K
y5 = np.log(p[t0 + H : t0 + H + n] / p[t0 : t0 + n])   # y_t, t = K..K+n-1
R = np.empty((n, K))
for j in range(1, K + 1):
    R[:, j - 1] = r1[t0 - j : t0 - j + n]              # r1_{t-j}, только прошлое
A = np.column_stack([np.ones(n), R])
coef, *_ = np.linalg.lstsq(A, y5, rcond=None)
res = y5 - A @ coef
print(f"R2(y5 | прошлые однобаровые возвраты) = {1 - res.var() / y5.var():.4f}")
