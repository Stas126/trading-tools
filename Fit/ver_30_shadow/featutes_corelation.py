import numpy as np

# ===== Параметры =====
X_FILE = r"C:/x_pnl_v.npy"   # shape (N, L, C): N примеров, окно L, фичи C
Y_FILE = r"C:/y_pnl_v.npy"     # shape (N,) — на каком Y училась модель
R_FILE = r"C:/pnl_pnl_v.npy"     # shape (N,) — реальный return

X = np.load(X_FILE)
y = np.load(Y_FILE).ravel()
r = np.load(R_FILE).ravel()

N, L, C = X.shape
print(f"X: N={N}, L={L}, C={C};  y: {len(y)},  r: {len(r)}")

# Выравнивание: если y длиннее N — берём последние N значений.
# Если у вас нарезка сдвинута иначе — поправьте срез под вашу логику.
if len(y) != N:
    y, r = y[-N:], r[-N:]
assert len(y) == len(r) == N

# ===== Срезы =====
X_flat = X.reshape(N, L * C)                    # всё окно: каждая (фича, позиция) — колонка
X_last = X[:, -1, :]                            # только последний шаг окна
names_flat = [f"f{c+1}_t-{L-1-t}" for c in range(C) for t in range(L)]  # t-0 = последний бар окна
names_last = [f"f{c+1}_last" for c in range(C)]

def corr_report(Xmat, y, r, names, title):
    Xs = np.nan_to_num((Xmat - Xmat.mean(axis=0)) / (Xmat.std(axis=0) + 1e-12), nan=0.0)
    yc = (y - y.mean()) / (y.std() + 1e-12)
    rc = (r - r.mean()) / (r.std() + 1e-12)
    cl = (Xs * yc[:, None]).mean(axis=0)
    cr = (Xs * rc[:, None]).mean(axis=0)
    print(f"\n=== {title} ===")
    order = np.argsort(-np.abs(cl))
    for i in order[:15]:
        print(f"{names[i]:>12s}  corr_label={cl[i]:+.4f}  corr_r_raw={cr[i]:+.4f}")
    bad = [i for i in order if abs(cl[i]) > 0.95]
    if bad:
        print(f"!!! Кандидаты на утечку ({len(bad)} шт.):")
        for i in bad[:10]:
            print(f"{names[i]:>12s}  corr_label={cl[i]:+.4f}")
    return Xs, cl, cr

# ===== 1. Отчёт по всему окну (N, L*C) — ловит сдвиговую утечку =====
Xs_full, cl_full, cr_full = corr_report(X_flat, y, r, names_flat, "Окно целиком (все позиции)")

# ===== 2. Отчёт по последнему шагу (N, C) =====
corr_report(X_last, y, r, names_last, "Только последний шаг окна")

# ===== 3. Взаимные корреляции колонок полного окна — дубликаты =====
Cmat = (Xs_full.T @ Xs_full) / N
n = Cmat.shape[0]
ui, uj = np.triu_indices(n, k=1)
mask = np.abs(Cmat[ui, uj]) > 0.95
pairs = list(zip(ui[mask], uj[mask]))
print(f"\n=== Пары (фича,позиция) с |corr| > 0.95: {len(pairs)} шт. ===")
for a, b in sorted(pairs, key=lambda p: -abs(Cmat[p[0], p[1]]))[:30]:
    print(f"{names_flat[a]:>12s} <-> {names_flat[b]:<12s} corr={Cmat[a,b]:+.4f}")

# ===== 4. Сохранение =====
np.save("corr_matrix_flat.npy", Cmat)
np.savetxt("corr_with_targets.csv",
           np.column_stack([cl_full, cr_full]),
           header="corr_label,corr_r_raw", comments="", delimiter=",", fmt="%.6f")
print("\nСохранено: corr_matrix_flat.npy, corr_with_targets.csv")
