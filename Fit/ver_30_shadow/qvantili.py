import numpy as np

preds_raw = np.load('val_preds_raw.npy')
targets = np.load('val_targets.npy')

SIGMA_RAW = 9.0 * 9.1e-5   # <-- ПОДСТАВЬТЕ СВОЁ значение std сырых 5-барных возвратов
COST_PIPS = 1.2            # стоимость оборота в пипсах
cost_z = COST_PIPS * 9.1e-5 / SIGMA_RAW

print(f"sigma_raw={SIGMA_RAW:.6f}  cost_z={cost_z:.4f}")

for q in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.60, 0.70, 0.80, 0.90]:
    thr = np.quantile(np.abs(preds_raw), 1 - q)
    mask = np.abs(preds_raw) >= thr
    pnl = np.sign(preds_raw[mask]) * targets[mask] - cost_z
    net = pnl.mean() * np.sqrt(len(pnl)) / pnl.std() if pnl.std() > 0 else 0.0
    print(f"q={q:.2f}  порог={thr:.3f}  сделок={mask.sum():6d}  "
          f"net ср. pnl={pnl.mean():+.4f}z  net Sharpe~{net:.1f}")
