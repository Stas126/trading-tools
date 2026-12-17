import pandas as pd, numpy as np

df = pd.read_csv(r'Input\merged_dataset_m15_h4.csv')
print(df.columns.tolist())          # что вообще есть в файле
print(df.head())

p = df['hlc'].to_numpy()

# 1) Дубликаты подряд — если merged слепил строки, это будет видно сразу
dup = np.mean(p[1:] == p[:-1])
print(f"Доля строк, где hlc совпадает с предыдущим: {dup:.3f}")

# 2) Если в файле есть low/high — hlc обязана лежать внутри бара
if 'low' in df.columns and 'high' in df.columns:
    lo, hi = df['low'].to_numpy(), df['high'].to_numpy()
    inside = np.mean((p >= lo) & (p <= hi))
    print(f"Доля строк, где hlc внутри [low, high]: {inside:.3f}")  # <1.0 = hlc не цена

# 3) На что похож hlc: сравнение с close и с EMA от close
for col in ['close', 'Close', 'c']:
    if col in df.columns:
        c = df[col].to_numpy()
        print(f"corr(hlc, {col}) = {np.corrcoef(p, c)[0,1]:.4f}")
        for span in (5, 10, 20, 40):
            w = pd.Series(c).ewm(span=span, adjust=False).mean().to_numpy()
            print(f"  corr(hlc, EMA{span}({col})) = {np.corrcoef(p, w)[0,1]:.4f}")
        break
