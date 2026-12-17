import pandas as pd
import numpy as np
import hyper as hp

INPUT = r'Input\merged_dataset_m15_h4.csv'
OUTPUT = r'Input\dataset_train.csv'
TARGET_STD = 0.00086205

df = pd.read_csv(INPUT)
future_bars = 5
target_col = 'hlc'
# hp.spread должен быть в пунктах, например 0.5 для EURUSD

# 1. Сырая логдоходность (для PnL и метрик валидации)
r_raw = np.log(df[target_col].shift(-future_bars) / df[target_col])
mask = ~r_raw.isna()

# Оставляем только строки, где есть будущее окно
df = df[mask].reset_index(drop=True)
r_raw = r_raw[mask].to_numpy()

# Пересчитаем target_col тоже по маске, чтобы индексы совпадали
price = df[target_col].to_numpy()

# 2. Таргет для loss: винсоризированная доходность (симметрично)
q001, q999 = np.percentile(r_raw, [0.1, 99.9])
y_clipped = np.clip(r_raw, q001, q999)
df['y'] = y_clipped/TARGET_STD

# 3. Сырой r_raw сохраняем отдельно — только для валидации/PnL
df['r_raw'] = r_raw

# Сохраняем всё в один файл: признаки, y (для loss), r_raw (для метрик)
feature_cols = []
for suffix in ['_x', '_y']:
    for i in range(19):
        feature_cols.append(f'C{i+1}{suffix}')
df[feature_cols + ['y', 'r_raw']].to_csv(OUTPUT, index=False)

print(f'Длина датасета: {len(df)} строк.')

