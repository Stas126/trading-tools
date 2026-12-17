import numpy as np

arr = np.load('Input/y_pnl.npy')
p = arr > 0.0
n = arr <= 0.0
print(f'Положительных примеров {p.sum()}   Отрицательных примеров: {n.sum()}')
