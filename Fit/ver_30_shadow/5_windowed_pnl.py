import hyper as hp
import pandas as pd
import numpy as np

FILENAME_X = r'Input/dataset_train.csv'

FILENAME_OUT_X_T = r'Input/x_pnl_t.npy'
FILENAME_OUT_Y_T = r'Input/y_pnl_t.npy'
FILENAME_PNL_T = r'Input/pnl_pnl_t.npy'

FILENAME_OUT_X_V = r'Input/x_pnl_v.npy'
FILENAME_OUT_Y_V = r'Input/y_pnl_v.npy'
FILENAME_PNL_V = r'Input/pnl_pnl_v.npy'

def get_data():
    print("Начинаем чтение CSV...")

    X_read = pd.read_csv(FILENAME_X)

    start_idx = hp.num_candells - 1
    y_lab = X_read['y'].iloc[start_idx:].values
    raw = X_read['r_raw'].iloc[start_idx:].values

    feature_cols = []
    for suffix in ['_x', '_y']:
        for i in range(19):
            feature_cols.append(f'C{i+1}{suffix}')

    features_only = X_read[feature_cols]

    num_rows, num_features = features_only.shape

    if num_rows < hp.num_candells:
        raise ValueError(f"Недостаточно данных для окна {hp.num_candells}")

    # Создаем представление скользящего окна без копирования данных
    windows = np.lib.stride_tricks.sliding_window_view(features_only, (hp.num_candells, num_features))

    # Убираем лишнее измерение, которое добавляет функция NumPy
    x_input = windows.squeeze(axis=1)
    print(f'Размер входных данных: {x_input.shape}, размер меток: {y_lab.shape}')
    return x_input, y_lab, raw


if __name__ == "__main__":
    x, y, r = get_data()
    print(f"Расчеты завершены.")
    np.save(FILENAME_OUT_X_T, x[:528440])
    np.save(FILENAME_OUT_Y_T, y[:528440])
    np.save(FILENAME_PNL_T, r[:528440])
    np.save(FILENAME_OUT_X_V, x[528440:])
    np.save(FILENAME_OUT_Y_V, y[528440:])
    np.save(FILENAME_PNL_V, r[528440:])
    print(f'Входные данные: {x.shape}, Метки (Y) - {y.shape} записаны.')
