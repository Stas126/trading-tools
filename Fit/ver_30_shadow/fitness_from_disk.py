from Fitness_calculator_regress_pnl import FitnessCalculatorOne as fc
import numpy as np
from TS_Dataset_pnl_3 import TSdataset
from tcnmod import TCNTrader

X_PATH_T = r"C:/x_pnl_t.npy"
Y_PATH_T = r"C:/y_pnl_t.npy"
R_PATH_T = r"C:/pnl_pnl_t.npy"

X_PATH_V = r"C:/x_pnl_v.npy"
Y_PATH_V = r"C:/y_pnl_v.npy"
R_PATH_V = r"C:/pnl_pnl_v.npy"

if __name__ == '__main__':

    model_train = TCNTrader()
    # --- Шаг 1: индексы для train/val ---
    print(f'Длина тренировочной выборки: {len(np.load(X_PATH_T, mmap_mode='r'))}')  # быстро узнаём размер без загрузки
    print(f'Длина вылидационной выборки: {len(np.load(X_PATH_V, mmap_mode='r'))}')

    dataset_train = TSdataset(X_PATH_T, Y_PATH_T, R_PATH_T)
    dataset_val = TSdataset(X_PATH_V, Y_PATH_V, R_PATH_V)

    fc_fitness = fc(model_train=model_train,
                    model_test=None,
                    dataset_train=dataset_train,
                    dataset_tr=None,
                    dataset_val=dataset_val,
                    at_0="Sell",
                    at_1="Sell"
                    )

    fc_fitness.fitness()