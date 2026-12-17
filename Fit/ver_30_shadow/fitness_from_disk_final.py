from Fitness_calculator_regress_pnl_final import FitnessCalculatorOne as fc
import numpy as np
from TS_Dataset_pnl_3 import TSdataset
from tcnmod import TCNTrader
import torch

X_PATH = r"C:/x_pnl.npy"
Y_PATH = r"C:/y_pnl.npy"
R_PATH = r"C:/pnl_pnl.npy"

checkpoint_path = r"Sell/checkpoint_tcn_accdir_75098_sharpe_40.pth"

if __name__ == '__main__':

    model_train = TCNTrader()
    point = torch.load(checkpoint_path, weights_only=True)
    # --- Шаг 1: индексы для train/val ---
    n_samples = len(np.load(X_PATH, mmap_mode='r'))  # быстро узнаём размер без загрузки
    indices = np.arange(n_samples)

    # Разбиваем: например, 80% train, 20% val
    split_idx = int(0.8 * n_samples)
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]

    print(f"Train samples: {len(train_indices)}, Val samples: {len(val_indices)}")

    # --- Шаг 2: создаём датасеты с нужными индексами ---
    dataset_train = TSdataset(X_PATH, Y_PATH, R_PATH)
    dataset_val = TSdataset(X_PATH, Y_PATH, R_PATH)

    fc_fitness = fc(model_train=model_train,
                    model_test=None,
                    dataset_train=dataset_train,
                    dataset_tr=None,
                    dataset_val=dataset_val,
                    at_0="Sell",
                    at_1="Sell",
                    point=point
                    )

    fc_fitness.fitness()