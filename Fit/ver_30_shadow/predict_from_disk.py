from Fitness_calculator_regress_pnl_flat import FitnessCalculatorOne as fc
import numpy as np
from TS_Dataset_pnl_3 import TSdataset
from tcnmod import TCNTrader
import torch

X_PATH_V = r"C:/x_pnl_v.npy"
Y_PATH_V = r"C:/y_pnl_v.npy"
R_PATH_V = r"C:/pnl_pnl_v.npy"

checkpoint_path = r'Sell/checkpoint_tcn_accdir_71408_sharpe_28.pth'

if __name__ == '__main__':

    model = TCNTrader()
    for _ in range(1):
        print(f'Длина валидац. выборки: {len(np.load(X_PATH_V, mmap_mode='r'))}')
        point = torch.load(checkpoint_path, weights_only=True)
        model.load_state_dict(point['model_state_dict'])
        print(f'Эпоха {point["epoch"]}')
        dataset_val = TSdataset(X_PATH_V, Y_PATH_V, R_PATH_V)

        fc_fitness = fc(model_train=model,
                        model_test=None,
                        dataset_train=None,
                        dataset_tr=None,
                        dataset_val=dataset_val,
                        at_0="Sell",
                        at_1="Sell"
                        )

        fc_fitness.predict_val()