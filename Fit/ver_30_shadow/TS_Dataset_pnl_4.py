import numpy as np
import torch

class TSdataset(torch.utils.data.Dataset):
    def __init__(self, x_path, y_path, w_path, r_path, indices=None):
        # Читаем без загрузки всего массива в память: mmap_mode='r'
        self.X = np.load(x_path, mmap_mode='r')
        self.y = np.load(y_path, mmap_mode='r')
        self.w = np.load(w_path, mmap_mode='r')
        self.r = np.load(r_path, mmap_mode='r')

        # Если переданы индексы (train или val) — используем их, иначе все строки
        if indices is None:
            self.indices = np.arange(len(self.y))
        else:
            self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        x = self.X[real_idx].astype(np.float32)
        y = np.float32(self.y[real_idx])
        w = np.float32(self.w[real_idx])
        r = np.float32(self.r[real_idx])
        return x, y, w, r