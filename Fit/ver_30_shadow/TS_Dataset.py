import numpy as np
import torch
from torch.utils.data import Dataset

class TSdataset(Dataset):
    def __init__(self, x_path, y_path, indices=None):
        self.x_path = x_path
        self.y_path = y_path

        # mmap_mode='r' — данные на диске, массив только для чтения
        self.x = np.load(x_path, mmap_mode='r')
        self.y = np.load(y_path, mmap_mode='r') if y_path else None

        if indices is not None:
            self.indices = indices
        else:
            self.indices = np.arange(len(self.x))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        x = self.x[real_idx]          # numpy array, mmap, read-only
        y = self.y[real_idx] if self.y is not None else 0

        # КЛЮЧЕВОЕ ИСПРАВЛЕНИЕ: .copy() убирает предупреждение про non-writable
        x_tensor = torch.from_numpy(x.copy()).float()
        y_tensor = torch.tensor(y).float()

        return x_tensor, y_tensor