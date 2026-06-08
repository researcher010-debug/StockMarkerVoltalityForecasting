import torch
import numpy as np
import random
import os
import warnings
from torch.utils.data import Dataset


def reset_random(seed=1):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(False)
    warnings.filterwarnings("ignore", category=Warning)


class SMTADataset(Dataset):

    def __init__(self, short_x, long_x, stock_ids, y):

        self.short_x = short_x

        self.long_x = long_x

        self.stock_ids = stock_ids

        self.y = y

    def __len__(self):

        return len(self.y)

    def __getitem__(self, idx):

        return (
            torch.tensor(self.short_x[idx], dtype=torch.float32),
            torch.tensor(self.long_x[idx], dtype=torch.float32),
            torch.tensor(int(self.stock_ids[idx]), dtype=torch.long),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )
