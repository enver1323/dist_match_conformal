import torch
import os


class EarlyStopping:
    def __init__(self, filepath: str, patience: int = 3):
        self.filepath = filepath
        self.patience = patience
        self.min_value = None
        self.cur_stat = self.patience

    def step(self, model: torch.nn.Module, value: float | int) -> bool:
        if self.min_value is None or value < self.min_value:
            self.cur_stat = self.patience
            self.min_value = value
            self.save(model)
            return True

        self.cur_stat -= 1
        print(f"[Early Stopping] Counter: {self.cur_stat + 1}")
        return self.cur_stat > 0

    def save(self, model: torch.nn.Module):
        dir_name = os.path.dirname(self.filepath)
        if not os.path.exists(dir_name):
            os.makedirs(dir_name)

        torch.save(model.state_dict(), self.filepath)

    def load(self, model: torch.nn.Module, path: str | None = None) -> torch.nn.Module:
        path = path if path is not None else self.filepath
        device = next(model.parameters()).device
        model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
        return model
