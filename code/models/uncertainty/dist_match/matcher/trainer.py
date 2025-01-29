import re
import math
from pathlib import Path
from functools import partial
from typing import Callable

from dataclasses import asdict
from tqdm.auto import tqdm

import numpy as np

import torch
from torch import Tensor, optim, nn
from torch.utils.data import DataLoader

from loader.dataset import ContrastiveDataset
from models.uncertainty.dist_match.matcher.model import MutualInformation
from models.uncertainty.dist_match.utils import EarlyStopping


class MITrainer:
    def __init__(self, ts_id: str, data: tuple[np.ndarray, np.ndarray], **kwargs):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        patience = kwargs.get("patience", 3)
        data_kwargs = kwargs.get("data_param", dict())
        self._train_kwargs = kwargs.get("train_param", dict())
        model_kwargs = kwargs.get("model_param", dict())
        self._set_data(ts_id, data, **data_kwargs)
        self._set_model(**model_kwargs)

        self.early_stopping = EarlyStopping(
            Path().cwd() / f"../../models_save/uc/{self.key}.pth", patience
        )

    @property
    def key(self) -> str:
        data_id = self._ts_id
        model_name = self.model.__class__.__name__
        seq_len = self.train_data.dataset[0][0].shape[-2]

        return f"{model_name}_{data_id}_{seq_len}"

    def _set_data(self, ts_id, data, **kwargs):
        self._ts_id = ts_id
        x, y = data
        train_ratio = kwargs.get("train_ratio", 0.9)
        batch_size = kwargs.get("batch_size", 64)
        pos_threshold = kwargs.get("pos_threshold", 0.5)
        neg_samples = kwargs.get("neg_samples", 5)

        n_samples = len(x)
        train_ids = np.ones(n_samples).astype(bool)
        test_step = math.ceil(1 / (1 - train_ratio))
        train_ids[::test_step] = 0

        self.train_data = DataLoader(
            ContrastiveDataset(
                x[train_ids],
                y[train_ids],
                n_neg_samples=neg_samples,
                match_alpha=pos_threshold,
            ),
            batch_size=batch_size,
            shuffle=True,
        )
        self.test_data = DataLoader(
            ContrastiveDataset(
                x[~train_ids],
                y[~train_ids],
                n_neg_samples=neg_samples,
                match_alpha=pos_threshold,
            ),
            batch_size=batch_size,
        )

    def _set_model(self, **kwargs):
        model = MutualInformation(**kwargs)
        self.model = model.float().to(self.device)

    def compute_loss(
        self,
        x: Tensor,
        x_aux: Tensor,
        y: Tensor,
    ) -> Tensor:
        x_shape = list(x.shape[1:])
        x_shape[0] = -1
        x = x.reshape(x_shape)
        x_aux = x.reshape(x_shape)

        y_shape = list(y.shape[1:])
        y_shape[0] = -1
        y = y.reshape(y_shape)

        preds = self.model(x_aux, x)

        return preds.mean()

    def train(self):
        model_state = self.model.training
        optimizer = optim.AdamW(
            self.model.parameters(), lr=self._train_kwargs.get("lr", 1e-3)
        )

        self.model.train()

        for epoch in range(self._train_kwargs.get("epochs", 10)):
            total_loss = 0
            p_bar = tqdm(self.train_data)
            for i, batch in enumerate(p_bar):
                optimizer.zero_grad()

                xs, x_aux, y = (datum.float().to(self.device) for datum in batch)
                loss = self.compute_loss(xs, x_aux, y)

                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                p_bar.set_description(
                    f"#{epoch} Train loss: {total_loss / (i + 1):.5f}"
                )

            test_loss = self.evaluate(self.test_data)
            print(
                f"Train loss: {total_loss / len(self.train_data):.4f}; Test loss: {test_loss:.4f}"
            )
            if not self.early_stopping.step(self.model, test_loss):
                break

        self.model.train(model_state)

    def evaluate(self, data: DataLoader, data_type: str = "test") -> float:
        model_state = self.model.training
        self.model.eval()

        p_bar = tqdm(data)
        total_loss = 0
        with torch.no_grad():
            for i, batch in enumerate(p_bar):
                x, x_aux, y = (datum.float().to(self.device) for datum in batch)
                loss = self.compute_loss(x, x_aux, y)

                total_loss += loss.item()
                p_bar.set_description(f"Test Loss: {total_loss / (i + 1):.5f}")

        self.model.train(model_state)

        total_loss = total_loss / len(data)
        return total_loss
    
    def model_exists(self) -> bool:
        return self.early_stopping.checkpoint_exists()

    def load(self):
        model = self.early_stopping.load(self.model)
        if model is None:
            return model
        self.model = model
        return self.model
