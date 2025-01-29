import math
from pathlib import Path
from functools import partial
from typing import Optional, List

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from loader.dataset import ContrastiveDataset
from models.forcast.forcast_base import PredictionOutputType, FCPredictionData
from models.uncertainty.pi_base import (
    PIModel,
    PIModelPrediction,
    PIPredictionStepData,
    PICalibData,
    PICalibArtifacts,
)
from models.uncertainty.dist_match.utils import match_ks_raw
from models.uncertainty.dist_match.tree import DistMatchQRF
from models.uncertainty.dist_match.matcher.model import MutualInformation
from models.uncertainty.dist_match.matcher.trainer import MITrainer
from models.uncertainty.dist_match.mask_cache import MaskCacheManager

from utils.calc_np import calc_cqr_score, calc_cqr_Q, calc_residuals


class DistMatch(PIModel):
    def __init__(self, **kwargs):
        super(DistMatch, self).__init__(
            use_dedicated_calibration=True,
            fc_prediction_out_modes=(PredictionOutputType.POINT,),
        )
        self.qrf: DistMatchQRF = None
        self._update_nodes = kwargs.get("update_nodes", True)
        self._past_window_len = kwargs.get("past_window_len", 100)
        self._match_threshold = kwargs.get("match_threshold", 0.8)
        self._qrf_param = kwargs.get("qrf_param", dict())
        self._beta_calc_bins = kwargs.get("beta_calc_bins", 5)
        self._matcher_param = kwargs.get("matcher_param", dict())
        self._matcher: callable | nn.Module
        self._set_matcher(kwargs.get("match_method", "ks"))
        self._matcher_trainable = False
        self._n_train_samples = None
        self._input_mode = kwargs.get("input_mode", "normal")

    def _match(self, x1, x2) -> bool:
        return self._matcher(x1, x2) > self._match_threshold

    def _set_matcher(self, method: str) -> float:
        self._matcher = None
        self._matcher_method = method
        match self._matcher_method:
            case "ks":
                self._matcher = match_ks_raw
            case "mi":
                self._matcher = None
            case _:
                raise NotImplemented(f"Matcher {method} is not implemented")

    def _calibrate(
        self, calib_data: [PICalibData], alphas, **kwargs
    ) -> [PICalibArtifacts]:
        pass

    def calibrate_individual(
        self,
        calib_data: PICalibData,
        alpha,
        calib_artifact: Optional[PICalibArtifacts],
        mix_calib_data: Optional[List[PICalibData]],
        mix_calib_artifact: Optional[List[PICalibArtifacts]],
    ) -> PICalibArtifacts:
        return self._train_qrf(
            ts_id=calib_data.ts_id,
            X_past=calib_data.X_pre_calib,
            Y_past=calib_data.Y_pre_calib,
            X_reg_train=calib_data.X_calib,
            Y_reg_train=calib_data.Y_calib,
            step_offset=calib_data.step_offset,
        )

    def _train_qrf(
        self,
        ts_id,
        X_past,
        Y_past,
        X_reg_train,
        Y_reg_train,
        step_offset,
    ):
        calib_artifacts = PICalibArtifacts()

        Y_hat = self._forcast_service.predict(
            FCPredictionData(
                ts_id=ts_id,
                X_past=X_past,
                Y_past=Y_past,
                X_step=X_reg_train,
                step_offset=step_offset,
            ),
            retrieve_tensor=False,
        ).point
        eps_reg_train = calc_residuals(y_hat=Y_hat, y=Y_reg_train.numpy())
        calib_artifacts.fc_Y_hat = Y_hat
        calib_artifacts.eps = eps_reg_train
        self._calib_eps_last = eps_reg_train
        # Split Calib Residuals in Moving windows of stepwise y predictions

        eps_reg_train = eps_reg_train.squeeze()
        eps_windowed_x = sliding_window_view(
            eps_reg_train, window_shape=self._past_window_len
        )
        eps_windowed_y = eps_reg_train[self._past_window_len :]

        # Train Regressor(s)
        X_reg = eps_windowed_x[:-1, ..., None]
        if self._matcher_method == "mi":
            self._load_matcher(ts_id=ts_id, data=(X_reg, eps_windowed_y))

        match_mask = self._load_cached_mask(ts_id, X_reg)
        match_mask = match_mask > self._match_threshold

        self.qrf = DistMatchQRF(
            **self._qrf_param,
            alpha=0.1,
            n_quantile_bins=self._beta_calc_bins,
            feature_dim=-1,
            matcher=self._match,
            match_mask=match_mask,
        )

        eps_windowed_x = self._preprocess_inputs(X_reg[:-1])
        self.qrf.fit(eps_windowed_x, eps_windowed_y, preserve_match_mask=True)
        self._n_train_samples = len(eps_windowed_x)
        
        # self.qrf.save(
        #     Path.cwd()
        #     / f"../../models_save/uc/qrf_{self._matcher_method}_{ts_id}.pkl"
        # )

        return calib_artifacts

    def pre_predict(self, **kwargs):
        super().pre_predict(**kwargs)
        self.qrf.set_alpha(kwargs["alpha"], n_quantile_bins=self._beta_calc_bins)
        self.qrf.reset_updates(self._n_train_samples)

    def _predict_step(
        self, pred_data: PIPredictionStepData, **kwargs
    ) -> PIModelPrediction:
        # Retrieve data
        alpha, X_step, X_past, Y_past, eps_past = (
            pred_data.alpha,
            pred_data.X_step,
            pred_data.X_past,
            pred_data.Y_past,
            pred_data.eps_past[-self._past_window_len :],
        )
        # Calculate y_hat and prediction interval for current step
        Y_hat = self._forcast_service.predict(
            FCPredictionData(
                ts_id=pred_data.ts_id,
                X_past=X_past,
                Y_past=Y_past,
                X_step=X_step,
                step_offset=pred_data.step_offset_overall,
            )
        ).point

        X_reg = np.concatenate(
            [
                self._calib_eps_last,
                np.array(eps_past).reshape(-1, 1),
            ]
        )[None, -self._past_window_len - 1 :, ...]

        x_prev_test = self._preprocess_inputs(X_reg[:, -self._past_window_len - 1 : -1, ...])
        y_prev_test = X_reg[0, -1:, 0]
        id_prev_test = np.array([len(X_past)])

        self.qrf.predict_with_update(x_prev_test, y_prev_test, id_prev_test)
        x_test = self._preprocess_inputs(X_reg[:, -self._past_window_len :, ...])
        widths = self.qrf.predict(x_test)

        width_low = widths[0][0]
        width_high = widths[0][1]

        pred_int = Y_hat + width_low, Y_hat + width_high
        return PIModelPrediction(pred_interval=pred_int, fc_Y_hat=Y_hat)

    def _model_matcher(self, x1: np.ndarray, x2: np.ndarray, model: MutualInformation):
        device = next(model.parameters()).device
        x1 = torch.Tensor(x1).unsqueeze(-1).float().to(device)
        x2 = torch.Tensor(x2).unsqueeze(-1).float().to(device)

        return model(x2, x1).detach().cpu().numpy()

    def _load_matcher(self, ts_id: int, data: tuple[np.ndarray, np.ndarray]):
        trainer = MITrainer(ts_id, data, **self._matcher_param)
        if not trainer.model_exists() or self._matcher_param.get("retrain", False):
            trainer.train()

        model = trainer.load()
        self._matcher = partial(self._model_matcher, model=model.eval())

    def _load_cached_mask(self, ts_id: int, data: np.ndarray):
        path = (
            Path.cwd()
            / f"../../models_save/uc/cache_{self._matcher_method}_{ts_id}.npy"
        )
        manager = MaskCacheManager(
            path=path,
            matcher=self._matcher,
            batch_size=self._qrf_param.get("batch_size", None),
        )
        if self._matcher_param.get("retrain", False):
            manager.put(data, data)
        return manager.get(data, data)

    def _preprocess_inputs(self, inputs: np.ndarray):
        match self._input_mode:
            case "delta":
                return np.diff(inputs, 1, axis=-2)
            case "residual":
                return inputs[..., 1:, :] - inputs[..., :1, :]
        return inputs

    def model_ready(self):
        return True

    def can_handle_different_alpha(self):
        return True
