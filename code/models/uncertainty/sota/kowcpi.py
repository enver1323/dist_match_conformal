import math
from typing import Tuple, Dict, Optional, List

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from scipy.sparse import issparse
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.utils import check_array, check_X_y
from sklearn.utils.validation import check_is_fitted


from models.forcast.forcast_base import PredictionOutputType, FCPredictionData
from models.uncertainty.pi_base import (
    PIModel,
    PIModelPrediction,
    PIPredictionStepData,
    PICalibData,
    PICalibArtifacts,
)
from utils.calc_np import calc_residuals


class ReweightedNadarayaWatson(BaseEstimator, RegressorMixin):
    def __init__(
        self, kernel="epanechnikov", degree=3, coef0=1, gamma=None, kernel_params=None
    ):
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.kernel_params = kernel_params

    def _get_kernel(self, X, y=None):
        if callable(self.kernel):
            params = self.kernel_params or {}
        else:
            params = {"gamma": self.gamma, "degree": self.degree, "coef0": self.coef0}

        return pairwise_kernels(X, y, metric=self.kernel, filter_params=True, **params)

    @property
    def _pairwise(self):
        return self.kernel == "precomputed"

    def _check_fit_arrays(self, X, y, sample_weight=None):
        """Checks fit arrays and scales y if sample_weight is not None."""
        # Convert data
        X, y = check_X_y(
            X, y, accept_sparse=("csr", "csc"), multi_output=True, y_numeric=True
        )

        if sample_weight is not None and not isinstance(sample_weight, float):
            sample_weight = check_array(sample_weight, ensure_2d=False)
            y = np.multiply(sample_weight[:, np.newaxis], y)

        if len(y.shape) == 1:
            y = y.reshape(-1, 1)

        return X, y

    def fit(self, X, y, sample_weight=None):
        X, y = self._check_fit_arrays(X, y, sample_weight)

        self.X_ = X
        self.y_ = y

        return self

    @staticmethod
    def _normalize_kernel(K, overwrite=False):
        """Normalizes kernel to have row sum == 1 if sum != 0"""
        factor = K.sum(axis=1)

        # if kernel has finite support, do not divide by zero
        factor[factor == 0] = 1

        # divide in place
        if overwrite:
            return np.divide(K, factor[:, np.newaxis], K)

        return K / factor[:, np.newaxis]

    def get_weights(self, X):
        check_is_fitted(self, ["X_", "y_"])
        K = self._get_kernel(X, self.X_)

        return self._normalize_kernel(K, overwrite=True)

    def predict(self, X):
        check_is_fitted(self, ["X_", "y_"])

        if len(X.shape) == 1:
            X = X.reshape(-1, 1)

        w = self.get_weights(X)

        if issparse(self.y_):
            # has to be of form sparse.dot(dense)
            # more efficient than w.dot( y_.toarray() )
            return self.y_.T.dot(w.T).T

        return w.dot(self.y_)

    @property
    def nodes(self):
        """Nodes (data)"""
        check_is_fitted(self, ["X_", "y_"])
        return self.y_


class KowCPIModel(PIModel):
    def __init__(self, **kwargs):
        super().__init__(
            use_dedicated_calibration=True,
            fc_prediction_out_modes=(PredictionOutputType.POINT,),
        )
        self._past_window_len = kwargs["past_window_len"]
        self._adaptive_sigma = kwargs["adaptive_sigma"]
        self._use_xt_for_regressor = kwargs["use_xt"]
        self._beta_calc_bins = kwargs.get("beta_calc_bins", 5)
        self._regressor_param = kwargs.get("regressor_param", dict())
        self._use_adaptiveci = kwargs.get("use_adaptiveci", False)
        if self._use_adaptiveci:
            self._gamma = kwargs["gamma"]
        self._alpha_t = None
        self.model = None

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
        return self._train_eps_regressor(
            ts_id=calib_data.ts_id,
            X_past=calib_data.X_pre_calib,
            Y_past=calib_data.Y_pre_calib,
            X_reg_train=calib_data.X_calib,
            Y_reg_train=calib_data.Y_calib,
            alpha=alpha,
            step_offset=calib_data.step_offset,
        )

    def pre_predict(self, **kwargs):
        super().pre_predict(**kwargs)
        self._alpha_t = kwargs["alpha"]  # Reset

    def _predict_step(
        self, pred_data: PIPredictionStepData, **kwargs
    ) -> PIModelPrediction:
        # Retrieve data
        _, X_step, X_past, Y_past, eps_past = (
            pred_data.alpha,
            pred_data.X_step,
            pred_data.X_past,
            pred_data.Y_past,
            pred_data.eps_past[-self._past_window_len :],
        )

        if self._retrain_regressor:
            self._train_eps_regressor(
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                eps_reg_train=np.concatenate((self._calib_eps, eps_past.numpy()))[
                    -len(self._calib_eps) :, :
                ],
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
        if self._use_xt_for_regressor:
            X_reg = np.concatenate(
                (
                    np.array(eps_past).reshape(1, -1),
                    X_past[-self._past_window_len :].reshape(1, -1),
                ),
                axis=1,
            )
        else:
            X_reg = np.array(eps_past).reshape(1, -1)
        # beta = self._get_beta_bins(X_reg, alpha)
        # print(f"Beta: {beta}")
        X_reg = np.nan_to_num(X_reg, nan=0, neginf=0, posinf=0)
        _, widths = self.model.predict(X_reg, self._alpha_t)
        width_low = widths[0][0]
        width_high = widths[0][1]
        # width_low = self._curr_SigmaX * self.model.predict(X_reg, beta)[1][0][0]
        # width_high = self._curr_SigmaX * self.model.predict(X_reg, (1 - alpha + beta))[1][0][1]
        pred_int = Y_hat + width_low, Y_hat + width_high
        return PIModelPrediction(pred_interval=pred_int, fc_Y_hat=Y_hat)

    def _get_beta_bins(self, X_reg, alpha):
        bins = self._beta_calc_bins
        beta_ls = np.linspace(start=0, stop=alpha, num=bins)
        width = np.zeros(bins)
        for i in range(bins):
            width[i] = (
                self.model.predict(X_reg, (1 - alpha + beta_ls[i]))[1][0][0]
                - self.model.predict(X_reg, beta_ls[i])[1][0][1]
            )
        i_star = np.argmin(width)
        return beta_ls[i_star]

    def model_ready(self):
        return self.model is not None

    def required_past_len(self) -> Tuple[int, int]:
        fc_required_len = super().required_past_len()
        return max(fc_required_len[0], self._past_window_len), max(
            fc_required_len[1], self._past_window_len
        )

    def _check_pred_data(self, pred_data: PIPredictionStepData):
        assert pred_data.alpha is not None
        assert pred_data.eps_past is not None

    @property
    def can_handle_different_alpha(self):
        return True
