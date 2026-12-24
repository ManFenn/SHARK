from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.floating]
FitSolver = Literal["numpy", "torch"]
TorchDtype = Literal["float32", "float64"]


@dataclass
class AnalyticActionHead:
    """Multi-output ridge head with an equivalent recursive update path."""

    weights: FloatArray
    precision: FloatArray
    ridge: float

    @classmethod
    def fit(
        cls,
        features: FloatArray,
        targets: FloatArray,
        ridge: float = 1.0,
        prior_weights: FloatArray | None = None,
        *,
        solver: FitSolver = "numpy",
        device: str | None = None,
        dtype: TorchDtype = "float64",
    ) -> "AnalyticActionHead":
        _validate_training_arrays(features, targets, ridge)
        if solver not in {"numpy", "torch"}:
            raise ValueError("solver must be 'numpy' or 'torch'")
        if dtype not in {"float32", "float64"}:
            raise ValueError("dtype must be 'float32' or 'float64'")
        dimension = features.shape[1]
        prior = _resolve_prior(
            prior_weights,
            feature_dimension=dimension,
            action_count=targets.shape[1],
        )
        if solver == "torch":
            return cls._fit_torch(
                features,
                targets,
                ridge,
                prior,
                device=device,
                dtype=dtype,
            )
        residual_targets = targets - features @ prior
        if features.shape[0] < dimension:
            dual_gram = features @ features.T + ridge * np.eye(features.shape[0])
            dual_inverse = np.linalg.inv(dual_gram)
            weights = prior + features.T @ dual_inverse @ residual_targets
            precision = (
                np.eye(dimension) - features.T @ dual_inverse @ features
            ) / ridge
        else:
            gram = features.T @ features + ridge * np.eye(dimension)
            precision = np.linalg.inv(gram)
            weights = prior + precision @ features.T @ residual_targets
        return cls(weights=weights, precision=precision, ridge=ridge)

    @classmethod
    def _fit_torch(
        cls,
        features: FloatArray,
        targets: FloatArray,
        ridge: float,
        prior: FloatArray,
        *,
        device: str | None,
        dtype: TorchDtype,
    ) -> "AnalyticActionHead":
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("The torch solver requires PyTorch") from error

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch_dtype = torch.float64 if dtype == "float64" else torch.float32
        feature_tensor = torch.as_tensor(
            features, dtype=torch_dtype, device=resolved_device
        )
        target_tensor = torch.as_tensor(
            targets, dtype=torch_dtype, device=resolved_device
        )
        prior_tensor = torch.as_tensor(
            prior, dtype=torch_dtype, device=resolved_device
        )
        residual_targets = target_tensor - feature_tensor @ prior_tensor
        example_count, dimension = feature_tensor.shape

        if example_count < dimension:
            identity = torch.eye(
                example_count, dtype=torch_dtype, device=resolved_device
            )
            dual_gram = feature_tensor @ feature_tensor.T + ridge * identity
            cholesky = torch.linalg.cholesky(dual_gram)
            dual_residual = torch.cholesky_solve(residual_targets, cholesky)
            dual_features = torch.cholesky_solve(feature_tensor, cholesky)
            weights = prior_tensor + feature_tensor.T @ dual_residual
            precision = (
                torch.eye(dimension, dtype=torch_dtype, device=resolved_device)
                - feature_tensor.T @ dual_features
            ) / ridge
        else:
            gram = feature_tensor.T @ feature_tensor + ridge * torch.eye(
                dimension, dtype=torch_dtype, device=resolved_device
            )
            cholesky = torch.linalg.cholesky(gram)
            precision = torch.cholesky_inverse(cholesky)
            weights = prior_tensor + precision @ feature_tensor.T @ residual_targets

        return cls(
            weights=weights.double().cpu().numpy(),
            precision=precision.double().cpu().numpy(),
            ridge=ridge,
        )

    @classmethod
    def empty(
        cls,
        feature_dimension: int,
        action_count: int,
        ridge: float = 1.0,
        prior_weights: FloatArray | None = None,
    ) -> "AnalyticActionHead":
        if feature_dimension <= 0 or action_count <= 0 or ridge <= 0:
            raise ValueError("Dimensions and ridge must be positive")
        prior = _resolve_prior(prior_weights, feature_dimension, action_count)
        return cls(
            weights=prior.copy(),
            precision=np.eye(feature_dimension, dtype=np.float64) / ridge,
            ridge=ridge,
        )

    def update(
        self,
        features: FloatArray,
        targets: FloatArray,
        forgetting_factor: float = 1.0,
    ) -> None:
        """Apply sequential RLS updates for a batch of observations.

        A forgetting factor of one is exactly equivalent to batch ridge over
        all observations. Values below one exponentially favor recent data for
        semantic-version changes where old targets are stale.
        """

        _validate_training_arrays(features, targets, self.ridge)
        if not 0.0 < forgetting_factor <= 1.0:
            raise ValueError("Forgetting factor must be in (0, 1]")
        if features.shape[1] != self.weights.shape[0]:
            raise ValueError("Feature dimension does not match the head")
        if targets.shape[1] != self.weights.shape[1]:
            raise ValueError("Target dimension does not match the head")

        for feature, target in zip(features, targets, strict=True):
            prior_precision = self.precision / forgetting_factor
            projected = prior_precision @ feature
            gain = projected / (1.0 + feature @ projected)
            residual = target - feature @ self.weights
            self.weights += np.outer(gain, residual)
            self.precision = prior_precision - np.outer(
                gain,
                feature @ prior_precision,
            )

    def update_batch(
        self,
        features: FloatArray,
        targets: FloatArray,
        forgetting_factor: float = 1.0,
    ) -> None:
        """Apply the RLS discount once, then absorb a whole unordered batch."""

        _validate_training_arrays(features, targets, self.ridge)
        if not 0.0 < forgetting_factor <= 1.0:
            raise ValueError("Forgetting factor must be in (0, 1]")
        if features.shape[1] != self.weights.shape[0]:
            raise ValueError("Feature dimension does not match the head")
        if targets.shape[1] != self.weights.shape[1]:
            raise ValueError("Target dimension does not match the head")

        prior_precision = self.precision / forgetting_factor
        projected = prior_precision @ features.T
        innovation = np.eye(features.shape[0]) + features @ projected
        gain = np.linalg.solve(innovation, projected.T).T
        residual = targets - features @ self.weights
        self.weights += gain @ residual
        updated_precision = prior_precision - gain @ projected.T
        self.precision = (updated_precision + updated_precision.T) / 2.0

    def scores(self, features: FloatArray) -> FloatArray:
        if features.ndim != 2 or features.shape[1] != self.weights.shape[0]:
            raise ValueError("Expected a 2D feature matrix matching the head")
        return features @ self.weights

    def leverage(self, features: FloatArray) -> FloatArray:
        """Return ridge leverage in the head's fixed feature space."""

        if features.ndim != 2 or features.shape[1] != self.weights.shape[0]:
            raise ValueError("Expected a 2D feature matrix matching the head")
        return np.einsum("ij,ij->i", features @ self.precision, features)

    def copy(self) -> "AnalyticActionHead":
        return AnalyticActionHead(
            weights=self.weights.copy(),
            precision=self.precision.copy(),
            ridge=self.ridge,
        )

    def with_state(
        self, weights: FloatArray, precision: FloatArray
    ) -> "AnalyticActionHead":
        if weights.shape != self.weights.shape:
            raise ValueError("Replacement weights do not match the head")
        if precision.shape != self.precision.shape:
            raise ValueError("Replacement precision does not match the head")
        return AnalyticActionHead(
            weights=np.asarray(weights, dtype=np.float64).copy(),
            precision=np.asarray(precision, dtype=np.float64).copy(),
            ridge=self.ridge,
        )

    def update_weighted(
        self,
        features: FloatArray,
        targets: FloatArray,
        sample_weights: FloatArray,
    ) -> None:
        """Absorb weighted observations without changing their feature meaning."""

        weights = np.asarray(sample_weights, dtype=np.float64)
        if weights.ndim != 1 or len(weights) != len(features):
            raise ValueError("Sample weights must align with feature rows")
        if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError("Sample weights must be finite and positive")
        scale = np.sqrt(weights)
        self.update_batch(features * scale[:, None], targets * scale[:, None])

    def predict(
        self,
        features: FloatArray,
        allowed_indices: tuple[int, ...] | None = None,
    ) -> NDArray[np.integer]:
        scores = self.scores(features)
        if allowed_indices is None:
            return np.argmax(scores, axis=1)
        if not allowed_indices:
            raise ValueError("At least one output must be allowed")
        if min(allowed_indices) < 0 or max(allowed_indices) >= scores.shape[1]:
            raise ValueError("Allowed output index is outside the action head")
        masked = np.full_like(scores, -np.inf)
        masked[:, allowed_indices] = scores[:, allowed_indices]
        return np.argmax(masked, axis=1)

    def remap_outputs(
        self,
        old_outputs: tuple[str, ...],
        new_outputs: tuple[str, ...],
    ) -> "AnalyticActionHead":
        """Return a head whose output columns follow a changed action registry.

        Existing outputs retain their exact weights. Newly introduced outputs
        start at zero and can immediately be learned with ``update``.
        """

        if len(old_outputs) != self.weights.shape[1]:
            raise ValueError("Old output labels do not match the head")
        if len(set(old_outputs)) != len(old_outputs):
            raise ValueError("Old output labels must be unique")
        if len(set(new_outputs)) != len(new_outputs) or not new_outputs:
            raise ValueError("New output labels must be non-empty and unique")

        old_index = {label: index for index, label in enumerate(old_outputs)}
        weights = np.zeros(
            (self.weights.shape[0], len(new_outputs)),
            dtype=self.weights.dtype,
        )
        for new_index, label in enumerate(new_outputs):
            if label in old_index:
                weights[:, new_index] = self.weights[:, old_index[label]]
        return AnalyticActionHead(
            weights=weights,
            precision=self.precision.copy(),
            ridge=self.ridge,
        )

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            weights=self.weights,
            precision=self.precision,
            ridge=np.array(self.ridge),
        )

    @classmethod
    def load(cls, path: str) -> "AnalyticActionHead":
        payload = np.load(path)
        return cls(
            weights=payload["weights"],
            precision=payload["precision"],
            ridge=float(payload["ridge"]),
        )


def _validate_training_arrays(
    features: FloatArray,
    targets: FloatArray,
    ridge: float,
) -> None:
    if features.ndim != 2 or targets.ndim != 2:
        raise ValueError("Features and targets must both be 2D")
    if features.shape[0] != targets.shape[0]:
        raise ValueError("Features and targets must have the same row count")
    if not features.shape[0] or not features.shape[1] or not targets.shape[1]:
        raise ValueError("Training arrays must be non-empty")
    if ridge <= 0:
        raise ValueError("Ridge must be positive")


def _resolve_prior(
    prior_weights: FloatArray | None,
    feature_dimension: int,
    action_count: int,
) -> FloatArray:
    if prior_weights is None:
        return np.zeros((feature_dimension, action_count), dtype=np.float64)
    if prior_weights.shape != (feature_dimension, action_count):
        raise ValueError("Prior weights do not match feature and action dimensions")
    return np.asarray(prior_weights, dtype=np.float64)
