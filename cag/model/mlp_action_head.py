from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.floating]


@dataclass
class MLPActionHead:
    """Two-layer backprop head over frozen routing features."""

    prior_weights: FloatArray
    input_weights: FloatArray
    input_bias: FloatArray
    output_weights: FloatArray
    output_bias: FloatArray

    @property
    def weights(self) -> FloatArray:
        """Expose the feature/output shape expected by action generators."""

        return self.prior_weights

    @classmethod
    def fit(
        cls,
        features: FloatArray,
        targets: FloatArray,
        *,
        sample_weights: FloatArray | None = None,
        prior_weights: FloatArray | None = None,
        hidden_size: int = 256,
        epochs: int = 500,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 0,
        device: str | None = None,
    ) -> "MLPActionHead":
        if features.ndim != 2 or targets.ndim != 2:
            raise ValueError("Features and targets must be 2D")
        if features.shape[0] != targets.shape[0] or not features.shape[0]:
            raise ValueError("Features and targets require matching nonempty rows")
        if hidden_size <= 0 or epochs <= 0 or learning_rate <= 0.0:
            raise ValueError("MLP dimensions and optimization settings must be positive")
        if weight_decay < 0.0:
            raise ValueError("Weight decay must be nonnegative")
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("The BP-MLP head requires PyTorch") from error

        feature_dimension = features.shape[1]
        action_count = targets.shape[1]
        prior = (
            np.zeros((feature_dimension, action_count), dtype=np.float64)
            if prior_weights is None
            else np.asarray(prior_weights, dtype=np.float64)
        )
        if prior.shape != (feature_dimension, action_count):
            raise ValueError("Prior weights do not match feature and action dimensions")
        weights = (
            np.ones(len(features), dtype=np.float64)
            if sample_weights is None
            else np.asarray(sample_weights, dtype=np.float64)
        )
        if weights.shape != (len(features),) or np.any(weights <= 0.0):
            raise ValueError("Sample weights must be positive and match feature rows")
        weights = weights / float(np.mean(weights))

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        if resolved_device.startswith("cuda"):
            torch.cuda.manual_seed_all(seed)
        feature_tensor = torch.as_tensor(
            features, dtype=torch.float32, device=resolved_device
        )
        target_tensor = torch.as_tensor(
            targets, dtype=torch.float32, device=resolved_device
        )
        weight_tensor = torch.as_tensor(
            weights, dtype=torch.float32, device=resolved_device
        )
        prior_tensor = torch.as_tensor(
            prior, dtype=torch.float32, device=resolved_device
        )
        model = torch.nn.Sequential(
            torch.nn.Linear(feature_dimension, hidden_size),
            torch.nn.GELU(approximate="tanh"),
            torch.nn.Linear(hidden_size, action_count),
        ).to(resolved_device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        model.train()
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            predictions = feature_tensor @ prior_tensor + model(feature_tensor)
            per_example = torch.mean((predictions - target_tensor) ** 2, dim=1)
            loss = torch.mean(weight_tensor * per_example)
            loss.backward()
            optimizer.step()

        first = model[0]
        second = model[2]
        return cls(
            prior_weights=prior.copy(),
            input_weights=first.weight.detach().cpu().double().numpy().T,
            input_bias=first.bias.detach().cpu().double().numpy(),
            output_weights=second.weight.detach().cpu().double().numpy().T,
            output_bias=second.bias.detach().cpu().double().numpy(),
        )

    def scores(self, features: FloatArray) -> FloatArray:
        if features.ndim != 2 or features.shape[1] != self.prior_weights.shape[0]:
            raise ValueError("Expected 2D features matching the MLP head")
        hidden = _gelu_tanh(features @ self.input_weights + self.input_bias)
        return (
            features @ self.prior_weights
            + hidden @ self.output_weights
            + self.output_bias
        )

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            prior_weights=self.prior_weights,
            input_weights=self.input_weights,
            input_bias=self.input_bias,
            output_weights=self.output_weights,
            output_bias=self.output_bias,
        )

    @classmethod
    def load(cls, path: str) -> "MLPActionHead":
        payload = np.load(path)
        return cls(
            prior_weights=payload["prior_weights"],
            input_weights=payload["input_weights"],
            input_bias=payload["input_bias"],
            output_weights=payload["output_weights"],
            output_bias=payload["output_bias"],
        )


def _gelu_tanh(values: FloatArray) -> FloatArray:
    coefficient = np.sqrt(2.0 / np.pi)
    return 0.5 * values * (
        1.0 + np.tanh(coefficient * (values + 0.044715 * values**3))
    )
