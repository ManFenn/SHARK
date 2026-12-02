from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.floating]


@dataclass
class LinearActionHead:
    """Prior-centered linear head fitted with backpropagation."""

    prior_weights: FloatArray
    residual_weights: FloatArray
    bias: FloatArray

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
        epochs: int = 500,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        seed: int = 0,
        device: str | None = None,
    ) -> "LinearActionHead":
        if features.ndim != 2 or targets.ndim != 2:
            raise ValueError("Features and targets must be 2D")
        if features.shape[0] != targets.shape[0] or not features.shape[0]:
            raise ValueError("Features and targets require matching nonempty rows")
        if epochs <= 0 or learning_rate <= 0.0:
            raise ValueError("Optimization settings must be positive")
        if weight_decay < 0.0:
            raise ValueError("Weight decay must be nonnegative")
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("The BP-linear head requires PyTorch") from error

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
        model = torch.nn.Linear(feature_dimension, action_count).to(resolved_device)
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

        return cls(
            prior_weights=prior.copy(),
            residual_weights=model.weight.detach().cpu().double().numpy().T,
            bias=model.bias.detach().cpu().double().numpy(),
        )

    def scores(self, features: FloatArray) -> FloatArray:
        if features.ndim != 2 or features.shape[1] != self.prior_weights.shape[0]:
            raise ValueError("Expected 2D features matching the linear head")
        return features @ (self.prior_weights + self.residual_weights) + self.bias

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            prior_weights=self.prior_weights,
            residual_weights=self.residual_weights,
            bias=self.bias,
        )

    @classmethod
    def load(cls, path: str) -> "LinearActionHead":
        payload = np.load(path)
        return cls(
            prior_weights=payload["prior_weights"],
            residual_weights=payload["residual_weights"],
            bias=payload["bias"],
        )
