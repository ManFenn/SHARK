from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, TypeAlias

import numpy as np
from numpy.typing import NDArray

from cag.model.analytic_action_head import AnalyticActionHead


FloatArray = NDArray[np.floating]
KERNEL_HEAD_TYPE = "fixed_center_kernel_analytic_v1"
KernelName = Literal[
    "random_linear",
    "cosine",
    "polynomial",
    "gaussian",
    "laplacian",
    "matern32",
    "matern52",
    "rational_quadratic",
]
SUPPORTED_KERNELS: tuple[KernelName, ...] = (
    "random_linear",
    "cosine",
    "polynomial",
    "gaussian",
    "laplacian",
    "matern32",
    "matern52",
    "rational_quadratic",
)


@dataclass(frozen=True)
class KernelCenterFeatureMap:
    """Fixed center-kernel embedding followed by an explicit bias feature."""

    centers: FloatArray
    beta: float
    input_dimension: int
    feature_mean: FloatArray
    feature_scale: FloatArray
    kernel: KernelName = "gaussian"
    shape: float = 1.0
    strip_input_bias: bool = True

    @classmethod
    def from_features(
        cls,
        features: FloatArray,
        *,
        center_count: int,
        beta_scale: float = 1.0,
        seed: int = 0,
        kernel: KernelName = "gaussian",
        shape: float = 1.0,
        strip_input_bias: bool = True,
    ) -> "KernelCenterFeatureMap":
        body = _feature_body(features, strip_input_bias=strip_input_bias)
        if center_count <= 0 or center_count > len(body):
            raise ValueError("Center count must be in [1, number of feature rows]")
        if beta_scale <= 0.0:
            raise ValueError("Beta scale must be positive")
        _validate_kernel_parameters(kernel, shape)
        rng = np.random.default_rng(seed)
        if kernel == "random_linear":
            centers = rng.normal(size=(center_count, body.shape[1]))
            centers /= np.maximum(
                np.linalg.norm(centers, axis=1, keepdims=True), 1e-12
            )
            beta = 1.0
        else:
            indices = rng.choice(len(body), size=center_count, replace=False)
            centers = np.asarray(body[indices], dtype=np.float64)
            beta = median_beta(centers) * beta_scale
        raw_embedding = center_kernel(
            body, centers, kernel=kernel, beta=beta, shape=shape
        )
        feature_mean = np.mean(raw_embedding, axis=0)
        feature_scale = np.maximum(np.std(raw_embedding, axis=0), 1e-6)
        return cls(
            centers=centers,
            beta=beta,
            input_dimension=features.shape[1],
            feature_mean=feature_mean,
            feature_scale=feature_scale,
            kernel=kernel,
            shape=shape,
            strip_input_bias=strip_input_bias,
        )

    @property
    def output_dimension(self) -> int:
        return len(self.centers) + 1

    def transform(self, features: FloatArray) -> NDArray[np.float64]:
        if features.ndim != 2 or features.shape[1] != self.input_dimension:
            raise ValueError("Features do not match the center map input")
        body = _feature_body(features, strip_input_bias=self.strip_input_bias)
        if body.shape[1] != self.centers.shape[1]:
            raise ValueError("Feature body does not match kernel centers")
        embedded = center_kernel(
            body,
            self.centers,
            kernel=self.kernel,
            beta=self.beta,
            shape=self.shape,
        )
        embedded = (embedded - self.feature_mean) / self.feature_scale
        return np.concatenate(
            [embedded, np.ones((len(embedded), 1), dtype=np.float64)], axis=1
        )


@dataclass
class KernelEmbeddedActionHead:
    """Fixed-memory center-kernel embedding with recursively updated LS state."""

    feature_map: KernelCenterFeatureMap
    analytic_head: AnalyticActionHead

    @classmethod
    def fit(
        cls,
        features: FloatArray,
        targets: FloatArray,
        *,
        center_count: int,
        beta_scale: float = 1.0,
        ridge: float = 1.0,
        seed: int = 0,
        strip_input_bias: bool = True,
        kernel: KernelName = "gaussian",
        shape: float = 1.0,
    ) -> "KernelEmbeddedActionHead":
        feature_map = KernelCenterFeatureMap.from_features(
            features,
            center_count=center_count,
            beta_scale=beta_scale,
            seed=seed,
            kernel=kernel,
            shape=shape,
            strip_input_bias=strip_input_bias,
        )
        analytic = AnalyticActionHead.fit(
            feature_map.transform(features), targets, ridge=ridge
        )
        return cls(feature_map=feature_map, analytic_head=analytic)

    @classmethod
    def empty(
        cls,
        feature_map: KernelCenterFeatureMap,
        action_count: int,
        *,
        ridge: float = 1.0,
    ) -> "KernelEmbeddedActionHead":
        return cls(
            feature_map=feature_map,
            analytic_head=AnalyticActionHead.empty(
                feature_map.output_dimension, action_count, ridge=ridge
            ),
        )

    @property
    def weights(self) -> FloatArray:
        return self.analytic_head.weights

    @property
    def precision(self) -> FloatArray:
        return self.analytic_head.precision

    @property
    def ridge(self) -> float:
        return self.analytic_head.ridge

    def scores(self, features: FloatArray) -> FloatArray:
        return self.analytic_head.scores(self.feature_map.transform(features))

    def predict(
        self,
        features: FloatArray,
        allowed_indices: tuple[int, ...] | None = None,
    ) -> NDArray[np.integer]:
        return self.analytic_head.predict(
            self.feature_map.transform(features), allowed_indices=allowed_indices
        )

    def leverage(self, features: FloatArray) -> FloatArray:
        return self.analytic_head.leverage(self.feature_map.transform(features))

    def update_batch(
        self,
        features: FloatArray,
        targets: FloatArray,
        forgetting_factor: float = 1.0,
    ) -> None:
        self.analytic_head.update_batch(
            self.feature_map.transform(features),
            targets,
            forgetting_factor=forgetting_factor,
        )

    def update_weighted(
        self,
        features: FloatArray,
        targets: FloatArray,
        sample_weights: FloatArray,
    ) -> None:
        self.analytic_head.update_weighted(
            self.feature_map.transform(features), targets, sample_weights
        )

    def copy(self) -> "KernelEmbeddedActionHead":
        return KernelEmbeddedActionHead(
            feature_map=self.feature_map,
            analytic_head=self.analytic_head.copy(),
        )

    def with_state(
        self, weights: FloatArray, precision: FloatArray
    ) -> "KernelEmbeddedActionHead":
        return KernelEmbeddedActionHead(
            feature_map=self.feature_map,
            analytic_head=self.analytic_head.with_state(weights, precision),
        )

    def remap_outputs(
        self,
        old_outputs: tuple[str, ...],
        new_outputs: tuple[str, ...],
    ) -> "KernelEmbeddedActionHead":
        return KernelEmbeddedActionHead(
            feature_map=self.feature_map,
            analytic_head=self.analytic_head.remap_outputs(old_outputs, new_outputs),
        )

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            head_type=np.asarray(KERNEL_HEAD_TYPE),
            centers=self.feature_map.centers,
            beta=np.asarray(self.feature_map.beta),
            input_dimension=np.asarray(self.feature_map.input_dimension),
            feature_mean=self.feature_map.feature_mean,
            feature_scale=self.feature_map.feature_scale,
            kernel=np.asarray(self.feature_map.kernel),
            shape=np.asarray(self.feature_map.shape),
            strip_input_bias=np.asarray(self.feature_map.strip_input_bias),
            weights=self.weights,
            precision=self.precision,
            ridge=np.asarray(self.ridge),
        )

    @classmethod
    def load(cls, path: str) -> "KernelEmbeddedActionHead":
        with np.load(path) as payload:
            head_type = str(payload["head_type"].item())
            if head_type != KERNEL_HEAD_TYPE:
                raise ValueError(f"Unsupported center-kernel head type: {head_type}")
            kernel = str(payload["kernel"].item())
            shape = float(payload["shape"])
            _validate_kernel_parameters(kernel, shape)
            feature_map = KernelCenterFeatureMap(
                centers=np.asarray(payload["centers"], dtype=np.float64),
                beta=float(payload["beta"]),
                input_dimension=int(payload["input_dimension"]),
                feature_mean=np.asarray(payload["feature_mean"], dtype=np.float64),
                feature_scale=np.asarray(payload["feature_scale"], dtype=np.float64),
                kernel=kernel,
                shape=shape,
                strip_input_bias=bool(payload["strip_input_bias"]),
            )
            analytic = AnalyticActionHead(
                weights=np.asarray(payload["weights"], dtype=np.float64),
                precision=np.asarray(payload["precision"], dtype=np.float64),
                ridge=float(payload["ridge"]),
            )
        if analytic.weights.shape[0] != feature_map.output_dimension:
            raise ValueError("Kernel feature map and analytic state disagree")
        if feature_map.feature_mean.shape != (len(feature_map.centers),) or (
            feature_map.feature_scale.shape != (len(feature_map.centers),)
        ):
            raise ValueError("Kernel normalization state does not match centers")
        if np.any(feature_map.feature_scale <= 0.0):
            raise ValueError("Kernel feature scales must be positive")
        return cls(feature_map=feature_map, analytic_head=analytic)


ActionHead: TypeAlias = AnalyticActionHead | KernelEmbeddedActionHead


def load_action_head(path: str | Path) -> ActionHead:
    path = str(path)
    with np.load(path) as payload:
        head_type = str(payload["head_type"].item()) if "head_type" in payload else None
    if head_type is None:
        return AnalyticActionHead.load(path)
    if head_type == KERNEL_HEAD_TYPE:
        return KernelEmbeddedActionHead.load(path)
    raise ValueError(f"Unsupported action head type: {head_type}")


def action_head_metadata(
    head: ActionHead, source_metrics: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    source = dict(source_metrics or {})
    source_family = source.get("head_family", source)
    prefix_tree = source.get("prefix_tree", {})
    target_builder = prefix_tree.get("target_builder")
    uncertainty_method = prefix_tree.get("uncertainty_method")
    if target_builder == "advantage_weighted" and uncertainty_method:
        update_variant = f"{target_builder}:{uncertainty_method}"
    elif target_builder:
        update_variant = target_builder
    else:
        update_variant = uncertainty_method or source_family.get(
            "update_variant", "initialization"
        )
    if isinstance(head, KernelEmbeddedActionHead):
        return {
            "family": "fixed_center_kernel",
            "kernel": head.feature_map.kernel,
            "kernel_shape": head.feature_map.shape,
            "center_count": len(head.feature_map.centers),
            "target_mode": source_family.get("target_mode", "unknown"),
            "distill_alpha": source_family.get("distill_alpha", 0.0),
            "update_variant": update_variant,
            "fixed_state_bytes": int(
                head.feature_map.centers.nbytes
                + head.feature_map.feature_mean.nbytes
                + head.feature_map.feature_scale.nbytes
                + head.weights.nbytes
                + head.precision.nbytes
            ),
        }
    return {
        "family": "full_linear",
        "kernel": "linear_full",
        "kernel_shape": 1.0,
        "center_count": None,
        "target_mode": source_family.get("target_mode", "source"),
        "distill_alpha": source_family.get("distill_alpha", 0.0),
        "update_variant": update_variant,
        "fixed_state_bytes": int(head.weights.nbytes + head.precision.nbytes),
    }


def squared_distances(left: FloatArray, right: FloatArray) -> NDArray[np.float64]:
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("Distance operands must be aligned 2D matrices")
    squared = (
        np.sum(left * left, axis=1, keepdims=True)
        + np.sum(right * right, axis=1)[None, :]
        - 2.0 * left @ right.T
    )
    return np.maximum(squared, 0.0)


def center_kernel(
    left: FloatArray,
    centers: FloatArray,
    *,
    kernel: KernelName,
    beta: float,
    shape: float = 1.0,
) -> NDArray[np.float64]:
    _validate_kernel_parameters(kernel, shape)
    if beta <= 0.0:
        raise ValueError("Kernel beta must be positive")
    if kernel == "random_linear":
        return left @ centers.T
    if kernel in {"cosine", "polynomial"}:
        left_norm = np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1e-12)
        center_norm = np.maximum(
            np.linalg.norm(centers, axis=1, keepdims=True).T, 1e-12
        )
        cosine = (left @ centers.T) / (left_norm * center_norm)
        if kernel == "cosine":
            return cosine
        degree = int(shape)
        return np.power(np.maximum((cosine + 1.0) / 2.0, 0.0), degree)

    scaled_squared = beta * squared_distances(left, centers)
    if kernel == "gaussian":
        return np.exp(-scaled_squared)
    radius = np.sqrt(scaled_squared)
    if kernel == "laplacian":
        return np.exp(-radius)
    if kernel == "matern32":
        scaled = np.sqrt(3.0) * radius
        return (1.0 + scaled) * np.exp(-scaled)
    if kernel == "matern52":
        scaled = np.sqrt(5.0) * radius
        return (1.0 + scaled + scaled * scaled / 3.0) * np.exp(-scaled)
    if kernel == "rational_quadratic":
        return np.power(1.0 + scaled_squared / (2.0 * shape), -shape)
    raise AssertionError(f"Unhandled kernel: {kernel}")


def median_beta(features: FloatArray) -> float:
    if features.ndim != 2 or not len(features):
        raise ValueError("Median beta requires a nonempty 2D feature matrix")
    squared = squared_distances(features, features)
    positive = squared[np.triu_indices(len(features), k=1)]
    positive = positive[positive > 1e-12]
    return 1.0 if not len(positive) else 1.0 / float(np.median(positive))


def _feature_body(
    features: FloatArray, *, strip_input_bias: bool
) -> NDArray[np.float64]:
    if features.ndim != 2 or not features.shape[0] or not features.shape[1]:
        raise ValueError("Features must be a nonempty 2D matrix")
    values = np.asarray(features, dtype=np.float64)
    if not strip_input_bias:
        return values
    if features.shape[1] < 2:
        raise ValueError("Bias-stripped features require at least two columns")
    if not np.allclose(values[:, -1], 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("The final input feature is not the expected constant bias")
    return values[:, :-1]


def _validate_kernel_parameters(kernel: str, shape: float) -> None:
    if kernel not in SUPPORTED_KERNELS:
        raise ValueError(f"Unsupported center kernel: {kernel}")
    if shape <= 0.0 or not np.isfinite(shape):
        raise ValueError("Kernel shape must be finite and positive")
    if kernel == "polynomial" and float(int(shape)) != float(shape):
        raise ValueError("Polynomial kernel shape must be an integer degree")


# Backward-friendly names for the Gaussian special case used in early experiments.
GaussianCenterFeatureMap = KernelCenterFeatureMap
GaussianEmbeddedActionHead = KernelEmbeddedActionHead
