from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.floating]
BPObjective = Literal["cross_entropy", "squared_error"]


@dataclass
class StreamingLinearHead:
    """No-replay linear head updated with AdamW on each arriving stage."""

    linear_weights: FloatArray
    bias: FloatArray
    learning_rate: float
    weight_decay: float = 0.0
    examples_seen: int = 0

    @classmethod
    def empty(
        cls,
        feature_dimension: int,
        action_count: int,
        *,
        learning_rate: float,
        weight_decay: float = 0.0,
    ) -> "StreamingLinearHead":
        if feature_dimension <= 0 or action_count <= 0:
            raise ValueError("Dimensions must be positive")
        if learning_rate <= 0.0 or weight_decay < 0.0:
            raise ValueError("Invalid optimization settings")
        return cls(
            linear_weights=np.zeros(
                (feature_dimension, action_count), dtype=np.float64
            ),
            bias=np.zeros(action_count, dtype=np.float64),
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )

    @classmethod
    def from_prior(
        cls,
        prior_weights: FloatArray,
        *,
        learning_rate: float,
        weight_decay: float = 0.0,
    ) -> "StreamingLinearHead":
        weights = np.asarray(prior_weights, dtype=np.float64)
        if weights.ndim != 2 or not all(weights.shape):
            raise ValueError("Prior weights must be a non-empty matrix")
        if learning_rate <= 0.0 or weight_decay < 0.0:
            raise ValueError("Invalid optimization settings")
        return cls(
            linear_weights=weights.copy(),
            bias=np.zeros(weights.shape[1], dtype=np.float64),
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )

    @property
    def weights(self) -> FloatArray:
        return self.linear_weights

    def scores(self, features: FloatArray) -> FloatArray:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.linear_weights.shape[0]:
            raise ValueError("Expected a 2D feature matrix matching the head")
        return values @ self.linear_weights + self.bias

    def update_epochs(
        self,
        features: FloatArray,
        targets: FloatArray,
        *,
        epochs: int,
        objective: BPObjective = "cross_entropy",
        allowed_indices: tuple[int, ...] | None = None,
    ) -> None:
        values, labels = _validate_examples(features, targets)
        if values.shape[1] != self.linear_weights.shape[0]:
            raise ValueError("Feature dimension does not match the head")
        if labels.shape[1] != self.linear_weights.shape[1]:
            raise ValueError("Target dimension does not match the head")
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if objective not in {"cross_entropy", "squared_error"}:
            raise ValueError("Unknown BP objective")
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("The streaming BP-linear head requires PyTorch") from error

        device = "cuda" if torch.cuda.is_available() else "cpu"
        x = torch.as_tensor(values, dtype=torch.float32, device=device)
        y = torch.as_tensor(labels, dtype=torch.float32, device=device)
        allowed = _allowed_index_tensor(
            allowed_indices, action_count=labels.shape[1], device=device
        )
        model = torch.nn.Linear(
            self.linear_weights.shape[0], self.linear_weights.shape[1]
        ).to(device)
        with torch.no_grad():
            model.weight.copy_(
                torch.as_tensor(self.linear_weights.T, dtype=torch.float32, device=device)
            )
            model.bias.copy_(
                torch.as_tensor(self.bias, dtype=torch.float32, device=device)
            )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            predictions = model(x)
            training_targets = y
            if allowed is not None:
                predictions = predictions.index_select(1, allowed)
                training_targets = training_targets.index_select(1, allowed)
            if objective == "squared_error":
                loss = torch.mean((predictions - training_targets) ** 2)
            else:
                log_probabilities = predictions.log_softmax(dim=-1)
                loss = -(training_targets * log_probabilities).sum(dim=-1).mean()
            loss.backward()
            optimizer.step()
        self.linear_weights = model.weight.detach().cpu().double().numpy().T
        self.bias = model.bias.detach().cpu().double().numpy()
        self.examples_seen += len(values)

    def copy(self) -> "StreamingLinearHead":
        return StreamingLinearHead(
            linear_weights=self.linear_weights.copy(),
            bias=self.bias.copy(),
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            examples_seen=self.examples_seen,
        )

    @property
    def state_bytes(self) -> int:
        return int(self.linear_weights.nbytes + self.bias.nbytes)


@dataclass
class StreamingMLPHead:
    """No-replay MLP updated by backpropagation on each arriving stage."""

    input_weights: FloatArray
    input_bias: FloatArray
    output_weights: FloatArray
    output_bias: FloatArray
    prior_weights: FloatArray
    learning_rate: float
    weight_decay: float = 0.0
    examples_seen: int = 0

    @classmethod
    def empty(
        cls,
        feature_dimension: int,
        action_count: int,
        *,
        hidden_dimension: int,
        learning_rate: float,
        weight_decay: float = 0.0,
        seed: int = 0,
    ) -> "StreamingMLPHead":
        if feature_dimension <= 0 or action_count <= 0 or hidden_dimension <= 0:
            raise ValueError("Dimensions must be positive")
        if learning_rate <= 0.0 or weight_decay < 0.0:
            raise ValueError("Invalid optimization settings")
        rng = np.random.default_rng(seed)
        input_scale = np.sqrt(2.0 / (feature_dimension + hidden_dimension))
        output_scale = np.sqrt(2.0 / (hidden_dimension + action_count))
        return cls(
            input_weights=rng.normal(
                scale=input_scale, size=(feature_dimension, hidden_dimension)
            ),
            input_bias=np.zeros(hidden_dimension, dtype=np.float64),
            output_weights=rng.normal(
                scale=output_scale, size=(hidden_dimension, action_count)
            ),
            output_bias=np.zeros(action_count, dtype=np.float64),
            prior_weights=np.zeros(
                (feature_dimension, action_count), dtype=np.float64
            ),
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )

    @classmethod
    def from_prior(
        cls,
        prior_weights: FloatArray,
        *,
        hidden_dimension: int,
        learning_rate: float,
        weight_decay: float = 0.0,
        seed: int = 0,
    ) -> "StreamingMLPHead":
        weights = np.asarray(prior_weights, dtype=np.float64)
        if weights.ndim != 2 or not all(weights.shape):
            raise ValueError("Prior weights must be a non-empty matrix")
        head = cls.empty(
            weights.shape[0],
            weights.shape[1],
            hidden_dimension=hidden_dimension,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            seed=seed,
        )
        head.prior_weights = weights.copy()
        head.output_weights.fill(0.0)
        head.output_bias.fill(0.0)
        return head

    @property
    def weights(self) -> FloatArray:
        """Expose the input/output dimensions expected by action generators."""

        return self.prior_weights

    def scores(self, features: FloatArray) -> FloatArray:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.input_weights.shape[0]:
            raise ValueError("Expected a 2D feature matrix matching the head")
        hidden = _gelu_tanh(values @ self.input_weights + self.input_bias)
        return (
            values @ self.prior_weights
            + hidden @ self.output_weights
            + self.output_bias
        )

    def update_epochs(
        self,
        features: FloatArray,
        targets: FloatArray,
        *,
        epochs: int,
        objective: BPObjective = "cross_entropy",
        allowed_indices: tuple[int, ...] | None = None,
    ) -> None:
        values, labels = _validate_examples(features, targets)
        if values.shape[1] != self.input_weights.shape[0]:
            raise ValueError("Feature dimension does not match the head")
        if labels.shape[1] != self.output_weights.shape[1]:
            raise ValueError("Target dimension does not match the head")
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if objective not in {"cross_entropy", "squared_error"}:
            raise ValueError("Unknown BP objective")
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("The streaming BP-MLP head requires PyTorch") from error

        device = "cuda" if torch.cuda.is_available() else "cpu"
        x = torch.as_tensor(values, dtype=torch.float32, device=device)
        y = torch.as_tensor(labels, dtype=torch.float32, device=device)
        allowed = _allowed_index_tensor(
            allowed_indices, action_count=labels.shape[1], device=device
        )
        prior = torch.as_tensor(
            self.prior_weights, dtype=torch.float32, device=device
        )
        first = torch.nn.Linear(
            self.input_weights.shape[0], self.input_weights.shape[1]
        ).to(device)
        second = torch.nn.Linear(
            self.output_weights.shape[0], self.output_weights.shape[1]
        ).to(device)
        with torch.no_grad():
            first.weight.copy_(
                torch.as_tensor(self.input_weights.T, dtype=torch.float32, device=device)
            )
            first.bias.copy_(
                torch.as_tensor(self.input_bias, dtype=torch.float32, device=device)
            )
            second.weight.copy_(
                torch.as_tensor(self.output_weights.T, dtype=torch.float32, device=device)
            )
            second.bias.copy_(
                torch.as_tensor(self.output_bias, dtype=torch.float32, device=device)
            )
        parameters = list(first.parameters()) + list(second.parameters())
        optimizer = torch.optim.AdamW(
            parameters, lr=self.learning_rate, weight_decay=self.weight_decay
        )
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            logits = x @ prior + second(
                torch.nn.functional.gelu(first(x), approximate="tanh")
            )
            training_targets = y
            if allowed is not None:
                logits = logits.index_select(1, allowed)
                training_targets = training_targets.index_select(1, allowed)
            if objective == "squared_error":
                loss = torch.mean((logits - training_targets) ** 2)
            else:
                log_probabilities = logits.log_softmax(dim=-1)
                loss = -(training_targets * log_probabilities).sum(dim=-1).mean()
            loss.backward()
            optimizer.step()
        self.input_weights = first.weight.detach().cpu().double().numpy().T
        self.input_bias = first.bias.detach().cpu().double().numpy()
        self.output_weights = second.weight.detach().cpu().double().numpy().T
        self.output_bias = second.bias.detach().cpu().double().numpy()
        self.examples_seen += len(values)

    def copy(self) -> "StreamingMLPHead":
        return StreamingMLPHead(
            input_weights=self.input_weights.copy(),
            input_bias=self.input_bias.copy(),
            output_weights=self.output_weights.copy(),
            output_bias=self.output_bias.copy(),
            prior_weights=self.prior_weights.copy(),
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            examples_seen=self.examples_seen,
        )

    @property
    def state_bytes(self) -> int:
        return int(
            self.input_weights.nbytes
            + self.input_bias.nbytes
            + self.output_weights.nbytes
            + self.output_bias.nbytes
            + self.prior_weights.nbytes
        )


@dataclass
class StreamingSoftmaxHead:
    """One-pass softmax-SGD control for a fixed action feature stream."""

    weights: FloatArray
    learning_rate: float
    l2: float = 0.0
    examples_seen: int = 0

    @classmethod
    def empty(
        cls,
        feature_dimension: int,
        action_count: int,
        *,
        learning_rate: float,
        l2: float = 0.0,
    ) -> "StreamingSoftmaxHead":
        if feature_dimension <= 0 or action_count <= 0:
            raise ValueError("Dimensions must be positive")
        if learning_rate <= 0.0 or l2 < 0.0:
            raise ValueError("learning_rate must be positive and l2 non-negative")
        return cls(
            weights=np.zeros((feature_dimension, action_count), dtype=np.float64),
            learning_rate=learning_rate,
            l2=l2,
        )

    def scores(self, features: FloatArray) -> FloatArray:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.weights.shape[0]:
            raise ValueError("Expected a 2D feature matrix matching the head")
        return values @ self.weights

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
        masked = np.full_like(scores, -np.inf)
        masked[:, allowed_indices] = scores[:, allowed_indices]
        return np.argmax(masked, axis=1)

    def update(self, features: FloatArray, targets: FloatArray) -> None:
        values, labels = _validate_examples(features, targets)
        if values.shape[1] != self.weights.shape[0]:
            raise ValueError("Feature dimension does not match the head")
        if labels.shape[1] != self.weights.shape[1]:
            raise ValueError("Target dimension does not match the head")

        labels = labels / np.sum(labels, axis=1, keepdims=True)
        for feature, target in zip(values, labels, strict=True):
            logits = feature @ self.weights
            logits -= np.max(logits)
            probabilities = np.exp(logits)
            probabilities /= np.sum(probabilities)
            gradient = np.outer(feature, probabilities - target)
            if self.l2:
                gradient += self.l2 * self.weights
            step = self.learning_rate / max(float(feature @ feature), 1e-12)
            self.weights -= step * gradient
            self.examples_seen += 1

    def update_epochs(
        self, features: FloatArray, targets: FloatArray, *, epochs: int
    ) -> None:
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        for _ in range(epochs):
            self.update(features, targets)

    def update_distilled(
        self,
        features: FloatArray,
        targets: FloatArray,
        *,
        teacher_weights: FloatArray,
        preserve_indices: tuple[int, ...],
        alpha: float,
        temperature: float,
        epochs: int,
    ) -> None:
        values, labels = _validate_examples(features, targets)
        teacher = np.asarray(teacher_weights, dtype=np.float64)
        if teacher.shape != self.weights.shape:
            raise ValueError("Teacher weights do not match the student")
        if not preserve_indices or not 0.0 <= alpha <= 1.0 or temperature <= 0.0:
            raise ValueError("Invalid distillation configuration")
        labels = labels / np.sum(labels, axis=1, keepdims=True)
        logits = values @ teacher / temperature
        masked = np.full_like(logits, -np.inf)
        masked[:, preserve_indices] = logits[:, preserve_indices]
        probabilities = _softmax(masked)
        distilled = (1.0 - alpha) * labels + alpha * probabilities
        self.update_epochs(values, distilled, epochs=epochs)

    def copy(self) -> "StreamingSoftmaxHead":
        return StreamingSoftmaxHead(
            weights=self.weights.copy(),
            learning_rate=self.learning_rate,
            l2=self.l2,
            examples_seen=self.examples_seen,
        )

    def remap_outputs(
        self,
        old_outputs: tuple[str, ...],
        new_outputs: tuple[str, ...],
    ) -> "StreamingSoftmaxHead":
        weights = remap_target_columns(self.weights, old_outputs, new_outputs)
        return StreamingSoftmaxHead(
            weights=weights,
            learning_rate=self.learning_rate,
            l2=self.l2,
            examples_seen=self.examples_seen,
        )

    @property
    def state_bytes(self) -> int:
        return int(self.weights.nbytes)


@dataclass
class OnlineEWCSoftmaxHead:
    """No-replay linear softmax control with online diagonal EWC."""

    weights: FloatArray
    fisher: FloatArray
    anchor: FloatArray
    learning_rate: float
    ewc_lambda: float
    fisher_decay: float = 1.0
    l2: float = 0.0
    examples_seen: int = 0

    @classmethod
    def empty(
        cls,
        feature_dimension: int,
        action_count: int,
        *,
        learning_rate: float,
        ewc_lambda: float,
        fisher_decay: float = 1.0,
        l2: float = 0.0,
    ) -> "OnlineEWCSoftmaxHead":
        if feature_dimension <= 0 or action_count <= 0:
            raise ValueError("Dimensions must be positive")
        if (
            learning_rate <= 0.0
            or ewc_lambda < 0.0
            or not 0.0 <= fisher_decay <= 1.0
            or l2 < 0.0
        ):
            raise ValueError("Invalid EWC configuration")
        shape = (feature_dimension, action_count)
        return cls(
            weights=np.zeros(shape, dtype=np.float64),
            fisher=np.zeros(shape, dtype=np.float64),
            anchor=np.zeros(shape, dtype=np.float64),
            learning_rate=learning_rate,
            ewc_lambda=ewc_lambda,
            fisher_decay=fisher_decay,
            l2=l2,
        )

    def scores(self, features: FloatArray) -> FloatArray:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.weights.shape[0]:
            raise ValueError("Expected a 2D feature matrix matching the head")
        return values @ self.weights

    def update_phase(
        self, features: FloatArray, targets: FloatArray, *, epochs: int
    ) -> None:
        values, labels = _validate_examples(features, targets)
        if (
            values.shape[1] != self.weights.shape[0]
            or labels.shape[1] != self.weights.shape[1]
        ):
            raise ValueError("Examples do not match the EWC head")
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        labels = labels / np.sum(labels, axis=1, keepdims=True)
        feature_scale = max(
            float(np.mean(np.sum(values * values, axis=1))), 1e-12
        )
        for _ in range(epochs):
            probabilities = _softmax(values @ self.weights)
            gradient = values.T @ (probabilities - labels) / len(values)
            if self.l2:
                gradient += self.l2 * self.weights
            if self.examples_seen:
                gradient += self.ewc_lambda * self.fisher * (
                    self.weights - self.anchor
                )
            self.weights -= self.learning_rate * gradient / feature_scale

        probabilities = _softmax(values @ self.weights)
        errors_squared = (probabilities - labels) ** 2
        phase_fisher = (values * values).T @ errors_squared / len(values)
        self.fisher = self.fisher_decay * self.fisher + phase_fisher
        self.anchor = self.weights.copy()
        self.examples_seen += len(values)

    def copy(self) -> "OnlineEWCSoftmaxHead":
        return OnlineEWCSoftmaxHead(
            weights=self.weights.copy(),
            fisher=self.fisher.copy(),
            anchor=self.anchor.copy(),
            learning_rate=self.learning_rate,
            ewc_lambda=self.ewc_lambda,
            fisher_decay=self.fisher_decay,
            l2=self.l2,
            examples_seen=self.examples_seen,
        )

    @property
    def state_bytes(self) -> int:
        return int(self.weights.nbytes + self.fisher.nbytes + self.anchor.nbytes)


@dataclass
class ReservoirReplayBuffer:
    """Deterministic fixed-capacity reservoir over prefix training examples."""

    capacity: int
    seed: int
    _features: list[FloatArray] = field(default_factory=list)
    _targets: list[FloatArray] = field(default_factory=list)
    _examples_seen: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError("Replay capacity must be positive")
        self._rng = np.random.default_rng(self.seed)

    def add(self, features: FloatArray, targets: FloatArray) -> None:
        values, labels = _validate_examples(features, targets)
        if self._features and values.shape[1] != self._features[0].shape[0]:
            raise ValueError("Replay feature dimension changed")
        if self._targets and labels.shape[1] != self._targets[0].shape[0]:
            raise ValueError("Replay target dimension changed")

        for feature, target in zip(values, labels, strict=True):
            self._examples_seen += 1
            if len(self._features) < self.capacity:
                self._features.append(feature.copy())
                self._targets.append(target.copy())
                continue
            slot = int(self._rng.integers(0, self._examples_seen))
            if slot < self.capacity:
                self._features[slot] = feature.copy()
                self._targets[slot] = target.copy()

    def remap_outputs(
        self,
        old_outputs: tuple[str, ...],
        new_outputs: tuple[str, ...],
    ) -> None:
        if not self._targets:
            return
        stacked = np.stack(self._targets)
        remapped = remap_target_columns(stacked, old_outputs, new_outputs)
        self._targets = [row.copy() for row in remapped]

    def arrays(self) -> tuple[FloatArray, FloatArray]:
        if not self._features:
            raise ValueError("Replay buffer is empty")
        return np.stack(self._features), np.stack(self._targets)

    @property
    def examples_seen(self) -> int:
        return self._examples_seen

    @property
    def size(self) -> int:
        return len(self._features)

    @property
    def state_bytes(self) -> int:
        if not self._features:
            return 0
        return int(sum(row.nbytes for row in self._features + self._targets))


def remap_target_columns(
    values: FloatArray,
    old_outputs: tuple[str, ...],
    new_outputs: tuple[str, ...],
) -> FloatArray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(old_outputs):
        raise ValueError("Old output labels do not match the matrix")
    if len(set(old_outputs)) != len(old_outputs):
        raise ValueError("Old output labels must be unique")
    if not new_outputs or len(set(new_outputs)) != len(new_outputs):
        raise ValueError("New output labels must be non-empty and unique")
    old_index = {label: index for index, label in enumerate(old_outputs)}
    remapped = np.zeros((len(matrix), len(new_outputs)), dtype=np.float64)
    for new_index, label in enumerate(new_outputs):
        if label in old_index:
            remapped[:, new_index] = matrix[:, old_index[label]]
    return remapped


def _validate_examples(
    features: FloatArray,
    targets: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    values = np.asarray(features, dtype=np.float64)
    labels = np.asarray(targets, dtype=np.float64)
    if values.ndim != 2 or labels.ndim != 2:
        raise ValueError("Features and targets must both be 2D")
    if len(values) == 0 or len(values) != len(labels):
        raise ValueError("Features and targets must have a non-empty shared row count")
    if np.any(~np.isfinite(values)) or np.any(~np.isfinite(labels)):
        raise ValueError("Features and targets must be finite")
    if np.any(labels < 0.0) or np.any(np.sum(labels, axis=1) <= 0.0):
        raise ValueError("Each target row must have positive non-negative mass")
    return values, labels


def _allowed_index_tensor(
    allowed_indices: tuple[int, ...] | None,
    *,
    action_count: int,
    device: str,
):
    if allowed_indices is None:
        return None
    if not allowed_indices or len(set(allowed_indices)) != len(allowed_indices):
        raise ValueError("Allowed output indices must be non-empty and unique")
    if min(allowed_indices) < 0 or max(allowed_indices) >= action_count:
        raise ValueError("Allowed output index is outside the action head")
    import torch

    return torch.as_tensor(allowed_indices, dtype=torch.long, device=device)


def _softmax(logits: FloatArray) -> FloatArray:
    values = np.asarray(logits, dtype=np.float64)
    maxima = np.max(values, axis=1, keepdims=True)
    exponentials = np.exp(values - maxima)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def _gelu_tanh(values: FloatArray) -> FloatArray:
    coefficient = np.sqrt(2.0 / np.pi)
    return 0.5 * values * (
        1.0 + np.tanh(coefficient * (values + 0.044715 * values**3))
    )
