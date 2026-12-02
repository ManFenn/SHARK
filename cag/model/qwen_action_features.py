from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from cag.model.action_tokens import ActionTokenRegistry
from cag.model.analytic_action_head import AnalyticActionHead
from cag.inference.kv_reuse import GUIDANCE_SLOT, build_slotted_prompt_ids


class FrozenQwenActionFeatures:
    """Extract prefix-conditioned hidden states using one token per action."""

    def __init__(
        self,
        model_path: str,
        registry: ActionTokenRegistry,
        device: str | None = None,
        feature_prompt: str = "raw",
        feature_layer: int = -1,
        feature_pooling: str = "last",
        tool_contracts: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.registry = registry
        if feature_prompt not in {"raw", "routing"}:
            raise ValueError("feature_prompt must be 'raw' or 'routing'")
        self.feature_prompt = feature_prompt
        self.feature_layer = feature_layer
        if feature_pooling not in {"last", "task_mean_last"}:
            raise ValueError("feature_pooling must be 'last' or 'task_mean_last'")
        self.feature_pooling = feature_pooling
        self.tool_contracts = (
            list(tool_contracts) if tool_contracts is not None else None
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self._ensure_padding_token(self.tokenizer)
        additional_tokens = list(registry.additional_tokens)
        if self.tool_contracts is not None:
            additional_tokens.append(GUIDANCE_SLOT)
        self.tokenizer.add_special_tokens(
            {"additional_special_tokens": additional_tokens}
        )
        model_kwargs: dict[str, Any] = {
            "torch_dtype": torch.bfloat16,
            "low_cpu_mem_usage": True,
        }
        if device is None:
            model_kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            **model_kwargs,
        )
        if device is not None:
            self.model.to(device)
        self.model.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)
        self._initialize_action_embeddings()
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _ensure_padding_token(tokenizer: Any) -> None:
        if tokenizer.pad_token_id is not None:
            return
        if tokenizer.eos_token_id is None or tokenizer.eos_token is None:
            raise ValueError("Feature extraction requires a padding or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
        if tokenizer.pad_token_id is None:
            raise RuntimeError("Failed to configure EOS as the padding token")

    def extract(self, task: str, prefix: Sequence[str]) -> NDArray[np.float64]:
        return self.extract_batch([task], [prefix], batch_size=1)[0]

    def routing_prefill_token_count(self, task: str) -> int:
        """Count the task prompt plus the initial action-routing token."""
        return len(self._input_ids(task, ()))

    def extend_registry(self, skills: Sequence[str]) -> ActionTokenRegistry:
        """Append action tokens while preserving every existing token ID."""

        previous = self.registry
        extended = previous.extend(list(skills))
        if extended is previous:
            return previous
        previous_vocab_size = len(self.tokenizer)
        special_tokens = list(
            dict.fromkeys(
                [
                    *self.tokenizer.additional_special_tokens,
                    *extended.additional_tokens,
                ]
            )
        )
        self.tokenizer.add_special_tokens(
            {"additional_special_tokens": special_tokens}
        )
        if len(self.tokenizer) <= previous_vocab_size:
            raise RuntimeError("Registry extension did not add tokenizer entries")
        self.model.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)
        self.registry = extended
        new_tokens = set(extended.tokens[len(previous.tokens) :])
        self._initialize_action_embeddings(only_tokens=new_tokens)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        return extended

    def extract_batch(
        self,
        tasks: Sequence[str],
        prefixes: Sequence[Sequence[str]],
        *,
        batch_size: int = 16,
        tool_contracts: Sequence[Sequence[dict[str, Any]]] | None = None,
    ) -> NDArray[np.float64]:
        if len(tasks) != len(prefixes):
            raise ValueError("Each task must have one action prefix")
        if tool_contracts is not None and len(tool_contracts) != len(tasks):
            raise ValueError("Each task must have one visible tool schema")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        sequences = [
            self._input_ids(
                task,
                prefix,
                None if tool_contracts is None else tool_contracts[index],
            )
            for index, (task, prefix) in enumerate(
                zip(tasks, prefixes, strict=True)
            )
        ]
        action_counts = [len(prefix) + 1 for prefix in prefixes]
        feature_batches: list[NDArray[np.float64]] = []
        for start in range(0, len(sequences), batch_size):
            encoded = self.tokenizer.pad(
                {"input_ids": sequences[start : start + batch_size]},
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)
            with self.torch.inference_mode():
                hidden_state = self._forward_feature_hidden_state(encoded)
            attention_mask = encoded["attention_mask"]
            final_indices = attention_mask.shape[1] - 1 - self.torch.argmax(
                attention_mask.flip(dims=(1,)), dim=1
            )
            batch_indices = self.torch.arange(
                hidden_state.shape[0], device=hidden_state.device
            )
            final_hidden = hidden_state[batch_indices, final_indices].float()
            if self.feature_pooling == "task_mean_last":
                positions = self.torch.arange(
                    hidden_state.shape[1], device=hidden_state.device
                )[None, :]
                batch_action_counts = self.torch.as_tensor(
                    action_counts[start : start + batch_size],
                    device=hidden_state.device,
                )
                action_starts = final_indices - batch_action_counts + 1
                task_mask = attention_mask.bool() & (
                    positions < action_starts[:, None]
                )
                task_count = task_mask.sum(dim=1, keepdim=True).clamp_min(1)
                task_hidden = (
                    hidden_state.float() * task_mask[:, :, None]
                ).sum(dim=1) / task_count
                pooled_hidden = self.torch.cat([task_hidden, final_hidden], dim=1)
            else:
                pooled_hidden = final_hidden
            hidden = pooled_hidden.cpu().numpy()
            norms = np.maximum(np.linalg.norm(hidden, axis=1, keepdims=True), 1e-12)
            feature_batches.append(
                np.concatenate(
                    [hidden / norms, np.ones((len(hidden), 1))], axis=1
                ).astype(np.float64)
            )
        if not feature_batches:
            pooling_multiplier = 2 if self.feature_pooling == "task_mean_last" else 1
            return np.empty(
                (0, int(self.model.config.hidden_size) * pooling_multiplier + 1),
                dtype=np.float64,
            )
        return np.concatenate(feature_batches, axis=0)

    def _forward_feature_hidden_state(self, encoded: Any) -> Any:
        if self.feature_layer == -1:
            outputs = self.model.get_decoder()(
                **encoded,
                use_cache=False,
                output_hidden_states=False,
            )
            return outputs.last_hidden_state

        outputs = self.model(
            **encoded,
            use_cache=False,
            output_hidden_states=True,
        )
        try:
            return outputs.hidden_states[self.feature_layer]
        except IndexError as error:
            raise ValueError(
                f"feature_layer {self.feature_layer} is outside the model depth"
            ) from error

    def _input_ids(
        self,
        task: str,
        prefix: Sequence[str],
        tool_contracts: Sequence[dict[str, Any]] | None = None,
    ) -> list[int]:
        messages = self._messages(task)
        add_generation_prompt = False
        if self.feature_prompt == "routing":
            add_generation_prompt = True
        action_tokens = [self.registry.start_token] + [
            self.registry.token_for_action(action) for action in prefix
        ]
        action_ids = self.tokenizer.convert_tokens_to_ids(action_tokens)
        visible_contracts = (
            self.tool_contracts if tool_contracts is None else list(tool_contracts)
        )
        if visible_contracts is not None:
            prompt_ids, _ = build_slotted_prompt_ids(
                self.tokenizer,
                messages,
                tools=visible_contracts,
            )
            return prompt_ids + action_ids
        prompt_ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
        )
        return prompt_ids + action_ids

    def shared_prefix_ids(self, task: str) -> tuple[list[int], list[int]]:
        if self.tool_contracts is None:
            raise ValueError("Shared slotted prefix requires tool contracts")
        return build_slotted_prompt_ids(
            self.tokenizer,
            self._messages(task),
            tools=self.tool_contracts,
        )

    def _messages(self, task: str) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = [{"role": "user", "content": task}]
        if self.feature_prompt == "routing":
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": (
                        "You select the next required tool in a minimal executable "
                        "tool pipeline. Predict one tool at a time."
                    ),
                },
            )
        return messages

    def generate(
        self,
        task: str,
        head: AnalyticActionHead,
        max_actions: int = 12,
        output_actions: Sequence[str] | None = None,
        allowed_indices: tuple[int, ...] | None = None,
    ) -> list[str]:
        allowed = [allowed_indices] if allowed_indices is not None else None
        return self.generate_batch(
            [task],
            head,
            max_actions=max_actions,
            output_actions=output_actions,
            allowed_indices=allowed,
            batch_size=1,
        )[0]

    def generate_with_diagnostics(
        self,
        task: str,
        head: AnalyticActionHead,
        max_actions: int = 12,
        output_actions: Sequence[str] | None = None,
        allowed_indices: tuple[int, ...] | None = None,
    ) -> dict[str, Any]:
        """Generate greedily and expose ridge-head uncertainty diagnostics."""

        actions = tuple(output_actions or self.registry.actions)
        if len(actions) != head.weights.shape[1]:
            raise ValueError("Output action labels do not match the action head")
        allowed = np.asarray(
            allowed_indices if allowed_indices is not None else range(len(actions)),
            dtype=np.int64,
        )
        if allowed.size < 2:
            raise ValueError("Diagnostics require at least two allowed outputs")

        pipeline: list[str] = []
        steps: list[dict[str, Any]] = []
        for _ in range(max_actions):
            feature = self.extract(task, pipeline)
            scores = head.scores(feature[None, :])[0]
            ranked = allowed[np.argsort(-scores[allowed], kind="stable")]
            selected_index = int(ranked[0])
            runner_up_index = int(ranked[1])
            margin = float(scores[selected_index] - scores[runner_up_index])
            leverage = float(head.leverage(feature[None, :])[0])
            standardized_margin = margin / np.sqrt(max(leverage, 1e-12))
            selected_action = actions[selected_index]
            steps.append(
                {
                    "prefix": list(pipeline),
                    "selected_action": selected_action,
                    "runner_up_action": actions[runner_up_index],
                    "margin": margin,
                    "leverage": leverage,
                    "standardized_margin": float(standardized_margin),
                }
            )
            if selected_action == self.registry.end_action:
                break
            pipeline.append(selected_action)

        standardized_margins = [step["standardized_margin"] for step in steps]
        return {
            "pipeline": pipeline,
            "steps": steps,
            "min_standardized_margin": min(standardized_margins),
            "mean_standardized_margin": float(np.mean(standardized_margins)),
        }

    def generate_cached(
        self,
        task: str,
        head: AnalyticActionHead,
        max_actions: int = 12,
        output_actions: Sequence[str] | None = None,
        allowed_indices: tuple[int, ...] | None = None,
    ) -> list[str]:
        """Generate a pipeline with one task prefill and cached action steps."""

        actions = tuple(output_actions or self.registry.actions)
        if len(actions) != head.weights.shape[1]:
            raise ValueError("Output action labels do not match the action head")
        allowed = tuple(
            allowed_indices
            if allowed_indices is not None
            else range(len(actions))
        )
        if not allowed:
            raise ValueError("At least one output must be allowed")

        input_ids = self.torch.tensor(
            [self._input_ids(task, ())],
            dtype=self.torch.long,
            device=self.model.device,
        )
        with self.torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                use_cache=True,
                output_hidden_states=True,
            )
        pipeline: list[str] = []
        for _ in range(max_actions):
            feature = self._feature_from_final_hidden(outputs.hidden_states)[None, :]
            scores = head.scores(feature)[0]
            selected = allowed[int(np.argmax(scores[list(allowed)]))]
            action = actions[selected]
            if action == self.registry.end_action:
                break
            pipeline.append(action)
            action_id = self.tokenizer.convert_tokens_to_ids(
                self.registry.token_for_action(action)
            )
            next_token = self.torch.tensor(
                [[action_id]], dtype=self.torch.long, device=self.model.device
            )
            with self.torch.inference_mode():
                outputs = self.model(
                    input_ids=next_token,
                    past_key_values=outputs.past_key_values,
                    use_cache=True,
                    output_hidden_states=True,
                )
        return pipeline

    def generate_batch(
        self,
        tasks: Sequence[str],
        head: AnalyticActionHead,
        max_actions: int = 12,
        output_actions: Sequence[str] | None = None,
        allowed_indices: Sequence[tuple[int, ...]] | None = None,
        batch_size: int = 16,
    ) -> list[list[str]]:
        actions = tuple(output_actions or self.registry.actions)
        if len(actions) != head.weights.shape[1]:
            raise ValueError("Output action labels do not match the action head")
        if allowed_indices is not None and len(allowed_indices) != len(tasks):
            raise ValueError("Each task must have one allowed-action mask")
        prefixes: list[list[str]] = [[] for _ in tasks]
        ended = [False] * len(tasks)
        for _ in range(max_actions):
            active = [index for index, is_ended in enumerate(ended) if not is_ended]
            if not active:
                break
            features = self.extract_batch(
                [tasks[index] for index in active],
                [prefixes[index] for index in active],
                batch_size=batch_size,
            )
            scores = head.scores(features)
            for row_index, task_index in enumerate(active):
                allowed = (
                    allowed_indices[task_index]
                    if allowed_indices is not None
                    else tuple(range(len(actions)))
                )
                if not allowed:
                    raise ValueError("At least one output must be allowed")
                selected = allowed[int(np.argmax(scores[row_index, allowed]))]
                action = actions[selected]
                if action == self.registry.end_action:
                    ended[task_index] = True
                else:
                    prefixes[task_index].append(action)
        return prefixes

    def sample_batch(
        self,
        tasks: Sequence[str],
        head: AnalyticActionHead,
        *,
        temperature: float,
        seed: int,
        max_actions: int = 12,
        output_actions: Sequence[str] | None = None,
        allowed_indices: Sequence[tuple[int, ...]] | None = None,
        forced_first_action_indices: Sequence[int | None] | None = None,
        batch_size: int = 16,
        policy_transform: str = "standardized_softmax",
        record_features: bool = False,
    ) -> list[dict[str, Any]]:
        """Sample action-token pipelines and retain policy log probabilities."""

        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if policy_transform not in {"standardized_softmax", "raw_softmax"}:
            raise ValueError("Unknown policy_transform")
        actions = tuple(output_actions or self.registry.actions)
        if len(actions) != head.weights.shape[1]:
            raise ValueError("Output action labels do not match the action head")
        if allowed_indices is not None and len(allowed_indices) != len(tasks):
            raise ValueError("Each task must have one allowed-action mask")
        if forced_first_action_indices is not None and len(
            forced_first_action_indices
        ) != len(tasks):
            raise ValueError("Each task must have one optional forced first action")
        rng = np.random.default_rng(seed)
        prefixes: list[list[str]] = [[] for _ in tasks]
        steps: list[list[dict[str, Any]]] = [[] for _ in tasks]
        ended = [False] * len(tasks)
        for _ in range(max_actions):
            active = [index for index, is_ended in enumerate(ended) if not is_ended]
            if not active:
                break
            features = self.extract_batch(
                [tasks[index] for index in active],
                [prefixes[index] for index in active],
                batch_size=batch_size,
            )
            scores = head.scores(features)
            for row_index, task_index in enumerate(active):
                allowed = np.asarray(
                    allowed_indices[task_index]
                    if allowed_indices is not None
                    else range(len(actions)),
                    dtype=np.int64,
                )
                if allowed.size == 0:
                    raise ValueError("At least one output must be allowed")
                if policy_transform == "standardized_softmax":
                    probabilities = normalized_action_probabilities(
                        scores[row_index, allowed], temperature
                    )
                else:
                    probabilities = raw_action_probabilities(
                        scores[row_index, allowed], temperature
                    )
                forced = (
                    forced_first_action_indices[task_index]
                    if forced_first_action_indices is not None
                    and not steps[task_index]
                    else None
                )
                if forced is None:
                    position = int(rng.choice(len(allowed), p=probabilities))
                else:
                    matches = np.flatnonzero(allowed == int(forced))
                    if len(matches) != 1:
                        raise ValueError("Forced first action is outside the legal mask")
                    position = int(matches[0])
                selected = int(allowed[position])
                action = actions[selected]
                step = {
                    "prefix": list(prefixes[task_index]),
                    "action": action,
                    "action_index": selected,
                    "log_probability": float(np.log(probabilities[position])),
                    "proposal_log_probability": (
                        0.0
                        if forced is not None
                        else float(np.log(probabilities[position]))
                    ),
                    "forced_by_proposal": forced is not None,
                    "entropy": float(
                        -np.sum(probabilities * np.log(probabilities + 1e-12))
                    ),
                }
                if record_features:
                    step["feature"] = features[row_index].copy()
                steps[task_index].append(step)
                if action == self.registry.end_action:
                    ended[task_index] = True
                else:
                    prefixes[task_index].append(action)
        return [
            {"pipeline": pipeline, "steps": trace, "terminated": is_ended}
            for pipeline, trace, is_ended in zip(prefixes, steps, ended, strict=True)
        ]

    def beam_generate(
        self,
        task: str,
        head: AnalyticActionHead,
        beam_size: int = 5,
        max_actions: int = 12,
        output_actions: Sequence[str] | None = None,
        allowed_indices: tuple[int, ...] | None = None,
    ) -> list[list[str]]:
        if beam_size <= 0:
            raise ValueError("beam_size must be positive")
        actions = tuple(output_actions or self.registry.actions)
        if len(actions) != head.weights.shape[1]:
            raise ValueError("Output action labels do not match the action head")
        allowed = np.asarray(
            allowed_indices if allowed_indices is not None else range(len(actions)),
            dtype=np.int64,
        )
        beams: list[tuple[float, tuple[str, ...], bool]] = [(0.0, (), False)]
        for _ in range(max_actions):
            candidates: dict[tuple[tuple[str, ...], bool], float] = {}
            for beam_score, prefix, ended in beams:
                if ended:
                    candidates[(prefix, True)] = max(
                        beam_score,
                        candidates.get((prefix, True), -np.inf),
                    )
                    continue
                feature = self.extract(task, prefix)[None, :]
                scores = head.scores(feature)[0, allowed]
                shifted = scores - np.max(scores)
                log_probs = shifted - np.log(np.exp(shifted).sum())
                top_positions = np.argsort(-log_probs, kind="stable")[:beam_size]
                for position in top_positions:
                    action = actions[int(allowed[position])]
                    next_ended = action == self.registry.end_action
                    next_prefix = prefix if next_ended else prefix + (action,)
                    key = (next_prefix, next_ended)
                    score = beam_score + float(log_probs[position])
                    candidates[key] = max(score, candidates.get(key, -np.inf))
            beams = sorted(
                (
                    (score, prefix, ended)
                    for (prefix, ended), score in candidates.items()
                ),
                key=lambda item: item[0],
                reverse=True,
            )[:beam_size]
            if all(ended for _, _, ended in beams):
                break
        return [list(prefix) for _, prefix, _ in beams]

    def action_prior_weights(self, scale: float = 1.0) -> NDArray[np.float64]:
        """Build a cosine-similarity output prior from action-token embeddings."""

        if scale < 0:
            raise ValueError("Semantic prior scale must be non-negative")
        token_ids = [
            self.tokenizer.convert_tokens_to_ids(
                self.registry.token_for_action(action)
            )
            for action in self.registry.actions
        ]
        embeddings = (
            self.model.get_input_embeddings()
            .weight[token_ids]
            .detach()
            .float()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        norms = np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
        normalized = embeddings / norms
        multiplier = 2 if self.feature_pooling == "task_mean_last" else 1
        prior = np.zeros(
            (normalized.shape[1] * multiplier + 1, normalized.shape[0]),
            dtype=np.float64,
        )
        if multiplier == 1:
            prior[:-1] = normalized.T * scale
        else:
            branch_scale = scale / multiplier
            prior[: normalized.shape[1]] = normalized.T * branch_scale
            prior[normalized.shape[1] : -1] = normalized.T * branch_scale
        return prior

    def _initialize_action_embeddings(
        self,
        only_tokens: set[str] | None = None,
    ) -> None:
        embeddings = self.model.get_input_embeddings().weight
        descriptors: dict[str, str] = {
            self.registry.start_token: "action plan",
            self.registry.end_token: "end pipeline",
        }
        descriptors.update(
            {
                token: skill.replace("_", " ")
                for skill, token in zip(
                    self.registry.skills,
                    self.registry.tokens,
                    strict=True,
                )
            }
        )
        with self.torch.no_grad():
            for token, description in descriptors.items():
                if only_tokens is not None and token not in only_tokens:
                    continue
                token_id = self.tokenizer.convert_tokens_to_ids(token)
                description_ids = self.tokenizer.encode(
                    description,
                    add_special_tokens=False,
                )
                source = embeddings[
                    self.torch.tensor(description_ids, device=embeddings.device)
                ]
                embeddings[token_id].copy_(source.mean(dim=0))

    def _feature_from_final_hidden(
        self, hidden_states: Sequence[Any]
    ) -> NDArray[np.float64]:
        try:
            hidden = hidden_states[self.feature_layer][:, -1].float().cpu().numpy()[0]
        except IndexError as error:
            raise ValueError(
                f"feature_layer {self.feature_layer} is outside the model depth"
            ) from error
        norm = max(float(np.linalg.norm(hidden)), 1e-12)
        return np.concatenate([hidden / norm, np.ones(1)]).astype(np.float64)


def normalized_action_probabilities(
    scores: NDArray[np.floating], temperature: float
) -> NDArray[np.float64]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if scores.ndim != 1 or len(scores) == 0:
        raise ValueError("scores must be a non-empty vector")
    scale = max(float(np.std(scores)), 1e-8)
    logits = (scores - float(np.mean(scores))) / (scale * temperature)
    logits -= float(np.max(logits))
    probabilities = np.exp(logits)
    return (probabilities / probabilities.sum()).astype(np.float64)


def raw_action_probabilities(
    scores: NDArray[np.floating], temperature: float
) -> NDArray[np.float64]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if scores.ndim != 1 or len(scores) == 0:
        raise ValueError("scores must be a non-empty vector")
    logits = np.asarray(scores, dtype=np.float64) / temperature
    logits -= float(np.max(logits))
    probabilities = np.exp(logits)
    return probabilities / probabilities.sum()
