import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from cag.model.action_tokens import ActionTokenRegistry
from cag.model.qwen_action_features import (
    FrozenQwenActionFeatures,
    normalized_action_probabilities,
    raw_action_probabilities,
)


class _FakeTokenizer:
    def __init__(self, tokens: tuple[str, ...]) -> None:
        self.vocab = {token: index for index, token in enumerate(tokens)}
        self.additional_special_tokens = list(tokens)

    def __len__(self) -> int:
        return len(self.vocab)

    def add_special_tokens(self, payload: dict[str, list[str]]) -> None:
        self.additional_special_tokens = payload["additional_special_tokens"]
        for token in self.additional_special_tokens:
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)

    def convert_tokens_to_ids(self, token: str | list[str]) -> int | list[int]:
        if isinstance(token, list):
            return [self.vocab[value] for value in token]
        return self.vocab[token]


class _FakeParameter:
    def __init__(self) -> None:
        self.requires_grad = True

    def requires_grad_(self, value: bool) -> None:
        self.requires_grad = value


class _FakeModel:
    def __init__(self) -> None:
        self.resized_to = None
        self.parameter = _FakeParameter()

    def resize_token_embeddings(self, size: int, mean_resizing: bool) -> None:
        self.resized_to = (size, mean_resizing)

    def parameters(self) -> list[_FakeParameter]:
        return [self.parameter]


class QwenActionFeaturesTest(unittest.TestCase):
    def test_uses_eos_as_padding_when_tokenizer_has_no_pad_token(self) -> None:
        class FakeTokenizer:
            eos_token = "<eos>"
            eos_token_id = 7

            def __init__(self) -> None:
                self.pad_token = None

            @property
            def pad_token_id(self) -> int | None:
                return self.eos_token_id if self.pad_token == self.eos_token else None

        tokenizer = FakeTokenizer()

        FrozenQwenActionFeatures._ensure_padding_token(tokenizer)

        self.assertEqual(tokenizer.pad_token, tokenizer.eos_token)
        self.assertEqual(tokenizer.pad_token_id, tokenizer.eos_token_id)

    def test_final_layer_features_bypass_lm_head_and_hidden_state_stack(self) -> None:
        calls = []
        expected = object()

        def decoder(**kwargs: object) -> SimpleNamespace:
            calls.append(kwargs)
            return SimpleNamespace(last_hidden_state=expected)

        class FakeModel:
            @staticmethod
            def get_decoder() -> object:
                return decoder

            @staticmethod
            def __call__(**_kwargs: object) -> None:
                raise AssertionError("The causal LM head should not run")

        extractor = FrozenQwenActionFeatures.__new__(FrozenQwenActionFeatures)
        extractor.feature_layer = -1
        extractor.model = FakeModel()

        actual = extractor._forward_feature_hidden_state({"input_ids": [1, 2]})

        self.assertIs(actual, expected)
        self.assertEqual(calls[0]["input_ids"], [1, 2])
        self.assertFalse(calls[0]["use_cache"])
        self.assertFalse(calls[0]["output_hidden_states"])

    def test_extend_registry_preserves_ids_and_initializes_new_tokens(self) -> None:
        registry = ActionTokenRegistry.from_skills(["inspect", "restart_v1"])
        extractor = FrozenQwenActionFeatures.__new__(FrozenQwenActionFeatures)
        extractor.registry = registry
        extractor.tokenizer = _FakeTokenizer(registry.additional_tokens)
        extractor.model = _FakeModel()
        initialized = []
        extractor._initialize_action_embeddings = (
            lambda only_tokens=None: initialized.append(only_tokens)
        )
        old_ids = {
            token: extractor.tokenizer.convert_tokens_to_ids(token)
            for token in registry.additional_tokens
        }

        extended = extractor.extend_registry(["restart_v2"])

        self.assertEqual(
            {
                token: extractor.tokenizer.convert_tokens_to_ids(token)
                for token in registry.additional_tokens
            },
            old_ids,
        )
        self.assertEqual(
            initialized,
            [{extended.token_for_action("restart_v2")}],
        )
        self.assertEqual(extractor.model.resized_to, (len(extractor.tokenizer), False))
        self.assertFalse(extractor.model.parameter.requires_grad)

    def test_input_ids_accepts_per_example_visible_schema(self) -> None:
        registry = ActionTokenRegistry.from_skills(["inspect"])
        extractor = FrozenQwenActionFeatures.__new__(FrozenQwenActionFeatures)
        extractor.registry = registry
        extractor.feature_prompt = "raw"
        extractor.tool_contracts = []
        extractor.tokenizer = _FakeTokenizer(registry.additional_tokens)
        extractor.tokenizer.apply_chat_template = lambda *args, **kwargs: [99]
        contract = {"name": "inspect", "description": "Inspect state"}

        with patch(
            "cag.model.qwen_action_features.build_slotted_prompt_ids",
            return_value=([1, 2], [3]),
        ) as build_prompt:
            input_ids = extractor._input_ids("check it", (), [contract])

        self.assertEqual(
            input_ids,
            [1, 2, registry.additional_tokens.index(registry.start_token)],
        )
        self.assertEqual(build_prompt.call_args.kwargs["tools"], [contract])

    def test_extract_batch_rejects_schema_count_mismatch(self) -> None:
        extractor = FrozenQwenActionFeatures.__new__(FrozenQwenActionFeatures)

        with self.assertRaisesRegex(ValueError, "visible tool schema"):
            extractor.extract_batch(["one"], [()], tool_contracts=[])

    def test_normalized_action_probabilities_are_scale_invariant(self) -> None:
        first = normalized_action_probabilities(np.asarray([1.0, 2.0, 3.0]), 0.7)
        second = normalized_action_probabilities(
            np.asarray([10.0, 20.0, 30.0]), 0.7
        )

        np.testing.assert_allclose(first, second)
        self.assertAlmostEqual(float(first.sum()), 1.0)
        self.assertGreater(first[2], first[1])

    def test_raw_action_probabilities_preserve_logit_scale(self) -> None:
        first = raw_action_probabilities(np.asarray([0.0, 1.0]), 1.0)
        second = raw_action_probabilities(np.asarray([0.0, 0.1]), 1.0)

        self.assertGreater(first[1], second[1])

    def test_sample_batch_forces_only_the_first_action_and_keeps_target_log_prob(self) -> None:
        registry = ActionTokenRegistry.from_skills(["inspect", "repair"])
        extractor = FrozenQwenActionFeatures.__new__(FrozenQwenActionFeatures)
        extractor.registry = registry
        extractor.extract_batch = lambda tasks, prefixes, batch_size: np.zeros(
            (len(tasks), 2), dtype=np.float64
        )

        class FakeHead:
            weights = np.zeros((2, len(registry.actions)), dtype=np.float64)

            @staticmethod
            def scores(features: np.ndarray) -> np.ndarray:
                logits = np.asarray([[3.0, 1.0, -2.0]], dtype=np.float64)
                return np.repeat(logits, len(features), axis=0)

        repair_index = registry.actions.index("repair")
        trace = extractor.sample_batch(
            ["fix it"],
            FakeHead(),
            temperature=1.0,
            seed=7,
            max_actions=1,
            forced_first_action_indices=[repair_index],
            policy_transform="raw_softmax",
        )[0]["steps"][0]

        expected = raw_action_probabilities(np.asarray([3.0, 1.0, -2.0]), 1.0)
        self.assertEqual(trace["action_index"], repair_index)
        self.assertTrue(trace["forced_by_proposal"])
        self.assertEqual(trace["proposal_log_probability"], 0.0)
        self.assertAlmostEqual(trace["log_probability"], np.log(expected[repair_index]))

    def test_sample_batch_rejects_forced_action_outside_legal_mask(self) -> None:
        registry = ActionTokenRegistry.from_skills(["inspect", "repair"])
        extractor = FrozenQwenActionFeatures.__new__(FrozenQwenActionFeatures)
        extractor.registry = registry
        extractor.extract_batch = lambda tasks, prefixes, batch_size: np.zeros(
            (len(tasks), 1), dtype=np.float64
        )

        class FakeHead:
            weights = np.zeros((1, len(registry.actions)), dtype=np.float64)

            @staticmethod
            def scores(features: np.ndarray) -> np.ndarray:
                return np.zeros((len(features), len(registry.actions)))

        with self.assertRaisesRegex(ValueError, "outside the legal mask"):
            extractor.sample_batch(
                ["fix it"],
                FakeHead(),
                temperature=1.0,
                seed=7,
                max_actions=1,
                allowed_indices=[(registry.actions.index("inspect"),)],
                forced_first_action_indices=[registry.actions.index("repair")],
            )

    def test_sample_batch_can_record_exact_policy_features(self) -> None:
        registry = ActionTokenRegistry.from_skills(["inspect"])
        extractor = FrozenQwenActionFeatures.__new__(FrozenQwenActionFeatures)
        extractor.registry = registry
        expected = np.asarray([[0.25, -0.5]], dtype=np.float64)
        extractor.extract_batch = lambda tasks, prefixes, batch_size: expected.copy()

        class FakeHead:
            weights = np.zeros((2, len(registry.actions)), dtype=np.float64)

            @staticmethod
            def scores(features: np.ndarray) -> np.ndarray:
                return np.zeros((len(features), len(registry.actions)))

        step = extractor.sample_batch(
            ["inspect it"],
            FakeHead(),
            temperature=1.0,
            seed=7,
            max_actions=1,
            record_features=True,
        )[0]["steps"][0]

        np.testing.assert_array_equal(step["feature"], expected[0])


if __name__ == "__main__":
    unittest.main()
