import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cag.model.action_tokens import ActionTokenRegistry


class ActionTokenRegistryTest(unittest.TestCase):
    def test_registry_assigns_one_stable_token_per_skill(self) -> None:
        registry = ActionTokenRegistry.from_skills(
            ["search_contacts", "add_reminder", "search_contacts", "end_conversation"]
        )
        self.assertEqual(registry.skills, ("add_reminder", "search_contacts"))
        self.assertEqual(len(registry.tokens), 2)
        self.assertEqual(registry.actions[-1], "<END_PIPELINE>")
        self.assertNotEqual(
            registry.token_for_action("add_reminder"),
            registry.token_for_action("search_contacts"),
        )

    def test_registry_round_trip_preserves_mapping(self) -> None:
        registry = ActionTokenRegistry.from_skills(["a", "b"])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "registry.json"
            registry.save(path)
            loaded = ActionTokenRegistry.load(path)
        self.assertEqual(loaded, registry)

    def test_extend_preserves_existing_action_tokens(self) -> None:
        registry = ActionTokenRegistry.from_skills(["beta", "delta"])
        original_tokens = {
            skill: registry.token_for_action(skill) for skill in registry.skills
        }

        extended = registry.extend(["alpha", "delta", "charlie"])

        self.assertEqual(extended.skills, ("beta", "delta", "alpha", "charlie"))
        self.assertEqual(
            {skill: extended.token_for_action(skill) for skill in registry.skills},
            original_tokens,
        )
        self.assertEqual(extended.token_for_action("alpha"), "<|action_0002|>")
        self.assertIs(extended.extend(["beta"]), extended)

    def test_active_indices_keep_end_and_reject_unknown_skills(self) -> None:
        registry = ActionTokenRegistry.from_skills(["search", "update"])

        active = registry.active_action_indices({"update"})

        self.assertEqual(
            tuple(registry.actions[index] for index in active),
            ("update", "<END_PIPELINE>"),
        )
        with self.assertRaisesRegex(KeyError, "missing"):
            registry.active_action_indices({"missing"})


if __name__ == "__main__":
    unittest.main()
