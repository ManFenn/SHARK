from __future__ import annotations

from typing import Sequence


GUIDANCE_SLOT = "<|action_guidance_slot|>"


def split_at_slot(input_ids: Sequence[int], slot_id: int) -> tuple[list[int], list[int]]:
    positions = [index for index, token_id in enumerate(input_ids) if token_id == slot_id]
    if len(positions) != 1:
        raise ValueError(f"Expected one guidance slot, found {len(positions)}")
    position = positions[0]
    return list(input_ids[:position]), list(input_ids[position + 1 :])


def build_slotted_prompt_ids(
    tokenizer: object,
    messages: list[dict[str, str]],
    tools: list[dict[str, object]] | None = None,
) -> tuple[list[int], list[int]]:
    tokenizer.add_special_tokens({"additional_special_tokens": [GUIDANCE_SLOT]})
    slotted = [dict(message) for message in messages]
    for message in reversed(slotted):
        if message["role"] == "user":
            message["content"] = message["content"].rstrip() + "\n\n" + GUIDANCE_SLOT
            break
    else:
        raise ValueError("No user message found for guidance slot")
    template_kwargs: dict[str, object] = {
        "tokenize": True,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }
    if tools:
        template_kwargs["tools"] = tools
    input_ids = tokenizer.apply_chat_template(slotted, **template_kwargs)
    slot_id = tokenizer.convert_tokens_to_ids(GUIDANCE_SLOT)
    return split_at_slot(input_ids, slot_id)
