"""Required-call prompting changes scaffold before token attribution."""

import pytest
from transformers import AutoTokenizer

from renderers import create_renderer
from renderers.configs import (
    Qwen35RendererConfig,
    Qwen36RendererConfig,
    Qwen38RendererConfig,
)


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(
        "Qwen/Qwen3.6-27B",
    )


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "done",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]
MESSAGES = [
    {"role": "system", "content": "Control the robot."},
    {"role": "user", "content": "Finish."},
]


@pytest.mark.parametrize(
    "config_cls", [Qwen35RendererConfig, Qwen36RendererConfig, Qwen38RendererConfig]
)
def test_required_instruction_and_default_compatibility(tokenizer, config_cls):
    default = create_renderer(tokenizer, config_cls())
    explicit_default = create_renderer(tokenizer, config_cls(require_tool_call=False))
    required = create_renderer(
        tokenizer, config_cls(require_tool_call=True, thinking_retention="all")
    )
    baseline = default.render(MESSAGES, tools=TOOLS, add_generation_prompt=True)
    assert baseline == explicit_default.render(
        MESSAGES, tools=TOOLS, add_generation_prompt=True
    )
    assert "If you choose to call a function" in tokenizer.decode(baseline.token_ids)
    prompt = required.render(MESSAGES, tools=TOOLS, add_generation_prompt=True)
    text = tokenizer.decode(prompt.token_ids)
    assert "You MUST call a function in every response." in text
    assert "If you choose" not in text
    assert "answer the question like normal" not in text
    assert "optional reasoning" in text
    assert "<function=example_function_name>" in text
    assert (
        len(prompt.token_ids)
        == len(prompt.is_content)
        == len(prompt.sampled_mask)
        == len(prompt.message_indices)
    )
    body = tokenizer.decode(
        [
            token
            for token, content in zip(prompt.token_ids, prompt.is_content)
            if content
        ]
    )
    assert "Control the robot." in body
    assert "You MUST" not in body
    assert required.render(MESSAGES).token_ids == default.render(MESSAGES).token_ids

    assistant = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Act now.",
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {"name": "done", "arguments": {}},
            }
        ],
    }
    completed = required.render(MESSAGES + [assistant], tools=TOOLS).token_ids
    assert completed[: len(prompt.token_ids)] == prompt.token_ids
    completion = completed[len(prompt.token_ids) :]
    # A sampled completion ends at im_end, before the template's newline.
    completion = completion[
        : completion.index(tokenizer.convert_tokens_to_ids("<|im_end|>")) + 1
    ]
    new = [{"role": "tool", "tool_call_id": "call_0", "content": "Not yet complete."}]
    bridged = required.bridge_to_next_turn(
        prompt.token_ids, completion, new, tools=TOOLS
    )
    assert bridged is not None
    assert (
        bridged.token_ids[: len(prompt.token_ids) + len(completion)]
        == prompt.token_ids + completion
    )
    assert (
        bridged.token_ids
        == required.render(
            MESSAGES + [assistant] + new, tools=TOOLS, add_generation_prompt=True
        ).token_ids
    )
