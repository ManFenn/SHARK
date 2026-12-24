import json

import pytest

from sample_toolhop_teacher_pipelines import (
    load_prompt_messages,
    main,
    render_prompt_messages,
)


def test_toolhop_has_no_default_prompt(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", [
        "sample_toolhop_teacher_pipelines",
        "--guidance-data", "unused.jsonl", "--output", "unused.json",
        "--model", "unused", "--round-index", "1",
    ])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "--prompt-file" in capsys.readouterr().err


def test_toolhop_binds_only_fields_in_external_messages(tmp_path):
    prompt = tmp_path / "opaque-message-fixture.json"
    prompt.write_text(json.dumps([
        {"role": "system", "content": "sentinel"},
        {"role": "user", "content": "{{task}}|{{available_tools}}|{{parser_error}}"},
    ]))
    messages = load_prompt_messages(prompt)
    rendered = render_prompt_messages(
        messages,
        {"task_text": "literal {{parser_error}}"},
        {"lookup": {"name": "lookup"}},
        {"error": "invalid"},
    )
    assert rendered == [
        {"role": "system", "content": "sentinel"},
        {"role": "user", "content": 'literal {{parser_error}}|[{"name": "lookup"}]|invalid'},
    ]
    with pytest.raises(ValueError, match="placeholders|must include"):
        prompt.write_text(json.dumps([{"role": "user", "content": "{{task}}"}]))
        load_prompt_messages(prompt)
