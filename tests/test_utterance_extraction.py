"""対話単位の互換性と発話単位の抽出をオフラインで検証する。"""

import hashlib
import json
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from experiments import run_evaluation, run_extraction
from llm_preference_extraction import extractors
from llm_preference_extraction.evaluation import semantic_similarity

PREF = {"combined_axis": "liking__aesthetic_sensory", "entity": "hot pot"}
SUCCESS = {"chain_of_thought": "ok", "preferences": [PREF]}
CONTEXT = [
    {"role": "user", "content": "I went to a hot pot place yesterday."},
    {"role": "assistant", "content": "How was it?"},
]
TARGET = "I loved it!"
WITHOUT_CONTEXT = """Extract preference from the TARGET utterance only.

TARGET utterance:
User: I loved it!"""
WITH_CONTEXT = """Extract preference from the TARGET utterance only.
The CONTEXT is the earlier part of the dialogue. Use it only to understand what words such as "it" or "that" in the TARGET utterance refer to. Do not extract preferences from the CONTEXT.

CONTEXT:
User: I went to a hot pot place yesterday.
System: How was it?

TARGET utterance:
User: I loved it!"""


def fake_client(*responses):
    client = Mock()
    client.chat.completions.create.side_effect = [
        response if isinstance(response, Exception) else SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(response)))]
        )
        for response in responses
    ]
    return client


def expected_request(model, prompt, message, schema):
    request = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": message},
        ],
        "response_format": {"type": "json_schema", "json_schema": schema},
    }
    if model in ("gpt-4o", "gpt-4o-mini"):
        request["temperature"] = 0
    return request


def test_prompt_and_schema():
    # v0.3.0 の値。見本などを意図して変更するときはこの値も更新する。
    prompt = extractors.build_extraction_prompt()
    schema = (extractors.PROMPTS_DIR / "schema_template_cot.json").read_text(encoding="utf-8")
    assert hashlib.sha256(prompt.encode()).hexdigest() == (
        "40a8036a9aa0081e3dc7c60638e32cc071c73b20ce352ba7c7855ec9068336a1"
    )
    assert hashlib.sha256(schema.encode()).hexdigest() == (
        "913dd8f4495ebdc91caead6549c05d1f4c1241fd238f9c889bd0e02e91dd56e0"
    )


@pytest.mark.parametrize("model", ["gpt-4o", "gpt-5"])
def test_dialogue_request(model):
    client = fake_client(SUCCESS)
    schema = {"name": "test"}
    assert extractors.extract_preferences(client, model, "User: hi", 3, "system", schema) == SUCCESS
    client.chat.completions.create.assert_called_once_with(**expected_request(
        model, "system", "Extract preference from this dialogue.\n\nUser: hi", schema
    ))


@pytest.mark.parametrize("extract", [
    extractors.extract_preferences, extractors.extract_preferences_from_utterance,
])
def test_failure(extract, capsys):
    client = fake_client(RuntimeError("failed"))
    assert extract(client, "gpt-4o", TARGET, 3, "system", {}) == {
        "chain_of_thought": "", "dialogue_id": 3, "user_id": "user",
        "preferences": [], "error": "failed",
    }
    assert capsys.readouterr().out == "Error extracting preferences for dialogue_id 3: failed\n"


def test_utterance_request():
    client = fake_client(SUCCESS)
    schema = {"name": "test"}
    assert extractors.extract_preferences_from_utterance(
        client, "gpt-4o", TARGET, 3, "system", schema, CONTEXT
    ) == SUCCESS
    client.chat.completions.create.assert_called_once_with(**expected_request(
        "gpt-4o", "system", WITH_CONTEXT, schema
    ))


def test_context_window():
    build = extractors.build_utterance_message
    history = [{"role": "user", "content": "old"}] + CONTEXT * 2
    assert build(TARGET) == build(TARGET, history, 0) == WITHOUT_CONTEXT
    assert build(TARGET, history, 2) == build(TARGET, CONTEXT, 10) == WITH_CONTEXT
    assert build(TARGET, history) == WITH_CONTEXT.replace(
        "CONTEXT:\n", "CONTEXT:\nUser: I went to a hot pot place yesterday.\nSystem: How was it?\n"
    )


def test_per_utterance():
    history = extractors.parse_dialogue_text(
        "User: first\nSystem: reply\nUser: second\nUser: third\nUser: fourth"
    )
    client = fake_client(SUCCESS, RuntimeError("failed"), {"preferences": []}, SUCCESS)
    result = extractors.extract_preferences_per_utterance(client, "model", history, 3, "system", {})
    assert result == {
        "dialogue_id": 3, "user_id": "user",
        "preferences": [{**PREF, "utterance_index": i} for i in (0, 4)],
        "utterances": [
            {"utterance_index": 0, "utterance": "first", "chain_of_thought": "ok"},
            {"utterance_index": 2, "utterance": "second", "chain_of_thought": "", "error": "failed"},
            {"utterance_index": 3, "utterance": "third", "chain_of_thought": ""},
            {"utterance_index": 4, "utterance": "fourth", "chain_of_thought": "ok"},
        ],
        "failed_utterances": [2],
    }
    assert client.chat.completions.create.call_count == 4


@pytest.mark.parametrize("response", [None, [], "invalid", {}, {"preferences": None},
                                      {"preferences": {}}, {"preferences": [PREF, None]}])
def test_invalid_response_preserves_other_utterances(response):
    history = extractors.parse_dialogue_text("User: first\nSystem: reply\nUser: second\nUser: third")
    client = fake_client(SUCCESS, response, SUCCESS)
    result = extractors.extract_preferences_per_utterance(client, "model", history, 3, "system", {})
    assert "error" not in result
    assert result["failed_utterances"] == [2]
    failed = result["utterances"][1]
    assert failed["utterance_index"] == 2
    assert failed["utterance"] == "second"
    assert isinstance(failed["error"], str) and failed["error"]
    assert result["preferences"] == [{**PREF, "utterance_index": i} for i in (0, 3)]


@pytest.mark.parametrize("options, expected", [
    ({}, """Extract preference from the TARGET utterance only.
The CONTEXT is the earlier part of the dialogue. Use it only to understand what words such as "it" or "that" in the TARGET utterance refer to. Do not extract preferences from the CONTEXT.

CONTEXT:
User: turn-2
System: turn-3
User: turn-4
System: turn-5

TARGET utterance:
User: turn-6"""),
    ({"context_size": 2}, """Extract preference from the TARGET utterance only.
The CONTEXT is the earlier part of the dialogue. Use it only to understand what words such as "it" or "that" in the TARGET utterance refer to. Do not extract preferences from the CONTEXT.

CONTEXT:
User: turn-4
System: turn-5

TARGET utterance:
User: turn-6"""),
])
def test_per_utterance_context(options, expected):
    history = extractors.parse_dialogue_text(
        "User: turn-0\nSystem: turn-1\nUser: turn-2\nSystem: turn-3\nUser: turn-4\n"
        "System: turn-5\nUser: turn-6\nUser: turn-7"
    )
    client = fake_client(*([SUCCESS] * 5))
    extractors.extract_preferences_per_utterance(client, "model", history, 3, "system", {}, **options)
    calls = client.chat.completions.create.call_args_list
    messages = [call.kwargs["messages"][1]["content"] for call in calls]
    assert len(messages) == 5
    assert messages[3] == expected
    for index, message in zip((0, 2, 4, 6, 7), messages):
        assert message.endswith(f"TARGET utterance:\nUser: turn-{index}")
        for later in range(index + 1, 8):
            assert f"turn-{later}" not in message


def test_empty_and_invalid_context():
    client = fake_client()
    args = (client, "model", [], 3, "system", {})
    assert extractors.extract_preferences_per_utterance(*args) == {
        "dialogue_id": 3, "user_id": "user", "preferences": [],
        "utterances": [], "failed_utterances": [],
    }
    with pytest.raises(ValueError):
        extractors.extract_preferences_per_utterance(*args, context_size=-1)
    with pytest.raises(ValueError):
        extractors.extract_preferences_from_utterance(
            client, "model", TARGET, 3, "system", {}, context_size=-1
        )
    client.chat.completions.create.assert_not_called()


def test_parse_dialogue_text():
    parse = extractors.parse_dialogue_text
    assert parse("") == []
    assert parse("User: one\ntwo\nSystem: three\n") == [
        {"role": "user", "content": "one\ntwo"},
        {"role": "assistant", "content": "three\n"},
    ]
    with pytest.raises(ValueError):
        parse("invalid\nUser: hello")
    path = run_extraction.DEFAULT_DATASET_PATH
    for dataset in (path, path.with_name("test.json")):
        for item in run_extraction.load_dataset(dataset):
            dialogue = item["original_dialogue"]
            assert extractors.format_dialogue_for_extraction(parse(dialogue)) == dialogue


def test_default_experiment(monkeypatch, tmp_path, capsys):
    dataset = run_extraction.load_dataset(run_extraction.DEFAULT_DATASET_PATH)
    dialogues = [row for row in dataset if row["dialogue_id"] not in (0, 18, 46)]
    client = fake_client(*([SUCCESS] * len(dialogues)))
    monkeypatch.setattr(run_extraction, "create_client", lambda *_: client)
    result = run_extraction.run_experiment(save_dir=tmp_path)
    path, = tmp_path.glob("*/experiment_results_*.json")
    assert json.loads(path.read_text(encoding="utf-8")) == result
    assert set(result["experiment_info"]) == {
        "timestamp", "dataset_path", "few_shot_ids", "total_test_dialogues", "model",
    }
    assert set(result["results"][0]) == {
        "dialogue_id", "original_dialogue", "translated_dialogue",
        "ground_truth_annotations", "extracted_preferences",
    }
    prompt = extractors.build_extraction_prompt(dataset, [0, 18, 46])
    schema = extractors.load_schema()
    calls = client.chat.completions.create.call_args_list
    assert [call.kwargs for call in calls] == [
        expected_request(
            "gpt-4o-mini", prompt,
            "Extract preference from this dialogue.\n\n" + row["original_dialogue"], schema,
        )
        for row in dialogues
    ]
    assert "抽出に失敗した発話数" not in capsys.readouterr().out


@pytest.mark.parametrize("size", [None, 0, 2])
def test_utterance_experiment(monkeypatch, tmp_path, capsys, size):
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps([
        {"dialogue_id": 1, "original_dialogue": "User: a\nSystem: b\nUser: c\nUser: d",
         "annotations": [{"entity": "soup", "axis": "liking", "sub_axis": "aesthetic_sensory"}]},
        {"dialogue_id": 2, "original_dialogue": "User: e"},
    ]), encoding="utf-8")
    client = fake_client(SUCCESS, RuntimeError("failed"), SUCCESS, SUCCESS)
    monkeypatch.setattr(run_extraction, "create_client", lambda *_: client)
    monkeypatch.setattr(semantic_similarity, "get_embedding", lambda text: (1.0, 0.0))
    run_extraction.run_experiment(
        dataset_path=dataset, save_dir=tmp_path, few_shot_ids=[], unit="utterance", context_size=size
    )
    path, = tmp_path.glob("*/experiment_results_*.json")
    saved = run_evaluation.load_experiment_results(path)
    assert saved["experiment_info"]["extraction_unit"] == "utterance"
    window = 4 if size is None else size
    assert saved["experiment_info"]["context_size"] == window
    calls = client.chat.completions.create.call_args_list
    assert calls[2].kwargs["messages"][1]["content"] == extractors.build_utterance_message(
        "d", extractors.parse_dialogue_text("User: a\nSystem: b\nUser: c"), window
    )
    assert "抽出に失敗した発話数: 1" in capsys.readouterr().out
    results, _, _ = run_evaluation.evaluate_experiment(saved)
    assert [r.n_pred for r in results] == [2, 1]


@pytest.mark.parametrize("unit, size", [("dialogue", 0), ("utterance", -1), ("invalid", None)])
def test_invalid_options(monkeypatch, unit, size):
    create = Mock(side_effect=AssertionError("unexpected client creation"))
    monkeypatch.setattr(run_extraction, "create_client", create)
    monkeypatch.setattr(extractors, "create_client", create)
    with pytest.raises(ValueError):
        run_extraction.run_experiment(unit=unit, context_size=size)
    argv = ["run_extraction.py", "--unit", unit]
    if size is not None:
        argv.extend(["--context-size", str(size)])
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(run_extraction.__file__, run_name="__main__")
    assert exc.value.code == 2
    create.assert_not_called()


@pytest.mark.parametrize("model", ["qwen3.8:27b", "gpt-4o-mini"])
@pytest.mark.parametrize("options", [[], ["--unit", "utterance", "--context-size", "1"]])
def test_cli_extraction_unit(monkeypatch, tmp_path, model, options):
    dataset = tmp_path / "dataset.json"
    dialogue = "User: I had hot pot.\nSystem: How was it?\nUser: I loved it!"
    dataset.write_text(json.dumps([
        {"dialogue_id": 0, "original_dialogue": "User: Example"},
        {"dialogue_id": 1, "original_dialogue": dialogue},
    ]), encoding="utf-8")
    client = fake_client(SUCCESS, SUCCESS)
    monkeypatch.setattr(extractors, "create_client", lambda *_: client)
    monkeypatch.setattr(sys, "argv", [
        "run_extraction.py", "--model", model, "--dataset", str(dataset),
        "--few-shot-ids", "0", "--save-dir", str(tmp_path), *options,
    ])
    runpy.run_path(run_extraction.__file__, run_name="__main__")

    path, = (tmp_path / model).glob("experiment_results_*.json")
    info = json.loads(path.read_text(encoding="utf-8"))["experiment_info"]
    calls = client.chat.completions.create.call_args_list
    messages = [call.kwargs["messages"][1]["content"] for call in calls]
    if not options:
        assert messages == [f"Extract preference from this dialogue.\n\n{dialogue}"]
        assert "extraction_unit" not in info
        assert "context_size" not in info
    else:
        assert info["extraction_unit"] == "utterance"
        assert info["context_size"] == 1
        assert messages == [
            "Extract preference from the TARGET utterance only.\n\nTARGET utterance:\nUser: I had hot pot.",
            """Extract preference from the TARGET utterance only.
The CONTEXT is the earlier part of the dialogue. Use it only to understand what words such as "it" or "that" in the TARGET utterance refer to. Do not extract preferences from the CONTEXT.

CONTEXT:
System: How was it?

TARGET utterance:
User: I loved it!""",
        ]
