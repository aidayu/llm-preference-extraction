"""嗜好抽出ロジック

対話データからFew-shotプロンプトを用いて明示的嗜好を抽出する。

元ファイル:
- preference_kg/experiments/run_extraction.py
- preference_kg/experiments2/batch/extract_preferences.py
"""

import json
import os
from importlib.resources import files
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Paths
# パッケージ同梱のプロンプト（インストール先からでも解決できるようリソース参照する）
PROMPTS_DIR = files("llm_preference_extraction") / "prompts"

# 発話ごとの抽出で参考に渡す、直前の会話の件数
DEFAULT_CONTEXT_SIZE = 4


def load_prompt_template(template_name: str = "few_shot_extract_template_cot.txt") -> str:
    """Few-shotプロンプトテンプレートを読み込む"""
    return (PROMPTS_DIR / template_name).read_text(encoding="utf-8").strip()


def load_schema(schema_name: str = "schema_template_cot.json") -> dict:
    """JSONスキーマを読み込む"""
    return json.loads((PROMPTS_DIR / schema_name).read_text(encoding="utf-8"))


def load_few_shot_examples(filename: str = "few_shot_examples.json") -> list[dict]:
    """パッケージ同梱のFew-shot例（DailyDialog dialogue_id 0/18/46）を読み込む"""
    return json.loads((PROMPTS_DIR / filename).read_text(encoding="utf-8"))


def build_extraction_prompt(
    dataset: Optional[list[dict]] = None,
    few_shot_ids: Optional[list[int]] = None,
    template_name: str = "few_shot_extract_template_cot.txt",
) -> str:
    """
    抽出用のsystem promptを組み立てる

    テンプレート中の {few_shot_examples} をFew-shot例で置換する。
    dataset未指定の場合はパッケージ同梱のFew-shot例を使う。

    Args:
        dataset: Few-shot例の供給元データセット（Noneなら同梱例）
        few_shot_ids: Few-shot例に使うdialogue_id（Noneならdataset全件）

    Returns:
        str: {few_shot_examples} を置換済みのsystem prompt
    """
    if dataset is None:
        dataset = load_few_shot_examples()
    if few_shot_ids is None:
        few_shot_ids = [d["dialogue_id"] for d in dataset]

    examples_text = create_few_shot_examples(dataset, few_shot_ids)
    return load_prompt_template(template_name).replace("{few_shot_examples}", examples_text)


# temperature の指定を受け付けないモデル名の接頭辞。
# GPT-5 / GPT-6 系（gpt-5.6-terra 等）は既定値(1)のみ対応で、0 を渡すと 400 エラーになる。
NO_TEMPERATURE_PREFIXES = ("gpt-5", "gpt-6", "o1", "o3", "o4")


def supports_temperature(model_name: str) -> bool:
    """モデルが temperature の明示指定を受け付けるか。

    再現性のため既定では temperature=0 を使いたいが、GPT-5 / GPT-6 系・o シリーズは
    既定値しか受け付けない。該当モデルでは呼び出し側でパラメータを省略する。
    """
    normalized = model_name.lower().lstrip("/")
    return not normalized.startswith(NO_TEMPERATURE_PREFIXES)


def create_client(base_url: Optional[str] = None, api_key: Optional[str] = None) -> OpenAI:
    """
    モデル設定に応じたOpenAI clientを作成

    Args:
        base_url: Ollama等のローカルサーバーURL（Noneの場合はOpenAI API）
        api_key: APIキー（Ollamaの場合はモデル名、OpenAIの場合は環境変数から）

    Returns:
        OpenAI: クライアントインスタンス
    """
    if base_url:
        return OpenAI(base_url=base_url, api_key=api_key or "ollama")
    else:
        return OpenAI()


def create_few_shot_examples(dataset: list[dict], few_shot_ids: list[int]) -> str:
    """
    データセットからFew-shot例を作成する

    Args:
        dataset: 全データセット（dialogue_id, original_dialogue, annotationsを含む）
        few_shot_ids: Few-shot用のdialogue_idリスト

    Returns:
        Few-shot例のテキスト
    """
    examples_text = ""

    for idx, dialogue_id in enumerate(few_shot_ids, 1):
        dialogue_data = next((d for d in dataset if d["dialogue_id"] == dialogue_id), None)

        if dialogue_data is None:
            print(f"Warning: dialogue_id {dialogue_id} not found in dataset")
            continue

        dialogue_text = dialogue_data["original_dialogue"]

        preferences = []
        for ann in dialogue_data.get("annotations", []):
            axis = ann.get("axis", "")
            sub_axis = ann.get("sub_axis", "")
            combined_axis = f"{axis}__{sub_axis}"

            preference = {
                "reasoning": f"Entity '{ann.get('entity', '')}' is mentioned with {ann.get('polarity', '')} sentiment",
                "combined_axis": combined_axis,
                "entity": ann.get("entity", ""),
                "original_mention": ann.get("entity", ""),
                "context_tags": ann.get("context", []) if ann.get("context") != ["None"] else [],
                "polarity": ann.get("polarity", "neutral"),
                "intensity": ann.get("intensity", "medium"),
            }
            preferences.append(preference)

        extraction = {
            "dialogue_id": dialogue_id,
            "user_id": "user",
            "preferences": preferences,
        }

        examples_text += f"\n### Example {idx}:\n"
        examples_text += f"**Dialogue:**\n{dialogue_text}\n\n"
        examples_text += f"**Extraction:**\n{json.dumps(extraction, indent=2, ensure_ascii=False)}\n"

    return examples_text


def extract_preferences(
    client: OpenAI,
    model_name: str,
    dialogue_text: str,
    dialogue_id: int,
    system_prompt: str,
    schema: dict,
) -> dict:
    """
    Few-shotプロンプトを使用して対話から嗜好を抽出する

    Args:
        client: OpenAI client instance
        model_name: 使用するモデル名
        dialogue_text: 対話テキスト
        dialogue_id: 対話ID
        system_prompt: システムプロンプト
        schema: JSONスキーマ

    Returns:
        抽出結果（JSON）
    """
    user_message = f"Extract preference from this dialogue.\n\n{dialogue_text}"
    return _request_extraction(client, model_name, user_message, dialogue_id, system_prompt, schema)


def _request_extraction(
    client: OpenAI,
    model_name: str,
    user_message: str,
    dialogue_id: int,
    system_prompt: str,
    schema: dict,
) -> dict:
    """指定されたメッセージとスキーマで抽出を依頼し、結果またはエラーを返す。"""
    # GPT-5 / GPT-6 系は temperature を既定値(1)しか受け付けず、0 を渡すと 400 になる。
    # その場合はパラメータ自体を省略する（既定値が使われる）。
    kwargs = {}
    if supports_temperature(model_name):
        kwargs["temperature"] = 0

    try:
        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            response_format={"type": "json_schema", "json_schema": schema},
            **kwargs,
        )

        result = json.loads(completion.choices[0].message.content)
        return result

    except Exception as e:
        print(f"Error extracting preferences for dialogue_id {dialogue_id}: {e}")
        return {
            "chain_of_thought": "",
            "dialogue_id": dialogue_id,
            "user_id": "user",
            "preferences": [],
            "error": str(e),
        }


def format_dialogue_for_extraction(dialogue_history: list[dict]) -> str:
    """Format dialogue history as text for LLM input."""
    lines = []
    for msg in dialogue_history:
        role = "User" if msg["role"] == "user" else "System"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def parse_dialogue_text(dialogue_text: str) -> list[dict]:
    """対話テキストを複数行の発話に対応した履歴に戻す。

    Args:
        dialogue_text: User: または System: で始まる対話。話者名のない行は直前の発話の続き。

    Returns:
        role（user または assistant）と content（発話本文）を持つ辞書のリスト。
        古い順に並び、空文字の場合は空リストを返す。

    Raises:
        ValueError: 空文字以外で先頭行に話者名がない場合。
    """
    history = []
    if not dialogue_text:
        return history
    for line in dialogue_text.split("\n"):
        if line.startswith("User: "):
            history.append({"role": "user", "content": line.removeprefix("User: ")})
        elif line.startswith("System: "):
            history.append({"role": "assistant", "content": line.removeprefix("System: ")})
        elif history:
            history[-1]["content"] += "\n" + line
        else:
            raise ValueError("対話の先頭には User: または System: が必要です")
    return history


def build_utterance_message(
    utterance: str,
    context: list[dict] | None = None,
    context_size: int = DEFAULT_CONTEXT_SIZE,
) -> str:
    """対象発話と参照用の直前の会話を user メッセージにまとめる。

    Args:
        utterance: 抽出対象のユーザー発話
        context: role（user または assistant）と content（発話本文）を持つ辞書のリスト。
            対象発話を含めず、以前の会話を古い順に並べる。
        context_size: context の末尾から使う件数（既定4件）。0なら参考を付けない。

    Returns:
        参考の会話と抽出対象を区別した user メッセージの文字列。

    Raises:
        ValueError: context_size が負の場合。
    """
    if context_size < 0:
        raise ValueError("context_size は 0 以上で指定してください")
    message = "Extract preference from the TARGET utterance only."
    if context and context_size:
        message += (
            '\nThe CONTEXT is the earlier part of the dialogue. Use it only to understand '
            'what words such as "it" or "that" in the TARGET utterance refer to. '
            'Do not extract preferences from the CONTEXT.'
            f"\n\nCONTEXT:\n{format_dialogue_for_extraction(context[-context_size:])}"
        )
    return f"{message}\n\nTARGET utterance:\nUser: {utterance}"


def extract_preferences_from_utterance(
    client: OpenAI,
    model_name: str,
    utterance: str,
    dialogue_id: int,
    system_prompt: str,
    schema: dict,
    context: list[dict] | None = None,
    context_size: int = DEFAULT_CONTEXT_SIZE,
) -> dict:
    """ユーザーの発話1件から嗜好を抽出する。

    Args:
        client: OpenAI クライアント
        model_name: 使用するモデル名
        utterance: 抽出対象のユーザー発話
        dialogue_id: 対話ID
        system_prompt: システムプロンプト
        schema: JSONスキーマ
        context: role（user または assistant）と content（発話本文）を持つ辞書のリスト。
            対象発話を含めず、以前の会話を古い順に並べる。
        context_size: context の末尾から使う件数（既定4件）。0なら参考を付けない。

    Returns:
        成功時はモデルが schema に沿って返した JSON をそのまま返す。
        返り値の形式は extract_preferences と同じ。
        リクエストや JSON 読み取りの失敗時は error が付き、preferences は空リスト。

    Raises:
        ValueError: context_size が負の場合。
    """
    message = build_utterance_message(utterance, context, context_size)
    return _request_extraction(client, model_name, message, dialogue_id, system_prompt, schema)


def extract_preferences_per_utterance(
    client: OpenAI,
    model_name: str,
    dialogue_history: list[dict],
    dialogue_id: int,
    system_prompt: str,
    schema: dict,
    context_size: int = DEFAULT_CONTEXT_SIZE,
) -> dict:
    """ユーザー発話ごとに抽出し、対話中の位置を付けて集約する。

    Args:
        client: OpenAI クライアント
        model_name: 使用するモデル名
        dialogue_history: role（user または assistant）と content（発話本文）を持つ
            辞書を古い順に並べたリスト。
        dialogue_id: 対話ID
        system_prompt: システムプロンプト
        schema: JSONスキーマ
        context_size: 対象発話より前の会話の末尾から使う件数（既定4件）。
            0なら参考を付けない。

    Returns:
        dialogue_id、user_id、preferences、utterances、failed_utterances を持つ辞書。
        utterance_index はシステム発話も数えた dialogue_history 中の0始まりの位置。
        preferences はこの位置を付けた嗜好を古い順に並べ、同じ嗜好もまとめない。
        utterances には各ユーザー発話の utterance_index、utterance、chain_of_thought
        を記録する。失敗時はその発話に error を付け、位置を failed_utterances に追加して
        次の発話に進む。最上位には error を付けない。

    Raises:
        ValueError: context_size が負の場合（空の会話を含む）。
    """
    if context_size < 0:
        raise ValueError("context_size は 0 以上で指定してください")
    preferences = []
    utterances = []
    failed_utterances = []
    for index, message in enumerate(dialogue_history):
        if message["role"] != "user":
            continue
        result = extract_preferences_from_utterance(
            client, model_name, message["content"], dialogue_id, system_prompt, schema,
            context=dialogue_history[:index],
            context_size=context_size,
        )
        if not isinstance(result, dict):
            result = {"error": "抽出結果が辞書ではありません。"}
        elif "error" not in result:
            if not isinstance(result.get("preferences"), list):
                result = {**result, "error": "preferences がリストではありません。"}
            elif not all(isinstance(pref, dict) for pref in result["preferences"]):
                result = {**result, "error": "preferences に辞書以外の要素があります。"}

        record = {
            "utterance_index": index,
            "utterance": message["content"],
            "chain_of_thought": result.get("chain_of_thought", ""),
        }
        if "error" in result:
            record["error"] = result["error"]
            failed_utterances.append(index)
        else:
            preferences.extend(
                {**pref, "utterance_index": index} for pref in result["preferences"]
            )
        utterances.append(record)

    return {
        "dialogue_id": dialogue_id,
        "user_id": "user",
        "preferences": preferences,
        "utterances": utterances,
        "failed_utterances": failed_utterances,
    }
