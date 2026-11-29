from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import cacheguardian

types = pytest.importorskip("google.genai.types")


class GenAIClient:
    def __init__(self, send):
        self.models = SimpleNamespace(generate_content=send)


def lookup(key: str) -> str:
    """Look up a key."""
    return key


@pytest.mark.parametrize("auto_fix", [True, False])
def test_typed_config_keeps_generation_settings_and_schema_type(auto_fix):
    from pydantic import BaseModel

    class Answer(BaseModel):
        text: str

    send = Mock(return_value=types.GenerateContentResponse())
    client = cacheguardian.wrap(GenAIClient(send), auto_fix=auto_fix)
    config = types.GenerateContentConfig(
        temperature=0, max_output_tokens=20,
        response_mime_type="application/json", response_schema=Answer,
        safety_settings=[types.SafetySetting(
            category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_MEDIUM_AND_ABOVE",
        )],
    )
    client.models.generate_content(
        model="gemini-2.5-flash", contents="Hi", config=config,
        system_instruction="Keep it short.",
    )

    forwarded = send.call_args.kwargs["config"]
    assert forwarded["max_output_tokens"] == 20
    assert forwarded["temperature"] == 0
    assert forwarded["response_mime_type"] == "application/json"
    assert forwarded["response_schema"] is Answer
    assert forwarded["safety_settings"][0] is config.safety_settings[0]
    assert forwarded["system_instruction"] == "Keep it short."
    assert config.system_instruction is None


def test_typed_prompt_fields_and_callable_tools_survive_the_wrapped_pipeline():
    send = Mock(return_value=types.GenerateContentResponse())
    client = cacheguardian.wrap(GenAIClient(send))
    rule = types.Part(text="Keep it short.")
    tool = types.Tool(function_declarations=[types.FunctionDeclaration(name="search")])
    config = types.GenerateContentConfig(system_instruction=[rule], tools=[tool, lookup])
    request = {
        "model": "gemini-2.5-flash", "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        "config": config, "system_instruction": "Ignored legacy value",
    }
    client.models.generate_content(**request)
    forwarded = send.call_args.kwargs["config"]
    assert forwarded["system_instruction"] == [rule]
    assert forwarded["tools"][0] is tool
    assert forwarded["tools"][1] is lookup
    assert config.tools == [tool, lookup]
    assert cacheguardian.dry_run(client, **request).would_hit_cache
    send.assert_called_once()
