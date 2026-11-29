"""LLMClient request parameters for providers that differ from the March one.

The OpenAI SDK client is replaced with a fake, so no request leaves the machine.
"""

from __future__ import annotations

from types import SimpleNamespace

from src.llm.client import LLMClient, has_llm_section, load_llm_section


def _client(**kw) -> tuple[LLMClient, list[dict]]:
    c = LLMClient(api_key="test", base_url="http://localhost:1", model="m", max_retries=1, **kw)
    sent: list[dict] = []

    def create(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": 1}'))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    c._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return c, sent


def test_march_defaults_send_max_tokens_and_temperature():
    c, sent = _client()
    c.complete("hi", max_tokens=10)
    assert sent[0]["max_tokens"] == 10 and sent[0]["temperature"] == 0.0


def test_token_param_and_omitted_temperature():
    c, sent = _client(temperature=None, token_param="max_completion_tokens")
    assert c.complete_json("hi", max_tokens=10) == {"ok": 1}
    assert sent[0]["max_completion_tokens"] == 10
    assert "max_tokens" not in sent[0] and "temperature" not in sent[0]


def test_grader_section_and_fallback(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "llm: {base_url: http://a, model: m1}\n"
        "grader: {base_url: http://b, model: m2, temperature: null,"
        " token_param: max_completion_tokens, api_key_env: GRADER_API_KEY}\n"
    )
    assert has_llm_section("grader", cfg)
    g = LLMClient.from_config("k", cfg, section="grader")
    assert (g.base_url, g.model, g.temperature, g.token_param) == \
        ("http://b", "m2", None, "max_completion_tokens")

    cfg.write_text("llm: {base_url: http://a, model: m1}\n")
    assert not has_llm_section("grader", cfg)
    assert load_llm_section(cfg, "grader")["model"] == "m1"


def test_default_config_has_no_grader_section():
    # Grading falls back to the pipeline LLM unless a grader section is added.
    assert not has_llm_section("grader")
