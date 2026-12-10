import pytest

from papertrace.generation.backends import GeneratorError, OpenAICompatGenerator
from papertrace.generation.prompts import build_qa_prompt
from tests.generation._shared import P


def test_openai_compat_requires_configuration(monkeypatch):
    monkeypatch.delenv("PAPERTRACE_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("PAPERTRACE_LLM_MODEL", raising=False)
    with pytest.raises(GeneratorError):
        OpenAICompatGenerator()


def test_openai_compat_request_shape(monkeypatch):
    sent = {}

    class Resp:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": '{"tldr": "x"}'}}]}

    def fake_post(url, json, timeout, headers):
        sent.update(url=url, body=json)
        return Resp()

    monkeypatch.setattr("papertrace.generation.backends.requests.post", fake_post)
    gen = OpenAICompatGenerator("http://llm/v1", "qwen3:4b", extra_body={"think": False})
    assert gen.generate(build_qa_prompt("q?", P)) == '{"tldr": "x"}'
    assert sent["url"] == "http://llm/v1/chat/completions" and sent["body"]["think"] is False
    assert sent["body"]["messages"][1]["role"] == "user"


def test_openai_compat_http_error(monkeypatch):
    class Resp:
        status_code = 500
        text = "boom"

    monkeypatch.setattr("papertrace.generation.backends.requests.post", lambda *a, **k: Resp())
    with pytest.raises(GeneratorError, match="HTTP 500"):
        OpenAICompatGenerator("http://llm/v1", "m").generate("hi")
