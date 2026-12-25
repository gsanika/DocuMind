import pytest
import requests

import llm

CHUNKS = [{"doc": "a.pdf", "page": 2, "text": "Solar panels."}]


class Response:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)

    def json(self):
        return self.body


def test_generate(monkeypatch):
    body = {"candidates": [{"content": {"parts": [{"text": "About ![solar](x)"}]}}]}
    monkeypatch.setattr(requests, "post", lambda *a, **k: Response(body))
    assert llm.generate("what?", CHUNKS, "key") == "About [solar](x)"
    assert "[a.pdf, p. 2]" in llm.build_prompt("what?", CHUNKS)


@pytest.mark.parametrize("response", [Response({}, 429), Response({"candidates": []})])
def test_failures_raise_llm_error(monkeypatch, response):
    monkeypatch.setattr(requests, "post", lambda *a, **k: response)
    with pytest.raises(llm.LLMError):
        llm.generate("what?", CHUNKS, "key")
