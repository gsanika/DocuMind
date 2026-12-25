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
    monkeypatch.setattr(llm, "RETRY_SECONDS", 0)
    with pytest.raises(llm.LLMError):
        llm.generate("what?", CHUNKS, "key")


def test_uses_backup_model_when_busy(monkeypatch):
    ok = Response({"candidates": [{"content": {"parts": [{"text": "Done"}]}}]})
    replies, urls = [Response({}, 503), ok], []

    def post(url, **kwargs):
        urls.append(url)
        return replies.pop(0)

    monkeypatch.setattr(requests, "post", post)
    assert llm.generate("what?", CHUNKS, "key") == "Done"
    assert llm.BACKUP_MODEL in urls[1]


def test_bad_key_is_not_retried(monkeypatch):
    calls = []
    monkeypatch.setattr(requests, "post", lambda *a, **k: calls.append(1) or Response({}, 403))
    with pytest.raises(llm.LLMError):
        llm.generate("what?", CHUNKS, "key")
    assert len(calls) == 1
