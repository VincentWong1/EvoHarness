"""Tests for the vendored modelserver client retry behavior.

Focus: the error-aware retry loop in `TppSseClient.post()`. The upstream
client only retried on HTTP-level non-200, which missed 429-class business
errors that arrive as `200 + errCode` in the body. These tests pin the
predicate (`_is_retriable`) and the orchestration (attempt count, sleep
schedule, terminal-vs-transient discrimination).
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest

from self_deep_agents.llm import _modelserver_client as mc


# ---------------------------------------------------------------------------
# _is_retriable predicate
# ---------------------------------------------------------------------------


def _envelope(error: str | None) -> dict[str, Any]:
    """Build a result envelope mirroring what request_post* returns."""
    inner: dict[str, Any] = {"output": {"text": ""}}
    if error is not None:
        inner["error"] = error
    return {"result": [inner]}


class TestIsRetriable:
    def test_http_non_200_retries(self):
        assert mc._is_retriable(503, _envelope(None)) is True
        assert mc._is_retriable(429, _envelope(None)) is True
        assert mc._is_retriable(500, _envelope(None)) is True

    def test_too_many_requests_retries(self):
        assert mc._is_retriable(200, _envelope("CALL_MODEL_SERVER_ERR: Too Many Requests")) is True

    def test_rate_limit_retries(self):
        assert mc._is_retriable(200, _envelope("rate limit exceeded")) is True

    def test_timeout_retries(self):
        assert mc._is_retriable(200, _envelope("upstream timeout")) is True
        assert mc._is_retriable(200, _envelope("request timed out")) is True

    def test_5xx_in_body_retries(self):
        assert mc._is_retriable(200, _envelope("upstream returned 503")) is True
        assert mc._is_retriable(200, _envelope("bad gateway 502")) is True

    def test_connection_retries(self):
        assert mc._is_retriable(200, _envelope("connection reset by peer")) is True

    def test_temporarily_unavailable_retries(self):
        assert mc._is_retriable(200, _envelope("service Temporarily Unavailable")) is True

    def test_auth_error_does_not_retry(self):
        # 401 is NOT in the allowlist — auth/permission errors should fail fast.
        assert mc._is_retriable(200, _envelope("401 Unauthorized")) is False

    def test_model_not_found_does_not_retry(self):
        assert mc._is_retriable(200, _envelope("ModelNotFound: aliyun_xyz")) is False

    def test_malformed_input_does_not_retry(self):
        assert mc._is_retriable(200, _envelope("InvalidParameter: messages cannot be empty")) is False

    def test_no_error_field_does_not_retry(self):
        assert mc._is_retriable(200, _envelope(None)) is False

    def test_empty_error_string_does_not_retry(self):
        assert mc._is_retriable(200, _envelope("")) is False

    def test_malformed_envelope_does_not_retry(self):
        # Defensive: missing "result" / index errors should be treated as terminal.
        assert mc._is_retriable(200, {}) is False
        assert mc._is_retriable(200, {"result": []}) is False
        assert mc._is_retriable(200, {"result": [None]}) is False


# ---------------------------------------------------------------------------
# _retry_sleep_seconds helper
# ---------------------------------------------------------------------------


class TestRetrySleepSeconds:
    def test_exponential_growth(self):
        # With jitter in [0, 0.5], attempt 0 → [1.0, 1.5], attempt 1 → [2.0, 2.5].
        for _ in range(20):
            s0 = mc._retry_sleep_seconds(0)
            s1 = mc._retry_sleep_seconds(1)
            s2 = mc._retry_sleep_seconds(2)
            assert 1.0 <= s0 <= 1.5
            assert 2.0 <= s1 <= 2.5
            assert 4.0 <= s2 <= 4.5

    def test_max_delay_caps_growth(self):
        for _ in range(20):
            s = mc._retry_sleep_seconds(10)  # 1024 * base; should clamp
            assert 8.0 <= s <= 8.5


# ---------------------------------------------------------------------------
# TppSseClient.post() retry orchestration
# ---------------------------------------------------------------------------


@pytest.fixture
def client(monkeypatch, tmp_path):
    """A TppSseClient that doesn't talk to vipserver / read real config files."""
    # Stub VipServer so __init__ doesn't try to resolve real domains.
    monkeypatch.setattr(mc, "VipServer", lambda: MagicMock())

    # Write a minimal config the client can read.
    cfg = tmp_path / "modelserver.ini"
    cfg.write_text(
        "[modelserver]\n"
        "api = test_api\n"
        "biz = test_biz\n"
        "model = test_model\n"
        "key = test_key\n"
    )

    return mc.TppSseClient(
        params={"temperature": 0.0},
        modelserver_config_path=str(cfg),
        local=True,
    )


def _fake_response(*, status_code: int = 200, body: dict[str, Any] | None = None) -> MagicMock:
    """Build a fake `requests.Response` that satisfies request_post()."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = json.dumps(body) if body is not None else ""
    resp.encoding = "utf-8"
    resp.iter_lines = MagicMock(return_value=iter([]))
    resp.close = MagicMock()
    return resp


def _too_many_requests_body() -> dict[str, Any]:
    return {"result": [{"errCode": "CALL_MODEL_SERVER_ERR", "errMsg": "Too Many Requests"}]}


def _success_body(text: str = "ok") -> dict[str, Any]:
    return {"result": [{"output": {"text": text}, "usage": {"prompt_tokens": 1}}]}


def _auth_error_body() -> dict[str, Any]:
    return {"result": [{"errCode": "AUTH_ERR", "errMsg": "401 Unauthorized"}]}


class TestPostRetry:
    def test_retries_on_too_many_requests_then_succeeds(self, client, monkeypatch):
        responses = [
            _fake_response(body=_too_many_requests_body()),
            _fake_response(body=_success_body("hello")),
        ]
        post_mock = MagicMock(side_effect=responses)
        monkeypatch.setattr(mc.requests, "post", post_mock)
        sleep_mock = MagicMock()
        monkeypatch.setattr(mc.time, "sleep", sleep_mock)

        result = client.post(messages=[{"role": "user", "content": "hi"}], trace_id="t1")

        assert post_mock.call_count == 2
        assert sleep_mock.call_count == 1
        assert result["result"][0]["output"]["text"] == "hello"

    def test_gives_up_after_max_attempts(self, client, monkeypatch):
        # All 3 attempts return 429 — we should see exactly 3 POSTs and 2 sleeps.
        post_mock = MagicMock(side_effect=lambda *a, **kw: _fake_response(body=_too_many_requests_body()))
        monkeypatch.setattr(mc.requests, "post", post_mock)
        sleep_mock = MagicMock()
        monkeypatch.setattr(mc.time, "sleep", sleep_mock)

        result = client.post(messages=[{"role": "user", "content": "hi"}], trace_id="t2")

        assert post_mock.call_count == 3
        assert sleep_mock.call_count == 2
        # Last error envelope is returned unchanged.
        assert "Too Many Requests" in result["result"][0]["error"]

    def test_does_not_retry_on_terminal_business_error(self, client, monkeypatch):
        post_mock = MagicMock(side_effect=lambda *a, **kw: _fake_response(body=_auth_error_body()))
        monkeypatch.setattr(mc.requests, "post", post_mock)
        sleep_mock = MagicMock()
        monkeypatch.setattr(mc.time, "sleep", sleep_mock)

        result = client.post(messages=[{"role": "user", "content": "hi"}], trace_id="t3")

        assert post_mock.call_count == 1
        assert sleep_mock.call_count == 0
        assert "401" in result["result"][0]["error"]

    def test_uses_exponential_backoff(self, client, monkeypatch):
        post_mock = MagicMock(side_effect=lambda *a, **kw: _fake_response(body=_too_many_requests_body()))
        monkeypatch.setattr(mc.requests, "post", post_mock)
        sleep_mock = MagicMock()
        monkeypatch.setattr(mc.time, "sleep", sleep_mock)

        client.post(messages=[{"role": "user", "content": "hi"}], trace_id="t4")

        # Two retries → two sleeps. attempt 0 → ~1.x, attempt 1 → ~2.x.
        assert sleep_mock.call_count == 2
        s0 = sleep_mock.call_args_list[0].args[0]
        s1 = sleep_mock.call_args_list[1].args[0]
        assert 1.0 <= s0 <= 1.5
        assert 2.0 <= s1 <= 2.5

    def test_succeeds_first_try_no_retry(self, client, monkeypatch):
        post_mock = MagicMock(return_value=_fake_response(body=_success_body("first")))
        monkeypatch.setattr(mc.requests, "post", post_mock)
        sleep_mock = MagicMock()
        monkeypatch.setattr(mc.time, "sleep", sleep_mock)

        result = client.post(messages=[{"role": "user", "content": "hi"}], trace_id="t5")

        assert post_mock.call_count == 1
        assert sleep_mock.call_count == 0
        assert result["result"][0]["output"]["text"] == "first"

    def test_retries_on_http_500(self, client, monkeypatch):
        # status_code != 200 path: inner request_post returns synthesized envelope.
        responses = [
            _fake_response(status_code=500, body={"oops": True}),
            _fake_response(body=_success_body("recovered")),
        ]
        post_mock = MagicMock(side_effect=responses)
        monkeypatch.setattr(mc.requests, "post", post_mock)
        sleep_mock = MagicMock()
        monkeypatch.setattr(mc.time, "sleep", sleep_mock)

        result = client.post(messages=[{"role": "user", "content": "hi"}], trace_id="t6")

        assert post_mock.call_count == 2
        assert result["result"][0]["output"]["text"] == "recovered"


# ---------------------------------------------------------------------------
# Stream path coverage (output_type="stream")
# ---------------------------------------------------------------------------


def _stream_response_lines(*, success: bool) -> list[str]:
    """Build SSE-style line iterator for request_post_stream."""
    if success:
        chunk = {
            "result": [
                {
                    "output": {"text": "stream-ok", "finish_reason": "stop"},
                    "usage": {"prompt_tokens": 1},
                }
            ]
        }
        return [f"data:{json.dumps(chunk)}", "event:complete"]
    # Business error: 429 in the stream's first data line.
    err_chunk = {"result": [{"errCode": "CALL_MODEL_SERVER_ERR", "errMsg": "Too Many Requests"}]}
    return [f"data:{json.dumps(err_chunk)}"]


def _fake_stream_response(*, status_code: int = 200, success: bool) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    lines = _stream_response_lines(success=success)
    # iter_lines is called inside the stream parser.
    resp.iter_lines = MagicMock(return_value=iter(lines))
    resp.text = "(stream)"
    resp.encoding = "utf-8"
    resp.close = MagicMock()
    return resp


class TestPostRetryStream:
    def test_stream_retries_on_too_many_requests_then_succeeds(self, client, monkeypatch):
        responses = [
            _fake_stream_response(success=False),
            _fake_stream_response(success=True),
        ]
        post_mock = MagicMock(side_effect=responses)
        monkeypatch.setattr(mc.requests, "post", post_mock)
        sleep_mock = MagicMock()
        monkeypatch.setattr(mc.time, "sleep", sleep_mock)

        result = client.post(
            messages=[{"role": "user", "content": "hi"}],
            trace_id="ts1",
            output_type="stream",
        )

        assert post_mock.call_count == 2
        assert sleep_mock.call_count == 1
        assert result["result"][0]["output"]["text"] == "stream-ok"

    def test_stream_gives_up_after_max_attempts(self, client, monkeypatch):
        post_mock = MagicMock(side_effect=lambda *a, **kw: _fake_stream_response(success=False))
        monkeypatch.setattr(mc.requests, "post", post_mock)
        sleep_mock = MagicMock()
        monkeypatch.setattr(mc.time, "sleep", sleep_mock)

        result = client.post(
            messages=[{"role": "user", "content": "hi"}],
            trace_id="ts2",
            output_type="stream",
        )

        assert post_mock.call_count == 3
        assert sleep_mock.call_count == 2
        assert "Too Many Requests" in result["result"][0]["error"]
