"""Vendored TPP modelserver client.

Source: /Users/wigi/PycharmProjects/ebm_data_augment/api/modelserver_TPP.py
Re-vendored 2026-05-06 (round 2). Changes from upstream's latest:
- Default `local=True` so we route via tppwork.taobao.com/pre gateway by
  default (the vipserver_pre domain didn't resolve from this machine).
- Module-level `logging.getLogger(__name__)` instead of upstream's root-level
  setLevel — we don't want to override caller logging config.
- __main__ demo block dropped.
- post() retry is error-aware: also retries on transient business `errCode`
  payloads ("Too Many Requests" / timeout / 5xx-in-body) with up to 3 total
  attempts and exponential backoff + jitter. Upstream only retries on
  HTTP-level non-200, which misses 429s that arrive as `200 + errCode` in
  the JSON body. See `_is_retriable` for the allowlist.

If upstream changes wire protocol, re-vendor by copying modelserver_TPP.py
and re-applying the four deltas above. Keep the response shape verbatim —
ModelserverChatModel parses {"result": [{"output": {"text": ...}, "usage": ...}]}.
"""

from __future__ import annotations

import configparser
import copy
import json
import logging
import random
import time
import uuid
from typing import Any, Optional

import requests
from pyvipserver.VipServer import VipServer

logger = logging.getLogger(__name__)

modelserver_config = configparser.ConfigParser()


# Substrings (case-insensitive) in the response envelope's `error` field that
# mark a transient failure worth retrying. Anything not matching here is
# treated as terminal so we don't waste round-trips on auth / model-not-found
# / malformed-input style errors.
_RETRIABLE_ERROR_SUBSTRINGS: tuple[str, ...] = (
    "too many requests",
    "rate limit",
    "timeout",
    "timed out",
    "503",
    "502",
    "connection",
    "temporarily unavailable",
)


def _is_retriable(status_code: int, result: dict[str, Any]) -> bool:
    # Why this isn't just `status_code != 200`: when the modelserver
    # rate-limits us, the HTTP layer returns 200 and stuffs the rate-limit
    # signal into the JSON body's `errCode` / `errMsg`. Inner request_post*
    # functions normalise that into `result["result"][0]["error"]` while
    # keeping status_code=200, so a status-only check would skip the retry.
    if status_code != 200:
        return True
    try:
        err = result["result"][0].get("error", "") or ""
    except (KeyError, IndexError, TypeError, AttributeError):
        return False
    if not err:
        return False
    err_lower = err.lower()
    return any(needle in err_lower for needle in _RETRIABLE_ERROR_SUBSTRINGS)


def _retry_sleep_seconds(attempt: int, base_delay: float = 1.0, max_delay: float = 8.0) -> float:
    # Exponential backoff with jitter. attempt is 0-indexed (0 → base, 1 → 2×, ...).
    return min(max_delay, base_delay * (2**attempt)) + random.uniform(0.0, 0.5)


class TppSseClient:
    def __init__(
        self,
        params: dict[str, Any] | None = None,
        modelserver_name: Optional[str] = None,
        modelserver_config_path: str = "config/modelserver.ini",
        domain: str = "aigc.tpp.taobao.com.vipserver_pre",
        local: bool = True,
    ):
        params = params or {}
        # 线上PUBLISH，预发PRE_PUBLISH
        self.vip_client = VipServer()
        # 预发tppwork.taobao.com/pre
        # 预发aigc.tpp.taobao.com.vipserver_pre，生产aigc.tpp.taobao.com.vipserver
        self.vip_domain = domain
        modelserver_config.read(modelserver_config_path, encoding="utf-8")

        api = modelserver_config.get("modelserver", "api")
        biz = modelserver_config.get("modelserver", "biz")
        model = modelserver_name or modelserver_config.get("modelserver", "model")
        key = modelserver_config.get("modelserver", "key")

        logger.info("Modelserver config: api=%s biz=%s model=%s key=%s", api, biz, model, key)

        self.formatter = {
            "api": api,
            "reqTraceId": "",
            "biz": biz,
            "model": model,
            "key": key,
            "input": {"messages": []},
            "parameters": json.dumps(params),
        }
        self.local = local

    def post(
        self,
        messages: list[dict[str, str]],
        trace_id: str,
        output_type: str = "default",
    ) -> dict[str, Any]:
        data = copy.deepcopy(self.formatter)
        data["input"]["messages"] = messages
        data["input"] = json.dumps(data["input"], ensure_ascii=False)
        data["reqTraceId"] = trace_id

        api_suffix = "aigc" if output_type == "stream" else "recommend"

        # 走本地开发环境，需要走 gateway
        if self.local:
            url = f"http://tppwork.taobao.com/pre/{api_suffix}?_input_charset=utf-8&_output_charset=utf-8&appid=43001"
        else:
            host = self.vip_client.get_one_validate_host(self.vip_domain)
            url = f"http://{host.ip}:{host.port}/{api_suffix}?_input_charset=utf-8&_output_charset=utf-8&appid=43001"
        headers = {"Content-Type": "application/x-www-form-urlencoded"}

        def request_post() -> tuple[int, dict[str, Any]]:
            try:
                response = requests.post(url, data=data, headers=headers, timeout=60)
            except requests.exceptions.RequestException as e:
                logger.error("[request_post] Request failed: %s", e, exc_info=True)
                return 503, {"result": [{"output": {"text": f"Request failed: {e}"}, "error": str(e)}]}

            if response.status_code != 200:
                logger.error(
                    "[request_post] HTTP error %s, body: %s", response.status_code, response.text[:500]
                )
                return response.status_code, {
                    "result": [
                        {
                            "output": {"text": f"HTTP error {response.status_code}: {response.text[:500]}"},
                            "error": f"HTTP {response.status_code}",
                        }
                    ]
                }

            if not response.text:
                logger.error("[request_post] Empty response body")
                return 503, {"result": [{"output": {"text": ""}, "error": "Empty response body"}]}

            try:
                rsp = json.loads(response.text)
                # 业务级错误检测（errCode/errMsg）
                first_result = rsp.get("result", [{}])[0] if rsp.get("result") else {}
                err_code = first_result.get("errCode", "")
                if err_code:
                    err_msg = first_result.get("errMsg", "Unknown error")
                    logger.error(
                        "[request_post] Business error: errCode=%s, errMsg=%s", err_code, err_msg
                    )
                    return response.status_code, {
                        "result": [
                            {
                                "output": {"text": f"ModelServer error [{err_code}]: {err_msg}"},
                                "error": f"{err_code}: {err_msg}",
                            }
                        ]
                    }
                return 200, rsp
            except json.decoder.JSONDecodeError as e:
                logger.error(
                    "[request_post] Invalid JSON response: %s, error: %s", response.text[:500], e
                )
                return 503, {
                    "result": [{"output": {"text": f"Failed to decode JSON: {e}"}, "error": str(e)}]
                }

        def request_post_stream() -> tuple[int, dict[str, Any]]:
            answer = ""
            reason = ""
            usage_info: dict[str, Any] = {}
            try:
                response = requests.post(url, data=data, headers=headers, timeout=60, stream=True)
            except requests.exceptions.RequestException as e:
                logger.error("[request_post_stream] Request failed: %s", e, exc_info=True)
                return 503, {"result": [{"output": {"text": f"Request failed: {e}"}, "error": str(e)}]}

            try:
                if response.status_code != 200:
                    try:
                        error_body = response.text[:500] if response.text else "(empty body)"
                    except Exception:
                        error_body = "(failed to read response body)"
                    logger.error(
                        "[request_post_stream] HTTP error %s, body: %s", response.status_code, error_body
                    )
                    return response.status_code, {
                        "result": [
                            {
                                "output": {"text": f"HTTP error {response.status_code}: {error_body}"},
                                "error": f"HTTP {response.status_code}",
                            }
                        ]
                    }

                if not response.text:
                    logger.error("[request_post_stream] Empty response body")
                    return 503, {"result": [{"output": {"text": ""}, "error": "Empty response body"}]}

                encoding = response.encoding or "utf-8"
                line_count = 0
                for line in response.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    line = line.decode(encoding) if isinstance(line, bytes) else line
                    line_count += 1
                    logger.debug("[request_post_stream] raw line #%d: %s", line_count, line[:500])
                    if line.startswith("data:"):
                        ms_output = line.split("data:", 1)[1]
                        try:
                            json_response = json.loads(ms_output)
                            first_result = json_response.get("result", [{}])[0]
                            err_code = first_result.get("errCode", "")
                            if err_code:
                                err_msg = first_result.get("errMsg", "Unknown error")
                                logger.error(
                                    "[request_post_stream] Business error: errCode=%s, errMsg=%s",
                                    err_code,
                                    err_msg,
                                )
                                return response.status_code, {
                                    "result": [
                                        {
                                            "output": {
                                                "text": f"ModelServer error [{err_code}]: {err_msg}"
                                            },
                                            "error": f"{err_code}: {err_msg}",
                                        }
                                    ]
                                }
                            json_output = first_result.get("output", {})
                            finish_reason = json_output.get("finish_reason", "")
                            logger.debug(
                                "[request_post_stream] chunk finish_reason=%s, text_len=%d",
                                finish_reason,
                                len(json_output.get("text", "")),
                            )
                            if finish_reason == "stop":
                                answer = json_output.get("text", "")
                                reason = json_output.get("reasoning_content", "")
                            usage_info = first_result.get("usage", {})
                        except json.JSONDecodeError as e:
                            logger.warning(
                                "[request_post_stream] Skipping invalid JSON chunk: %s, error: %s",
                                ms_output[:200],
                                e,
                            )
                            continue
                    elif line.startswith("event:"):
                        ms_event = line.split("event:", 1)[1]
                        logger.debug("[request_post_stream] event: %s", ms_event)
                        if ms_event == "complete":
                            break
                    else:
                        logger.warning(
                            "[request_post_stream] Unexpected line, stopping: %s", line[:200]
                        )
                        break

                if not answer and not reason:
                    logger.warning(
                        "[request_post_stream] Stream completed but got empty answer. Total lines processed: %d",
                        line_count,
                    )

                return response.status_code, {
                    "result": [
                        {
                            "output": {"text": answer, "reasoning_content": reason},
                            "usage": usage_info,
                        }
                    ]
                }
            except Exception as e:
                logger.error("[request_post_stream] Error during stream processing: %s", e, exc_info=True)
                return 503, {
                    "result": [{"output": {"text": f"Stream processing failed: {e}"}, "error": str(e)}]
                }
            finally:
                response.close()

        request_fn = request_post_stream if output_type == "stream" else request_post

        max_attempts = 3
        status_code: int = 0
        result: dict[str, Any] = {}
        for attempt in range(max_attempts):
            status_code, result = request_fn()
            if not _is_retriable(status_code, result):
                return result
            if attempt + 1 >= max_attempts:
                break
            sleep_s = _retry_sleep_seconds(attempt)
            try:
                err_text = result["result"][0].get("error", "") or f"HTTP {status_code}"
            except (KeyError, IndexError, TypeError):
                err_text = f"HTTP {status_code}"
            logger.warning(
                "[post] attempt %d/%d failed (status=%s, error=%r), sleeping %.2fs before retry, trace_id=%s",
                attempt + 1,
                max_attempts,
                status_code,
                err_text,
                sleep_s,
                trace_id,
            )
            time.sleep(sleep_s)

        logger.error(
            "[post] all %d attempts failed (status=%s), url=%s, trace_id=%s",
            max_attempts,
            status_code,
            url,
            trace_id,
        )
        return result


def generate_random_trace_id() -> str:
    return str(uuid.uuid4())
