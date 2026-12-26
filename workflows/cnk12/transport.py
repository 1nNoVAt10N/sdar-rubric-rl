"""Resumable single-provider JSON transport. No prompt, response or credential in logs."""

import getpass
import json
import os
import random
import ssl
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from threading import Event, Lock
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from common import canonical, digest, load_config, put, read, require

CFG = load_config()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class Service:
    def __init__(self, live=False, workers=14, timeout=85, attempts=6):
        cfg = CFG["api"]
        self.model = "deepseek-v4-1-flash-1017"
        self.url = "https://api.mistral.ai/v1/chat/completions"
        require(
            cfg["base_url"] + "/chat/completions" == self.url
            and cfg["model"] == self.model
            and cfg["extra_body"]
            == dict(metadata=dict(call_source="vibe_code"), reasoning_effort="none"),
            "Unknown API configuration",
        )
        require(1 <= workers <= 16, "Use 1..16 workers")
        self.live = live
        self.key = None
        if live:
            self.key = os.environ.get("MISTRAL_API_KEY") or getpass.getpass("MISTRAL_API_KEY (hidden) ")
            require(self.key and self.key.strip() == self.key, "Missing credential")
        self.workers = workers
        self.timeout = timeout
        self.attempts = attempts
        self.cache_hits = 0
        self.calls = 0
        self.stop = Event()
        self.mutex = Lock()
        self.opener = build_opener(NoRedirect())
        self.usage = [0, 0]
        self.backoff_until = 0

    def batch(self, label, items, process):
        jobs = list(items)
        if not jobs:
            return []
        start = time.monotonic()
        out = [None] * len(jobs)
        errors = []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            fs = {pool.submit(process, job): i for i, job in enumerate(jobs)}
            for index, f in enumerate(as_completed(fs), 1):
                try:
                    out[fs[f]] = f.result()
                except Exception as e:
                    errors.append((fs[f], type(e).__name__, str(e)[:260]))
                    if len(errors) <= 3:
                        print(label, "failure", errors[-1], flush=True)
                    if self.stop.is_set() or len(errors) > max(5, len(jobs) // 20):
                        self.stop.set()
                        for pending in fs:
                            pending.cancel()
                        break
                if index in (1, len(jobs)) or not index % 50:
                    print(
                        label,
                        f"{index}/{len(jobs)}",
                        "elapsed",
                        round(time.monotonic() - start, 1),
                        "cache",
                        self.cache_hits,
                        "api attempts",
                        self.calls,
                        "tokens",
                        self.usage,
                        "errors",
                        len(errors),
                        flush=True,
                    )
        if errors:
            raise RuntimeError(f"{label} incomplete, rerun to resume: {errors[:2]}")
        return out

    def _request(self, body, timeout):
        require(self.live and self.key, "No live service configured")
        if self.stop.wait(max(0, self.backoff_until - time.monotonic())):
            raise RuntimeError("Service stopped")
        req = Request(
            self.url,
            data=canonical(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.key},
        )
        with self.mutex:
            self.calls += 1
        with self.opener.open(req, timeout=timeout) as response:
            x = json.load(response)
        if not (x["model"] == self.model or x["model"].startswith(self.model + "-")):
            self.stop.set()
            raise RuntimeError("Provider returned a different model")
        choice = x["choices"][0]
        msg = choice["message"]
        usage = x.get("usage") or {}
        with self.mutex:
            self.usage[0] += usage.get("prompt_tokens", 0)
            self.usage[1] += usage.get("completion_tokens", 0)
        require(choice["finish_reason"] == "stop", "Truncated response")
        require(
            not (
                msg.get("reasoning_content")
                or msg.get("reasoning")
                or (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            ),
            "Unexpected reasoning",
        )
        text = msg["content"]
        if isinstance(text, list):
            require(all(t["type"] == "text" for t in text), "Unexpected content")
            text = "".join(t["text"] for t in text)
        return text, dict(
            model=x["model"],
            usage={k: usage.get(k) for k in ("prompt_tokens", "completion_tokens")},
            request_id=x.get("id"),
        )

    def call(self, path, role, msgs, check, *, temperature=0, max_tokens=4096, timeout=None):
        body = dict(
            CFG["api"]["extra_body"],
            model=self.model,
            messages=msgs,
            response_format={"type": "json_object"},
            max_tokens=max_tokens,
        )
        if temperature is not None:
            body["temperature"] = temperature
        identity = digest([self.url, role, body])
        if path.exists():
            saved = read(path)
            require(
                saved["input_sha256"] == identity and saved["result_sha256"] == digest(saved["result"]),
                f"Changed prompt or output at {path}",
            )
            check(saved["result"])
            with self.mutex:
                self.cache_hits += 1
            return saved["result"]
        if not self.live:
            self.stop.set()
            raise RuntimeError("Missing offline cache: " + str(path))
        errors = []
        started = time.monotonic()
        for i in range(self.attempts):
            if self.stop.is_set():
                raise RuntimeError("Batch cancelled")
            try:
                text, meta = self._request(body, timeout or self.timeout)
                value = json.loads(text)
                check(value)
            except HTTPError as exc:
                if exc.code not in (408, 409, 429, 500, 502, 503, 504, 520, 522, 524) and not (
                    exc.code == 404 and i < 2
                ):
                    self.stop.set()
                    raise RuntimeError(f"HTTP {exc.code} ({role})") from None
                errors.append("HTTP " + str(exc.code))
                if exc.code == 429:
                    retry = exc.headers.get("Retry-After", "")
                    delay = int(retry) if retry.isdigit() else min(4 * 2**i, 90)
                    with self.mutex:
                        self.backoff_until = max(self.backoff_until, time.monotonic() + delay)
            except (URLError, TimeoutError, ConnectionError, HTTPException, ssl.SSLError) as exc:
                errors.append(type(exc).__name__)
            except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                detail = str(exc)[:160] if isinstance(exc, ValueError) else type(exc).__name__
                errors.append("invalid: " + detail)
                body["messages"] = [dict(x) for x in msgs]
                body["messages"][0]["content"] += (
                    "\nYour last JSON failed validation: " + detail + ". Return corrected JSON."
                )
            else:
                put(
                    path,
                    dict(
                        input_sha256=identity,
                        actual_request_sha256=digest([self.url, role, body]),
                        result_sha256=digest(value),
                        role=role,
                        attempts=i + 1,
                        errors=errors,
                        result=value,
                        elapsed=round(time.monotonic() - started, 3),
                        **meta,
                    ),
                )
                return value
            if i + 1 < self.attempts:
                self.stop.wait(min(2**i, 20) * random.uniform(0.7, 1.3))
        raise RuntimeError(f"{path}: {errors[-2:]}")
