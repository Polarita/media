"""Single-flight GPU worker broker with non-blocking health cache for wendyho-pc ↔ fulnek."""

from __future__ import annotations

import base64
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

import httpx

WORKER_URLS = [
    u.strip().rstrip("/")
    for u in os.environ.get("KINOLAB_WORKER_URLS", "http://10.0.1.28:6892,http://100.73.176.79:6892").split(",")
    if u.strip()
]
WORKER_TOKEN_PATH = Path(os.environ.get("KINOLAB_WORKER_TOKEN_PATH", "/secrets/worker-token"))


class GPUBroker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[str, Any] = {"ts": 0.0, "data": None, "url": None}
        self._refreshing = False
        self.gpu_mutex = threading.Semaphore(1)

    def read_token(self) -> str:
        try:
            if WORKER_TOKEN_PATH.is_file():
                return WORKER_TOKEN_PATH.read_text(encoding="utf-8").strip()
        except Exception:
            pass
        return ""

    def request(
        self,
        method: str,
        path: str,
        payload: Optional[dict[str, Any]] = None,
        timeout: float = 2.0,
        base_url: Optional[str] = None,
    ) -> tuple[str, dict[str, Any]]:
        token = self.read_token()
        with self._lock:
            last_url = self._cache.get("url")
        if base_url:
            urls = [base_url.rstrip("/")]
        else:
            urls = ([last_url] if last_url in WORKER_URLS else []) + [u for u in WORKER_URLS if u != last_url]
        last_err: Exception = RuntimeError("No worker URL configured")
        for url in urls:
            headers: dict[str, str] = {}
            if token:
                headers["Authorization"] = f"Bearer {token}"
            data = None
            if payload is not None:
                data = json.dumps(payload).encode("utf-8")
                headers["Content-Type"] = "application/json"
            req = urllib.request.Request(f"{url}{path}", data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return url, json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"Worker HTTP {e.code}: {detail}")
            except Exception as e:
                last_err = e
        raise last_err

    def trigger_refresh_bg(self) -> None:
        with self._lock:
            if self._refreshing:
                return
            self._refreshing = True

        def _bg() -> None:
            try:
                self.health(force=True)
            except Exception:
                pass
            finally:
                with self._lock:
                    self._refreshing = False

        threading.Thread(target=_bg, daemon=True, name="gpu-broker-health").start()

    def health(self, force: bool = False, non_blocking: bool = False) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            if not force and self._cache["data"] is not None and (now - self._cache["ts"] < 10.0):
                return self._cache["data"]
            cached = self._cache["data"] if non_blocking else None
        if non_blocking:
            self.trigger_refresh_bg()
            if cached is not None:
                return cached
            return {"online": False, "url": None, "gpu": None, "token_configured": bool(self.read_token()), "pending": True}

        tok_ok = bool(self.read_token())
        try:
            url, d = self.request("GET", "/api/health", timeout=2.0)
            info = {
                "online": True,
                "url": url,
                "worker": d.get("worker", "wendyho-pc"),
                "gpu": d.get("gpu", "NVIDIA"),
                "vram_free_mb": d.get("vram_free_mb"),
                "vram_total_mb": d.get("vram_total_mb"),
                "models": d.get("models", {}),
                "active_jobs": d.get("active_jobs", 0),
                "supports_http_chunks": bool(d.get("supports_http_chunks", False)),
                "contract_version": int(d.get("contract_version", 1)),
                "token_configured": tok_ok,
            }
            with self._lock:
                self._cache = {"ts": time.time(), "data": info, "url": url}
            return info
        except Exception as e:
            try:
                url, jdata = self.request("GET", "/api/jobs", timeout=1.5)
                prev = self._cache.get("data") or {}
                active = sum(1 for j in jdata.get("jobs", []) if j.get("status") in ("queued", "running"))
                info = {
                    "online": True,
                    "url": url,
                    "worker": prev.get("worker") or "wendyho-pc",
                    "gpu": prev.get("gpu") or "NVIDIA GeForce GTX 1060 6GB",
                    "vram_free_mb": None,
                    "vram_total_mb": prev.get("vram_total_mb") or 6144,
                    "models": prev.get("models") or {},
                    "active_jobs": active,
                    "supports_http_chunks": bool(prev.get("supports_http_chunks", False)),
                    "contract_version": int(prev.get("contract_version", 1)),
                    "busy_health_fallback": True,
                    "token_configured": tok_ok,
                }
                with self._lock:
                    self._cache = {"ts": time.time(), "data": info, "url": url}
                return info
            except Exception:
                pass
            info = {"online": False, "url": None, "gpu": None, "token_configured": tok_ok, "error": str(e)[:120]}
            with self._lock:
                self._cache["ts"] = time.time()
                self._cache["data"] = info
            return info


    def upload_chunk_job(
        self,
        src_path: Path,
        params: dict[str, Any],
        base_url: str,
        timeout: float = 180.0,
    ) -> dict[str, Any]:
        token = self.read_token()
        params_b64 = base64.b64encode(json.dumps(params or {}).encode("utf-8")).decode("ascii")
        headers: dict[str, str] = {
            "Content-Type": "application/octet-stream",
            "X-KinoLab-Filename": src_path.name,
            "X-KinoLab-Params": params_b64,
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"

        def _iter_file():
            with src_path.open("rb") as f:
                while True:
                    buf = f.read(1024 * 1024)
                    if not buf:
                        break
                    yield buf

        url = f"{base_url.rstrip('/')}/api/jobs/upload"
        with httpx.Client(timeout=httpx.Timeout(timeout, connect=10.0)) as client:
            r = client.post(url, headers=headers, content=_iter_file())
            r.raise_for_status()
            return r.json()

    def download_job_output(
        self,
        job_id: str,
        dst_path: Path,
        base_url: str,
        timeout: float = 180.0,
    ) -> int:
        token = self.read_token()
        headers: dict[str, str] = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        tmp_path = dst_path.with_name(dst_path.name + ".dl.tmp")
        tmp_path.unlink(missing_ok=True)
        url = f"{base_url.rstrip('/')}/api/jobs/{job_id}/output"
        total = 0
        try:
            with httpx.Client(timeout=httpx.Timeout(timeout, connect=10.0)) as client:
                with client.stream("GET", url, headers=headers) as r:
                    r.raise_for_status()
                    with tmp_path.open("wb") as f:
                        for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                                total += len(chunk)
            os.replace(str(tmp_path), str(dst_path))
            return total
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def delete_job_files(
        self,
        job_id: str,
        base_url: str,
        timeout: float = 10.0,
    ) -> None:
        token = self.read_token()
        headers: dict[str, str] = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        url = f"{base_url.rstrip('/')}/api/jobs/{job_id}/files"
        try:
            with httpx.Client(timeout=httpx.Timeout(timeout, connect=5.0)) as client:
                client.delete(url, headers=headers)
        except Exception:
            pass

    def flush_worker_vram(
        self,
        base_url: Optional[str] = None,
        timeout: float = 10.0,
    ) -> dict[str, Any]:
        token = self.read_token()
        headers: dict[str, str] = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        with self._lock:
            last_url = self._cache.get("url")
        if base_url:
            urls = [base_url.rstrip("/")]
        else:
            urls = ([last_url] if last_url in WORKER_URLS else []) + [u for u in WORKER_URLS if u != last_url]
        last_err: Exception = RuntimeError("No worker URL configured")
        for url in urls:
            try:
                with httpx.Client(timeout=httpx.Timeout(timeout, connect=4.0)) as client:
                    r = client.post(f"{url}/api/vram/flush", headers=headers)
                    if r.status_code == 200:
                        data = r.json()
                        if isinstance(data, dict):
                            data["url"] = url
                            return data
                        return {"flushed": True, "url": url}
                    last_err = RuntimeError(f"HTTP {r.status_code}")
            except Exception as e:
                last_err = e
        return {"flushed": False, "error": str(last_err)}
