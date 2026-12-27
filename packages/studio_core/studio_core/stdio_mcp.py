"""Thread-safe stdio MCP (JSON-RPC 2.0) client for headless ArtCraft CLI engines."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from typing import Any, Optional


class StdioMCPError(RuntimeError):
    """Raised when a stdio MCP subprocess fails or returns an error."""


class StdioMCPClient:
    """Manages a persistent stdio MCP child process (auto-detects newline JSON or Content-Length framing)."""

    def __init__(
        self,
        command: list[str],
        env: Optional[dict[str, str]] = None,
        cwd: Optional[str] = None,
        protocol_version: str = "2024-11-05",
        client_name: str = "kinolab-studio",
        framing: str = "auto",  # auto | ndjson | lsp
    ) -> None:
        self.command = list(command)
        self.env = env
        self.cwd = cwd
        self.protocol_version = protocol_version
        self.client_name = client_name
        self.framing = framing
        self._detected_framing: Optional[str] = None if framing == "auto" else framing
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._lock = threading.Lock()
        self._next_id = 1
        self._stderr_tail: list[str] = []
        self._initialized = False
        self._server_info: dict[str, Any] = {}

    def _start_unlocked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        full_env = os.environ.copy()
        if self.env:
            full_env.update(self.env)
        self._stderr_tail = []
        self._initialized = False
        self._detected_framing = None if self.framing == "auto" else self.framing
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=full_env,
            cwd=self.cwd,
            bufsize=0,
        )
        t = threading.Thread(target=self._drain_stderr, args=(self._proc,), daemon=True)
        t.start()

    def _drain_stderr(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stderr is not None
        for raw in iter(proc.stderr.readline, b""):
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                self._stderr_tail.append(line)
                if len(self._stderr_tail) > 40:
                    self._stderr_tail = self._stderr_tail[-40:]

    def _write_msg_unlocked(self, payload: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        mode = self._detected_framing or "ndjson"
        if mode == "lsp":
            header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
            self._proc.stdin.write(header + body)
        else:
            self._proc.stdin.write(body + b"\n")
        self._proc.stdin.flush()

    def _read_msg_unlocked(self, timeout_s: float) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        result: dict[str, Any] = {}
        err: list[BaseException] = []

        def _reader() -> None:
            try:
                assert self._proc is not None and self._proc.stdout is not None
                while True:
                    line = self._proc.stdout.readline()
                    if not line:
                        tail = " | ".join(self._stderr_tail[-5:])
                        raise StdioMCPError(f"MCP proces ukoncil stdout ({self.command[0]}). stderr: {tail}")
                    stripped = line.strip()
                    if not stripped:
                        continue
                    if stripped.lower().startswith(b"content-length:"):
                        self._detected_framing = "lsp"
                        length = int(stripped.split(b":", 1)[1].strip())
                        while True:
                            hdr = self._proc.stdout.readline()
                            if not hdr or hdr in (b"\r\n", b"\n"):
                                break
                        body = b""
                        while len(body) < length:
                            chunk = self._proc.stdout.read(length - len(body))
                            if not chunk:
                                raise StdioMCPError("Neuplna LSP zprava z MCP procesu")
                            body += chunk
                        result["msg"] = json.loads(body.decode("utf-8"))
                        return
                    if stripped.startswith(b"{"):
                        if self._detected_framing is None:
                            self._detected_framing = "ndjson"
                        result["msg"] = json.loads(stripped.decode("utf-8"))
                        return
                    # Ignore stray non-JSON startup banner lines
            except BaseException as exc:
                err.append(exc)

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        th.join(timeout=timeout_s)
        if th.is_alive():
            self._kill_unlocked()
            raise StdioMCPError(f"MCP timeout ({timeout_s}s) pro {self.command[0]}")
        if err:
            raise StdioMCPError(str(err[0])) from err[0]
        return result["msg"]

    def _kill_unlocked(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        self._initialized = False

    def _ensure_init_unlocked(self, timeout_s: float = 20.0) -> None:
        self._start_unlocked()
        if self._initialized:
            return
        req_id = self._next_id
        self._next_id += 1
        self._write_msg_unlocked(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": self.protocol_version,
                    "capabilities": {},
                    "clientInfo": {"name": self.client_name, "version": "2027.1"},
                },
            }
        )
        deadline = time.monotonic() + timeout_s
        while True:
            rem = max(0.5, deadline - time.monotonic())
            msg = self._read_msg_unlocked(rem)
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise StdioMCPError(f"MCP initialize error: {msg['error']}")
                self._server_info = msg.get("result") or {}
                break
        self._write_msg_unlocked({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
        self._initialized = True

    def request(self, method: str, params: Optional[dict[str, Any]] = None, timeout_s: float = 60.0) -> Any:
        with self._lock:
            self._ensure_init_unlocked(timeout_s=min(30.0, max(10.0, timeout_s)))
            req_id = self._next_id
            self._next_id += 1
            self._write_msg_unlocked({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})
            deadline = time.monotonic() + timeout_s
            while True:
                rem = max(0.5, deadline - time.monotonic())
                msg = self._read_msg_unlocked(rem)
                if msg.get("id") == req_id:
                    if "error" in msg:
                        raise StdioMCPError(f"MCP {method} error: {msg['error']}")
                    return msg.get("result")

    def list_tools(self, timeout_s: float = 30.0) -> list[dict[str, Any]]:
        res = self.request("tools/list", {}, timeout_s=timeout_s)
        return list((res or {}).get("tools") or [])

    def call_tool(self, name: str, arguments: Optional[dict[str, Any]] = None, timeout_s: float = 120.0) -> dict[str, Any]:
        res = self.request("tools/call", {"name": name, "arguments": arguments or {}}, timeout_s=timeout_s)
        return dict(res or {})

    def server_info(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_init_unlocked(timeout_s=20.0)
            return dict(self._server_info)

    def restart(self) -> None:
        with self._lock:
            self._kill_unlocked()

    def close(self) -> None:
        with self._lock:
            self._kill_unlocked()
