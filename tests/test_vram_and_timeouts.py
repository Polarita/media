"""Unit tests for v1.4.3 music timeout (60 min) and VRAM flush helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx


class TestDirectorMusicTimeout(unittest.TestCase):
    def test_music_compose_timeout_is_60_minutes(self) -> None:
        import app as director_app

        self.assertEqual(director_app.MUSIC_COMPOSE_TIMEOUT_S, 3600.0)
        calls: list[tuple[str, str, float | None]] = []

        def fake_call_tool(agent_name: str, tool_name: str, params: dict, timeout: float | None = None):
            calls.append((agent_name, tool_name, timeout))
            return {"output_path": "/tmp/fake"}

        class FakeAgent:
            def __init__(self, name: str) -> None:
                self.name = name

            def call_tool(self, tool_name: str, params: dict, timeout: float | None = None):
                return fake_call_tool(self.name, tool_name, params, timeout=timeout)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            proj_dir = td_p / "demo-proj"
            audio_dir = proj_dir / "audio"
            audio_dir.mkdir(parents=True)
            (audio_dir / "music_cue_sheet.json").write_text("{}", encoding="utf-8")

            fake_proj = mock.MagicMock()
            fake_proj.script = mock.MagicMock()
            fake_proj.script.intro.enabled = False
            fake_proj.script.end_credits.enabled = False
            fake_proj.analysis = mock.MagicMock(duration_s=120.0)
            fake_proj.assets = mock.MagicMock()
            fake_proj.assets.intro_mp4 = None
            fake_proj.assets.end_credits_mp4 = None
            fake_proj.assets.narration_wav = None
            fake_proj.model_dump.return_value = {}

            fake_agents = {k: FakeAgent(k) for k in ("composer", "sound", "restorer")}
            with mock.patch.object(director_app, "PROJECTS_DIR", td_p), \
                 mock.patch.object(director_app, "_load_project", return_value=fake_proj), \
                 mock.patch.object(director_app, "_save_project", return_value=fake_proj), \
                 mock.patch.object(director_app, "MCP_AGENTS", fake_agents):
                director_app.api_compose_audio("demo-proj", director_app.ComposeAudioReq(mode="thematic", backend="auto"))

        compose_call = next(c for c in calls if c[0] == "composer" and c[1] == "compose_thematic_score")
        mix_call = next(c for c in calls if c[0] == "sound" and c[1] == "mix_soundtrack")
        self.assertEqual(compose_call[2], 3600.0)
        self.assertEqual(mix_call[2], 600.0)


class TestBrokerFlushVram(unittest.TestCase):
    def test_flush_worker_vram_sends_auth_post(self) -> None:
        import gpu_broker

        broker = gpu_broker.GPUBroker()
        seen: list[tuple[str, str]] = []

        class FakeResp:
            status_code = 200

            def json(self) -> dict:
                return {"flushed": True, "busy": False, "vram_free_mb": 4200}

        class FakeClient:
            def __init__(self, *a, **kw) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a) -> None:
                pass

            def post(self, url: str, headers: dict | None = None):
                seen.append((url, (headers or {}).get("Authorization", "")))
                return FakeResp()

        with mock.patch.object(broker, "read_token", return_value="secret-tok-123"), \
             mock.patch.object(gpu_broker, "WORKER_URLS", ["http://worker.local:6892"]), \
             mock.patch.object(httpx, "Client", FakeClient):
            res = broker.flush_worker_vram()

        self.assertTrue(res["flushed"])
        self.assertEqual(res["vram_free_mb"], 4200)
        self.assertEqual(seen, [("http://worker.local:6892/api/vram/flush", "Bearer secret-tok-123")])

    def test_flush_worker_vram_handles_offline_without_raising(self) -> None:
        import gpu_broker

        broker = gpu_broker.GPUBroker()

        class FailingClient:
            def __init__(self, *a, **kw) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a) -> None:
                pass

            def post(self, url: str, headers: dict | None = None):
                raise httpx.ConnectError("offline")

        with mock.patch.object(broker, "read_token", return_value=""), \
             mock.patch.object(gpu_broker, "WORKER_URLS", ["http://worker.local:6892"]), \
             mock.patch.object(httpx, "Client", FailingClient):
            res = broker.flush_worker_vram()

        self.assertFalse(res["flushed"])
        self.assertIn("error", res)


class TestComposerFlushVram(unittest.TestCase):
    def test_flush_ace_step_vram_sends_auth_post(self) -> None:
        import app as composer_app

        seen: list[tuple[str, str]] = []

        class FakeResp:
            status_code = 200

            def json(self) -> dict:
                return {"flushed": True, "busy": False, "vram_free_mb": 4300}

        class FakeClient:
            def __init__(self, *a, **kw) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a) -> None:
                pass

            def post(self, url: str, headers: dict | None = None):
                seen.append((url, (headers or {}).get("Authorization", "")))
                return FakeResp()

        with mock.patch.object(composer_app, "ACE_STEP_URLS", ["http://ace.local:6893"]), \
             mock.patch.object(composer_app, "_read_ace_token", return_value="tok-ace-999"), \
             mock.patch.object(httpx, "Client", FakeClient):
            res = composer_app._flush_ace_step_vram()

        self.assertTrue(res["flushed"])
        self.assertEqual(seen, [("http://ace.local:6893/vram/flush", "Bearer tok-ace-999")])

    def test_flush_ace_step_vram_handles_offline_without_raising(self) -> None:
        import app as composer_app

        class FailingClient:
            def __init__(self, *a, **kw) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a) -> None:
                pass

            def post(self, url: str, headers: dict | None = None):
                raise httpx.ConnectError("offline")

        with mock.patch.object(composer_app, "ACE_STEP_URLS", ["http://ace.local:6893"]), \
             mock.patch.object(composer_app, "_read_ace_token", return_value=""), \
             mock.patch.object(httpx, "Client", FailingClient):
            res = composer_app._flush_ace_step_vram()

        self.assertFalse(res["flushed"])
        self.assertIn("error", res)


if __name__ == "__main__":
    unittest.main()
