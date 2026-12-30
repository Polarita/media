"""Unit tests for agent-master FFmpeg command construction (no anullsrc/-shortest blowup)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import app as master_app


class TestCompileTimelineCommands(unittest.TestCase):
    def _run_with_captured_cmds(self, *, with_mixed_audio: bool, with_music: bool) -> list[list[str]]:
        captured: list[list[str]] = []
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = td_p / "src.mp4"
            src.write_bytes(b"fake")
            out = td_p / "renders" / "out.mp4"
            mixed = td_p / "mixed.m4a"
            if with_mixed_audio:
                mixed.write_bytes(b"fake")
            music = td_p / "music.mp3"
            if with_music:
                music.write_bytes(b"fake")

            plan = {
                "title": "Test",
                "fps": 25.0,
                "audio_mode": "music_cc",
                "fade_duration_s": 0.5,
                "chapters": [{"title": "Intro", "start_s": 0.0, "end_s": 4.0}],
                "total_duration_s": 4.0,
                "segments": [
                    {"name": "Main", "role": "main", "path": str(src), "start_s": 0.0, "duration_s": 4.0, "underwater_strength": 0.0},
                ],
            }

            def fake_run(cmd, *args, **kwargs):
                captured.append(list(cmd))
                # Touch the output file so os.replace succeeds
                if cmd and cmd[0] == "ffmpeg" and cmd[-1].endswith(".mp4"):
                    Path(cmd[-1]).write_bytes(b"ok")
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            with mock.patch.object(master_app, "ALLOWED_ROOTS", [td_p.resolve()]), \
                 mock.patch.object(master_app, "extract_render_plan", return_value=plan), \
                 mock.patch.object(master_app, "_find_music", return_value=music if with_music else None), \
                 mock.patch.object(master_app, "_has_audio_stream", return_value=False), \
                 mock.patch.object(master_app, "tool_qc_verify", return_value={"ok": True}), \
                 mock.patch.object(master_app.subprocess, "run", side_effect=fake_run):
                master_app._compile_timeline(
                    otio_path=str(td_p / "t.otio"),
                    output_path=str(out),
                    width=1920,
                    height=1080,
                    crf=17,
                    preset="fast",
                    mixed_audio_path=str(mixed) if with_mixed_audio else None,
                )
        return captured

    def test_mixed_audio_encodes_video_only_parts_with_4_threads(self) -> None:
        cmds = self._run_with_captured_cmds(with_mixed_audio=True, with_music=False)
        part_cmd = next(c for c in cmds if "part_000.mp4" in c[-1])
        self.assertIn("-an", part_cmd)
        self.assertIn("-threads", part_cmd)
        self.assertEqual(part_cmd[part_cmd.index("-threads") + 1], "4")
        self.assertNotIn("-shortest", part_cmd)
        self.assertFalse(any("anullsrc" in arg for arg in part_cmd))

    def test_silent_fallback_never_uses_shortest(self) -> None:
        cmds = self._run_with_captured_cmds(with_mixed_audio=False, with_music=False)
        part_cmd = next(c for c in cmds if "part_000.mp4" in c[-1])
        self.assertNotIn("-shortest", part_cmd)
        self.assertIn("-threads", part_cmd)
        self.assertEqual(part_cmd[part_cmd.index("-threads") + 1], "4")
        self.assertTrue(any("anullsrc" in arg for arg in part_cmd))
        self.assertIn("-t", part_cmd)


if __name__ == "__main__":
    unittest.main()
