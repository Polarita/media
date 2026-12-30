"""Automated unit tests for MusicSupervisor modern prompts and O(1) RAM streaming composer."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import time
import tracemalloc
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "packages" / "studio_core") not in sys.path:
    sys.path.insert(0, str(ROOT / "packages" / "studio_core"))
if str(ROOT / "services" / "agent-composer") not in sys.path:
    sys.path.insert(0, str(ROOT / "services" / "agent-composer"))

from music_supervisor import build_cue_sheet
from studio_core.schemas import MusicCue, MusicCueSheet


class TestMusicSupervisor(unittest.TestCase):
    def test_modern_wedding_cue_sheet_has_no_archival_or_tape_hiss(self) -> None:
        analysis = {
            "duration_s": 1272.0,
            "scenes": [
                {"index": i, "start_s": i * 80.0, "end_s": (i + 1) * 80.0, "is_bw": False, "brightness": 120.0, "mean_chroma": 9.5, "warmth": 2.0, "motion_score": 0.25}
                for i in range(16)
            ],
        }
        script = {
            "title": "2026/05 · svatba Sedlak",
            "year": "2026",
            "treatment_mode": "digital_modern",
            "needs_ai_remaster": False,
            "intro": {"enabled": True, "duration_s": 4.5},
            "chapters": [
                {"index": 1, "start_s": 0.0, "end_s": 220.0, "title": "Úvod"},
                {"index": 2, "start_s": 220.0, "end_s": 1272.0, "title": "Finále"},
            ],
            "end_credits": {"enabled": True, "duration_s": 6.0},
        }
        sheet = build_cue_sheet("2026-05-svatba-sedlak-studio", analysis, script)
        for cue in sheet.cues:
            pl = cue.prompt.lower()
            self.assertNotIn("archival", pl, cue.prompt)
            self.assertNotIn("tape hiss", pl, cue.prompt)
            self.assertNotIn("vintage", pl, cue.prompt)

    def test_archival_1991_mejdan_keeps_retro_style(self) -> None:
        analysis = {
            "duration_s": 429.0,
            "scenes": [
                {"index": 0, "start_s": 0.0, "end_s": 200.0, "is_bw": True, "brightness": 26.0, "mean_chroma": 1.6, "warmth": 0.0, "motion_score": 0.1},
                {"index": 1, "start_s": 200.0, "end_s": 429.0, "is_bw": False, "brightness": 80.0, "mean_chroma": 22.0, "warmth": 12.0, "motion_score": 0.35},
            ],
        }
        script = {
            "title": "1991 · Mejdan",
            "year": "1991",
            "treatment_mode": "archival_restore",
            "needs_ai_remaster": True,
            "intro": {"enabled": True, "duration_s": 4.5},
            "chapters": [
                {"index": 1, "start_s": 0.0, "end_s": 200.0, "title": "Černobílý úvod"},
                {"index": 2, "start_s": 200.0, "end_s": 429.0, "title": "Finále"},
            ],
            "end_credits": {"enabled": True, "duration_s": 6.0},
        }
        sheet = build_cue_sheet("1991-mejdan-studio", analysis, script)
        self.assertTrue(all("early 1990s czech" in c.prompt.lower() for c in sheet.cues))
        self.assertTrue(any("retro" in c.genre.lower() for c in sheet.cues))


class TestStreamingComposer(unittest.TestCase):
    def test_streaming_30min_score_low_memory(self) -> None:
        import soundfile as sf
        spec = importlib.util.spec_from_file_location("agent_composer_app", ROOT / "services" / "agent-composer" / "app.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            old_roots = list(mod.ALLOWED_ROOTS)
            mod.ALLOWED_ROOTS.append(td_p.resolve())
            try:
                cues = [
                    MusicCue(
                        index=i,
                        label=f"Cap {i + 1}",
                        start_s=i * 180.0,
                        end_s=(i + 1) * 180.0,
                        mood="warm cinematic modern",
                        genre="modern romantic cinema",
                        key_signature="G major",
                        bpm=84 + (i % 3) * 6,
                        energy=0.45 + (i % 2) * 0.15,
                        prompt="Instrumental modern cinematic",
                    )
                    for i in range(10)
                ]
                sheet = MusicCueSheet(project_id="test-30min", theme_summary="t", global_key="G major", overall_style="s", cues=cues)
                cs_file = td_p / "music_cue_sheet.json"
                cs_file.write_text(sheet.model_dump_json(indent=2), encoding="utf-8")
                out_wav = td_p / "score.wav"

                tracemalloc.start()
                t0 = time.perf_counter()
                res = mod.tool_compose_thematic_score(
                    project_id="test-30min",
                    cue_sheet_path=str(cs_file),
                    out_path=str(out_wav),
                    backend="synth",
                    target_duration_s=1800.0,
                )
                elapsed = time.perf_counter() - t0
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                peak_mib = peak / (1024 * 1024)
                print(f"\n[BENCH 30min] elapsed={elapsed:.2f}s peak_tracemalloc={peak_mib:.1f} MiB dur={res['duration_s']}s")
                self.assertTrue(out_wav.is_file())
                info = sf.info(str(out_wav))
                self.assertEqual(info.samplerate, 48000)
                self.assertEqual(info.channels, 2)
                self.assertAlmostEqual(info.duration, 1800.0, delta=2.0)
                self.assertLess(peak_mib, 180.0)
            finally:
                mod.ALLOWED_ROOTS[:] = old_roots


if __name__ == "__main__":
    unittest.main()
