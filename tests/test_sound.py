"""Unit tests for agent-sound streaming Foley generation."""

from __future__ import annotations

import tempfile
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

import soundfile as sf

import app as sound_app


class TestStreamingFoley(unittest.TestCase):
    def _run_foley(self, style: str, duration_s: float = 1800.0) -> tuple[dict, sf._SoundFileInfo, int]:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / f"foley_{style}.wav"
            with mock.patch.object(sound_app, "ALLOWED_ROOTS", [Path(td).resolve()]), \
                 mock.patch.object(sound_app, "MMAUDIO_URL", ""):
                tracemalloc.start()
                try:
                    res = sound_app.tool_generate_foley(
                        project_id="test-proj",
                        duration_s=duration_s,
                        out_path=str(out_path),
                        style=style,
                    )
                    _, peak_bytes = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                info = sf.info(str(out_path))
                return res, info, peak_bytes

    def test_modern_1800s_low_memory(self) -> None:
        res, info, peak = self._run_foley("modern", 1800.0)
        peak_mib = peak / (1024 * 1024)
        self.assertEqual(res["engine"], "local_room_tone")
        self.assertEqual(info.samplerate, 48000)
        self.assertEqual(info.channels, 2)
        self.assertAlmostEqual(info.duration, 1800.0, delta=0.05)
        self.assertLess(peak_mib, 50.0, f"Peak memory too high: {peak_mib:.1f} MiB")

    def test_retro8mm_1800s_low_memory(self) -> None:
        res, info, peak = self._run_foley("retro8mm", 1800.0)
        peak_mib = peak / (1024 * 1024)
        self.assertEqual(res["engine"], "local_8mm_foley_bed")
        self.assertEqual(info.samplerate, 48000)
        self.assertEqual(info.channels, 2)
        self.assertAlmostEqual(info.duration, 1800.0, delta=0.05)
        self.assertLess(peak_mib, 50.0, f"Peak memory too high: {peak_mib:.1f} MiB")


if __name__ == "__main__":
    unittest.main()
