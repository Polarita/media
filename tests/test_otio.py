"""Regression tests for OpenTimelineIO timeline building and plan extraction."""

from __future__ import annotations

import gc
import tempfile
import unittest
from pathlib import Path

from studio_core.otio_builder import build_otio_timeline, extract_render_plan
from studio_core.schemas import ChapterSpec, DirectorScript, EndCreditsSpec, IntroTitleSpec, RenderedAssets


class TestOtioPlanExtraction(unittest.TestCase):
    def _assert_plain_chapters(self, plan: dict) -> None:
        chapters = plan.get("chapters")
        self.assertIs(type(chapters), list)
        self.assertGreaterEqual(len(chapters), 2)
        for ch in chapters:
            self.assertIs(type(ch), dict)
            self.assertIs(type(ch["title"]), str)
            self.assertIs(type(ch["start_s"]), float)
            self.assertIs(type(ch["end_s"]), float)
        self.assertIs(type(plan["title"]), str)
        self.assertIs(type(plan["fps"]), float)
        self.assertIs(type(plan["audio_mode"]), str)
        self.assertIs(type(plan["fade_duration_s"]), float)
        self.assertIs(type(plan["total_duration_s"]), float)

    def test_extract_render_plan_materializes_chapters_no_cards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            otio_file = Path(td) / "no_cards.otio"
            script = DirectorScript(
                title="Test Film",
                year="2026",
                style="modern",
                intro=IntroTitleSpec(enabled=True, style="modern", title="Test Film", subtitle="Sub", year="2026", duration_s=4.0),
                chapters=[
                    ChapterSpec(index=1, start_s=0.0, end_s=30.0, title="Úvod", insert_card=False),
                    ChapterSpec(index=2, start_s=30.0, end_s=60.0, title="Finále", insert_card=False),
                ],
                end_credits=EndCreditsSpec(enabled=True, style="modern", title="Konec", subtitle="End", duration_s=5.0),
            )
            assets = RenderedAssets(
                intro_mp4="/tmp/intro.mp4",
                end_credits_mp4="/tmp/end.mp4",
            )
            build_otio_timeline("test-proj", script, "/tmp/src.mp4", 60.0, 25.0, assets, otio_file)
            plan = extract_render_plan(otio_file)
            gc.collect()
            self._assert_plain_chapters(plan)

    def test_extract_render_plan_materializes_chapters_with_inserted_cards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            otio_file = Path(td) / "with_cards.otio"
            script = DirectorScript(
                title="Svatba Test",
                year="2026",
                style="modern",
                intro=IntroTitleSpec(enabled=True, style="modern", title="Svatba Test", subtitle="Sub", year="2026", duration_s=4.5),
                chapters=[
                    ChapterSpec(index=1, start_s=0.0, end_s=20.0, title="Úvod", insert_card=False),
                    ChapterSpec(index=2, start_s=20.0, end_s=40.0, title="Část 2", insert_card=True, card_duration_s=3.0),
                    ChapterSpec(index=3, start_s=40.0, end_s=60.0, title="Finále", insert_card=True, card_duration_s=3.0),
                ],
                end_credits=EndCreditsSpec(enabled=True, style="modern", title="Konec", subtitle="End", duration_s=6.0),
            )
            assets = RenderedAssets(
                intro_mp4="/tmp/intro.mp4",
                chapter_cards_mp4={"2": "/tmp/ch2.mp4", "3": "/tmp/ch3.mp4"},
                end_credits_mp4="/tmp/end.mp4",
            )
            build_otio_timeline("svatba-test", script, "/tmp/src.mp4", 60.0, 29.968, assets, otio_file)
            plan = extract_render_plan(otio_file)
            gc.collect()
            self._assert_plain_chapters(plan)
            roles = [s["role"] for s in plan["segments"]]
            self.assertIn("intro", roles)
            self.assertIn("chapter_card", roles)
            self.assertIn("end_credits", roles)


if __name__ == "__main__":
    unittest.main()
