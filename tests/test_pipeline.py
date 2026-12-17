"""python -m unittest discover tests   (needs ffmpeg; no API keys, no browser, no network)"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("NO_MODEL_DOWNLOAD", "1")
os.environ.setdefault("VIDEO_ENCODER", "libx264")

from agents import analyst, campaign_submitter, llm_router, media, publisher, visual_director  # noqa: E402
from agents.compliance import ComplianceSpec, Term, enforce_caption, missing_spoken  # noqa: E402
from agents.editor import render_clip  # noqa: E402
from agents.framing import layout_for_shot  # noqa: E402
from agents.llm_router import LLMUnavailable  # noqa: E402
from agents.state import Manifest  # noqa: E402
import main  # noqa: E402
from agents import source_resolver  # noqa: E402


def words(text, start=0.0, step=0.5):
    return [{"word": w, "start": start + i * step, "end": start + i * step + 0.4} for i, w in enumerate(text.split())]


SPEC = ComplianceSpec(spoken_terms=[Term(term="Perplexity")], caption_phrases=["gotta try this"],
                      allow_creator_credit=False)


class Rules(unittest.TestCase):
    def test_spoken_terms_tolerate_transcription_slips(self):
        self.assertEqual(missing_spoken(SPEC, words("we love perplexty's answers")), [])
        self.assertEqual(missing_spoken(SPEC, words("we love search")), ["Perplexity"])

    def test_caption_is_forced_compliant(self):
        out = enforce_caption("Nice.\nCredit: Clip Farm\nhi @someone", SPEC, ["#shorts"])
        self.assertIn("gotta try this", out)
        self.assertNotIn("Clip Farm", out)
        self.assertNotIn("@someone", out)

    def test_missing_brand_is_stitched_even_before_a_long_sentence(self):
        w = words("I use Perplexity daily.") + words("filler " * 70, start=2.2)
        sentences = [{"text": "a", "start": 0.0, "end": 1.9}, {"text": "b", "start": 2.2, "end": 37.0}]
        clip = analyst.PlannedClip(title="t", segments=[{"start": 14, "end": 30}])
        good, why = analyst.validate([clip], w, sentences, SPEC, 40.0)
        self.assertEqual(len(good), 1, why)
        self.assertLess(good[0]["segments"][0]["start"], 1)


class Framing(unittest.TestCase):
    def test_three_boxes_never_bleed(self):
        faces = [(x, 0.4, 0.09, 0.2) for x in (0.167, 0.5, 0.833)]
        layout = layout_for_shot(faces, 1920, 1080, {"layout_mode": "split_screen_2person", "bottom_x_pct": 0.17})
        self.assertEqual(layout["kind"], "split")
        for w, _, x, _ in layout["rects"]:
            self.assertLessEqual(w, 642)
            self.assertGreaterEqual(x, 0)

    def test_no_faces_keeps_the_whole_frame(self):
        self.assertEqual(layout_for_shot([], 1920, 1080, {})["kind"], "fit")


class Media(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def make(self, name, size, audio, extra=()):
        path = self.tmp / name
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=24:d=12"]
        if audio:
            cmd += ["-f", "lavfi", "-i", "sine=d=12"]
        media.run([*cmd, *extra, "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)])
        return path

    def check(self, source):
        out = self.tmp / "out.mp4"
        info = render_clip(source, [{"start": 6, "end": 10}, {"start": 0, "end": 5}], words("a b c d e f g h"),
                           {"layout_mode": "single_center"}, out, self.tmp / "render")
        probe = media.probe(out)
        self.assertEqual((probe["width"], probe["height"]), (1080, 1920))
        self.assertTrue(probe["has_audio"])
        self.assertAlmostEqual(probe["duration"], info["duration"], delta=0.2)

    def test_cut_off_file_is_detected(self):
        good = self.make("g.mp4", "640x360", audio=True, extra=["-movflags", "+faststart"])
        self.assertTrue(media.is_complete(good))
        data = good.read_bytes()
        cut = self.tmp / "cut.mp4"
        for keep in (0.2, 0.6, 0.95, 0.999):
            cut.write_bytes(data[: int(len(data) * keep)])
            self.assertFalse(media.is_complete(cut), keep)

    def test_timeout_moves_to_the_next_model_at_once(self):
        calls = []

        def slow(model, *args):
            calls.append(model)
            if model == "a":
                raise TimeoutError("The read operation timed out")
            return "ok"
        llm_router._open_until.clear()
        with mock.patch.object(llm_router, "_gemini", side_effect=slow):
            llm_router.generate("x", models=["a", "b"])
        llm_router._open_until.clear()
        self.assertEqual(calls, ["a", "b"])

    def test_landscape_without_audio(self):
        self.check(self.make("a b.mp4", "1280x720", audio=False))

    def test_portrait(self):
        self.check(self.make("p.mp4", "720x1280", audio=True))

    def test_square_variable_frame_rate(self):
        self.check(self.make("v.mp4", "720x720", audio=True,
                             extra=["-vf", "select='not(mod(n,3))+lt(n,90)'", "-fps_mode", "vfr"]))

    def test_qa_defers_when_vision_is_down(self):
        out = self.tmp / "clip.mp4"
        media.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1080x1920:r=30:d=3", str(out)])
        with mock.patch.object(visual_director, "generate", side_effect=LLMUnavailable("503")):
            result = visual_director.verify_rendered_clip({}, out, {"duration": 3.0})
        self.assertEqual(result["verdict"], "defer")


class Publishing(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "profile" / "Default").mkdir(parents=True)
        self.manifest = Manifest(self.tmp)
        self.manifest.clips["x"] = {"file": str(self.tmp / "x.mp4"), "publish": {}, "source_fp": "s",
                                    "segments": [{"start": 0, "end": 30}],
                                    "copy": {"youtube_title": "t", "youtube_description": "d"}}
        self.quota = mock.Mock(allowed=mock.Mock(return_value=True))

    def publish(self, upload):
        with mock.patch.object(publisher, "sync_playwright"), mock.patch.object(publisher.time, "sleep"), \
                mock.patch.object(publisher, "_upload_youtube_short", side_effect=upload) as m:
            publisher.publish_clips(self.manifest, ["x"], ["youtube"], self.quota, profile_dir=self.tmp / "profile")
        return m.call_count

    def test_failure_after_publish_click_is_never_retried(self):
        def crash(*a, on_commit):
            on_commit()
            raise TimeoutError("no confirmation")
        self.publish(crash)
        self.assertEqual(self.manifest.clips["x"]["publish"]["youtube"]["status"], "unknown")
        self.assertEqual(self.publish(crash), 0)
        self.assertTrue(self.manifest.overlaps_posted("s", [{"start": 2, "end": 31}], "new-id"))

    def test_failure_before_the_click_is_retried(self):
        self.publish(RuntimeError("selector"))
        self.assertEqual(self.publish(lambda *a, on_commit: "https://youtube.com/shorts/abcdefghijk"), 1)
        self.assertEqual(len(self.manifest.published_records()), 1)

    def test_old_pipeline_urls_are_not_resubmitted(self):
        out = self.tmp / "old"
        out.mkdir()
        (out / "published_clips.json").write_text(json.dumps([{"urls": {"youtube": "u"}}]))
        self.assertEqual(Manifest(out).published_records(), [])


class Disclosure(unittest.TestCase):
    def test_missing_checkbox_does_not_stop_the_upload(self):
        with mock.patch.object(publisher, "_declare_paid_promotion", side_effect=RuntimeError("no box")), \
                mock.patch.object(publisher, "_set_yt_textbox_text") as typed:
            publisher._disclose_paid_promotion(mock.Mock(), mock.Mock(), "My clip #shorts")
        self.assertEqual(typed.call_args.args[2], "#ad\nMy clip #shorts")


class Loop(unittest.TestCase):
    def test_loop_moves_on_and_a_failing_campaign_does_not_stop_it(self):
        rounds = [[{"campaign_url": "https://c/campaigns/a"}, {"campaign_url": "https://c/campaigns/b"}],
                  [{"campaign_url": "https://c/campaigns/c"}], []]
        args = mock.Mock(auto_publish=False, dry_run=False, loop=True, limit=4, wait_minutes=1)
        done = []

        def process(brief, _):
            done.append(main.campaign_id(brief))
            if done[-1] == "a":
                raise RuntimeError("boom")

        with mock.patch("agents.campaign_scout.scout_campaigns", side_effect=rounds), \
                mock.patch.object(main, "process_campaign", side_effect=process), \
                mock.patch.object(main.time, "sleep", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                main.run(args)
        self.assertEqual(done, ["a", "b", "c"])

    def test_search_footage_is_refused(self):
        work = Path(tempfile.mkdtemp())
        with mock.patch.object(source_resolver, "_extract_yt_candidates") as search:
            with self.assertRaisesRegex(RuntimeError, "not guessing"):
                source_resolver.resolve_source({"campaign_name": "Tyr"}, work)
        search.assert_not_called()


class Submitting(unittest.TestCase):
    def submit(self, before, after):
        body = mock.Mock(inner_text=mock.Mock(side_effect=[before] + [after] * 20))
        frame = mock.MagicMock(url="https://x")
        control = mock.MagicMock()
        control.count.return_value = 1
        control.first.is_visible.return_value = True
        url_input = mock.MagicMock()
        url_input.count.return_value = 1
        url_input.first.is_visible.return_value = True  # the form stays open
        frame.get_by_role.return_value = control
        frame.locator.side_effect = lambda sel: body if sel == "body" else url_input
        page = mock.MagicMock(frames=[frame])
        with mock.patch.object(campaign_submitter, "ROOT", Path(tempfile.mkdtemp())):
            return campaign_submitter._submit_single_url(page, "u", "youtube", "p")

    def test_words_already_on_the_page_do_not_count(self):
        with self.assertRaisesRegex(RuntimeError, "No confirmation"):
            self.submit("pending review duplicate", "pending review duplicate")

    def test_new_confirmation_counts(self):
        self.assertTrue(self.submit("form", "submission received"))


if __name__ == "__main__":
    unittest.main()
