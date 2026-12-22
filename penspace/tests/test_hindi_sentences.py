"""Hindi sentences are cut where they end, and each one sounds like its chapter
(22 Dec 2026). The texts are from the catalogue."""

import json

import numpy as np
import pytest

from penspace import headings
from penspace.audio import assemble
from penspace.chunker import Chunk, chunk_text
from penspace.config import Config
from penspace.normalize import normalize
from penspace.runner import Runner, SummaryJob
from penspace.synth import ChunkAudio


def cut(text):
    return [c.text for c in chunk_text(normalize(text, "Hindi"), language="Hindi")]


class TestCuts:
    def test_a_title_inside_a_sentence_stays_in_it(self):
        assert cut("उनके पास ये अवसर नहीं थे। क्रश इट! में वे समझाते हैं कि यह कैसे होता है।") == [
            "उनके पास ये अवसर नहीं थे।", "क्रश इट में वे समझाते हैं कि यह कैसे होता है।"]
        # Longer than three words: the grammar decides, not the length.
        assert cut("व्हाट हैपन्ड टू यू? के विचारों का असर तब दिखाई देता है।") == [
            "व्हाट हैपन्ड टू यू के विचारों का असर तब दिखाई देता है।"]
        # No postposition after it: still not left alone.
        assert cut("क्रश इट! उस दौर में लिखी गई थी।") == ["क्रश इट! उस दौर में लिखी गई थी।"]

    def test_the_opening_title_is_read_as_a_name(self):
        assert cut("क्रश इट!। गैरी वायनेरचुक द्वारा लिखित।\n\nपरिचय।") == [
            "क्रश इट।", "गैरी वायनेरचुक द्वारा लिखित।", "परिचय।"]
        assert cut("हू मूव्ड माई चीज़?। स्पेंसर जॉनसन द्वारा लिखित।")[0] == "हू मूव्ड माई चीज़।"

    @pytest.mark.parametrize("text", [
        '"हम किसे हरा सकते हैं?" के बजाय वह पूछता है कि क्या संभव है।',
        'यह सवाल अब "मैं क्या महसूस करता हूँ?" नहीं, बल्कि "प्रणाली क्या जानती है?" है।',
        'वे "यह काम मेरे बारे में क्या बताता है?" से बदलकर "आज इसे मुझसे क्या चाहिए?" हो जाता है।',
        "केवल 'कोई मेरी मदद करो!' चिल्लाने के बजाय किसी एक व्यक्ति से कहें।",
        '"आपकी मृत्यु पर कौन रोएगा?" यह नहीं पूछता कि कितने लोग प्रशंसा करेंगे।',
    ])
    def test_a_quoted_question_inside_a_sentence_stays_in_it(self, text):
        assert len(cut(text)) == 1

    def test_real_sentences_are_still_separate(self):
        assert len(cut("क्या वे दोबारा आते हैं? क्या वे इसका इस्तेमाल करते हैं? जवाब यहीं है।")) == 3
        assert len(cut('वह पूछता है, "मैं आगे कैसे बढ़ सकता हूँ?" यह सवाल दिशा बदल देता है।')) == 2
        # "पर" after a question is "but": the question keeps its mark.
        assert "?" in cut("क्या यह हमेशा के लिए सच रहता है? पर यह आसान नहीं है।")[0]

    def test_a_long_sentence_is_cut_near_its_middle_with_a_short_pause(self):
        clause = "वे बताते हैं कि यह विचार हर बार नए ढंग से सामने आता है"
        chunks = chunk_text(", ".join([clause] * 6) + "। अगला वाक्य यहाँ है।", language="Hindi")
        assert [c.mid_sentence for c in chunks] == [True, False, False]
        assert min(len(c.text) for c in chunks[:2]) > 100
        audios = [ChunkAudio(c.index, np.ones(2400, dtype=np.float32) * 0.3, 24000, False) for c in chunks]
        _, _, t = assemble(audios, chunks, Config().paced_for("Hindi"))
        assert t[1].start - t[0].end == pytest.approx(0.2, abs=0.01)
        assert t[2].start - t[1].end == pytest.approx(0.5, abs=0.01)

    def test_a_short_first_sentence_after_the_heading_is_body(self):
        chunks = chunk_text("अंतर्दृष्टि पाँच में से एक।\n\nसिर्फ़ तीन बचे हैं।\n\nबाकी बात यह है।", language="Hindi")
        assert [c.is_heading for c in chunks] == [True, False, False]

    def test_english_is_cut_as_before(self):
        got = chunk_text("Crush It! explains the idea. It works.", language="English")
        assert [c.text for c in got] == ["Crush It!", "explains the idea.", "It works."]


class TestText:
    def test_initials_lose_their_dots(self):
        assert normalize("एंड्रू एस. ग्रोव और जे. के. रोलिंग आए।", "Hindi") == "एंड्रू एस ग्रोव और जे के रोलिंग आए।"

    def test_symbols_are_spoken(self):
        assert normalize("प्रतिभा × प्रयास = कौशल", "Hindi") == "प्रतिभा गुणा प्रयास बराबर कौशल"
        assert normalize("20/20/20 फ़ॉर्मूला", "Hindi") == "बीस बीस बीस फ़ॉर्मूला"
        assert normalize("एवरीथिंग इज़ फ़*क्ट", "Hindi") == "एवरीथिंग इज़ फ़क्ट"


BODY = headings.Voice(rate=10.0, pitch_range=70.0, longest_pause=0.3, pitch=110.0)


class TestOffVoice:
    def test_what_counts(self):
        def v(**k):
            return headings.Voice(**{**BODY.__dict__, **k})
        assert headings.off_voice(v(), BODY) == ""
        assert headings.off_voice(v(pitch=130.0, rate=12.0), BODY) == ""  # expressive, not odd
        assert "pitch" in headings.off_voice(v(pitch=213.0), BODY)  # the "क्रश इट!" that was heard
        assert "speed" in headings.off_voice(v(rate=6.8), BODY)
        assert "silence" in headings.off_voice(v(longest_pause=1.4), BODY)
        assert headings.off_voice(None, BODY) == "no speech"
        assert headings.off_voice(v(), BODY, truncated=True) == "cut off"


class TestBodyCheck:
    """A tone stands in for the voice: its frequency is the pitch."""

    TEXT = "\n\n".join(["अंतर्दृष्टि पाँच में से एक।"] + [
        f"यह इस अध्याय का {n} वाक्य है और इसकी लंबाई सामान्य वाक्यों जैसी ही रखी गई है।"
        for n in ("पहला", "दूसरा", "तीसरा", "चौथा", "पाँचवाँ", "छठा")])

    def render(self, tmp_path, monkeypatch, bad_text="तीसरा", cure=True, truncated=False, heading_takes=0, **cfg):
        pytest.importorskip("librosa")
        calls = []

        class Engine:
            decode_seconds = 0.0
            def continuation_cache(self, wav_path, text):
                return {"continues": text}
            def iter_synthesize(self, texts, indices, seed=None, speaker=None, language=None, prompt_cache=None):
                for text, i in zip(texts, indices):
                    calls.append((text, prompt_cache))
                    odd = bad_text in text and not (prompt_cache and cure)
                    t = np.arange(int(24000 * len(text) / 15)) / 24000
                    hz = 230 if odd and not truncated else 115
                    yield ChunkAudio(i, (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32), 24000, odd and truncated)

        monkeypatch.setattr("penspace.runner.audio_mod.encode", lambda wav, sr, path, *a, **k: path.write_bytes(b"x"))
        runner = Runner(Config(qa_enabled=False, voxcpm_speech_rate=1.0, voxcpm_heading_takes=heading_takes,
                               voxcpm_heading_max_tempo=1.0, **cfg), tmp_path)
        runner._voxcpm = Engine()
        result = runner.render(SummaryJob(id="c", text=self.TEXT, language="Hindi"))
        return result, json.loads(result.timing_path.read_text()), calls

    def test_an_odd_sentence_is_generated_again_from_its_neighbour(self, tmp_path, monkeypatch):
        result, timing, calls = self.render(tmp_path, monkeypatch)
        (index, check), = timing["voice_checks"].items()
        assert index == "3" and "pitch +12" in check["was"] and check["left"] == "" and check["takes"] == 3
        again = [c for c in calls if c[1]]
        assert len(again) == 3 and all("दूसरा" in c[1]["continues"] for c in again)
        assert result.failed_chunks == []

    def test_one_that_stays_odd_is_recorded_and_still_published(self, tmp_path, monkeypatch):
        result, timing, _ = self.render(tmp_path, monkeypatch, cure=False)
        assert "pitch" in timing["voice_checks"]["3"]["left"] and timing["voice_checks"]["3"]["takes"] == 6
        assert result.failed_chunks == []

    def test_a_cut_off_sentence_is_never_published_silently(self, tmp_path, monkeypatch):
        result, _, _ = self.render(tmp_path, monkeypatch, cure=False, truncated=True)
        assert result.failed_chunks == [3]
        assert not (result.audio_path.parent / "chunks" / "0003.wav").exists()
        # Asked for again, it is rendered again — not "already rendered", which
        # would hand the refused audio back as good.
        result, _, _ = self.render(tmp_path, monkeypatch, cure=False, truncated=True)
        assert result.failed_chunks == [3] and not result.skipped
        result, timing, _ = self.render(tmp_path, monkeypatch, bad_text="नहीं है")
        assert result.failed_chunks == [] and "failed_chunks" not in timing
        assert self.render(tmp_path, monkeypatch)[0].skipped

    def test_a_cut_off_heading_is_reported_too(self, tmp_path, monkeypatch):
        result, _, _ = self.render(tmp_path, monkeypatch, bad_text="अंतर्दृष्टि", cure=False, truncated=True)
        assert result.failed_chunks == [0]

    def test_cut_off_sentences_are_reported_with_the_check_off(self, tmp_path, monkeypatch):
        result, _, _ = self.render(tmp_path, monkeypatch, cure=False, truncated=True, voxcpm_body_takes=0)
        assert result.failed_chunks == [3]

    def test_a_heading_never_carries_on_from_a_cut_off_sentence(self, tmp_path, monkeypatch):
        # The first body sentence, the usual choice, has no file to carry on from.
        result, timing, _ = self.render(tmp_path, monkeypatch, bad_text="पहला", cure=False, truncated=True,
                                        heading_takes=2)
        assert timing["header_lines"]["0"]["continued_from"] == 2 and result.failed_chunks == [1]

    def test_a_good_chapter_costs_nothing_and_off_means_off(self, tmp_path, monkeypatch):
        _, timing, calls = self.render(tmp_path / "a", monkeypatch, bad_text="नहीं है")
        assert "voice_checks" not in timing and len(calls) == 7
        _, timing, calls = self.render(tmp_path / "b", monkeypatch, voxcpm_body_takes=0)
        assert "voice_checks" not in timing and len(calls) == 7


def test_a_chapter_cut_differently_never_reuses_old_sentences(tmp_path):
    runner = Runner(Config(), tmp_path)
    one, two = [Chunk(0, "एक दो।", True)], [Chunk(0, "एक", False), Chunk(1, "दो।", True)]
    assert runner._render_id("एक दो।", "Hindi", one) != runner._render_id("एक दो।", "Hindi", two)
    assert runner._render_id("One.", "English", one) == runner._render_id("One.", "English", two)
