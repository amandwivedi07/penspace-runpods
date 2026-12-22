"""Hindi narration: numbers, sentences, engine choice, render identity.

Hindi goes to VoxCPM2 because Qwen3-TTS cannot speak it. Everything here runs
without a GPU, torch or the voxcpm package: the engine is faked where one is
needed.

    pip install pytest numpy num2words soundfile && pytest penspace/tests -q
"""

import numpy as np
import pytest

from penspace import normalize_hi
from penspace.chunker import chunk_text, split_sentences
from penspace.config import Config
from penspace.normalize import normalize
from penspace.runner import Runner, SummaryJob
from penspace.synth import ChunkAudio
from penspace.voxcpm_synth import VoxCPMSynthesizer, check_reference, max_len_for, prompt_args


class TestHindiNumbers:
    @pytest.mark.parametrize("n, words", [
        (0, "शून्य"), (5, "पाँच"), (21, "इक्कीस"), (99, "निन्यानबे"),
        (100, "एक सौ"), (105, "एक सौ पाँच"), (999, "नौ सौ निन्यानबे"),
        (1000, "एक हज़ार"), (2024, "दो हज़ार चौबीस"),
        (100000, "एक लाख"), (2500000, "पच्चीस लाख"), (10**7, "एक करोड़"),
        (1234567890, "एक अरब तेईस करोड़ पैंतालीस लाख सड़सठ हज़ार आठ सौ नब्बे"),
    ])
    def test_cardinals_use_the_indian_system(self, n, words):
        assert normalize_hi.cardinal(n) == words

    def test_years_are_read_as_hindi_speakers_read_them(self):
        assert normalize_hi.year(1984) == "उन्नीस सौ चौरासी"
        assert normalize_hi.year(1900) == "उन्नीस सौ"
        assert normalize_hi.year(2014) == "दो हज़ार चौदह"

    def test_devanagari_digits_are_numbers_too(self):
        assert normalize("कुल ५ नियम।", "Hindi") == "कुल पाँच नियम।"

    @pytest.mark.parametrize("text, spoken", [
        # Shapes measured in the catalogue's own Hindi.
        ("20 वीं सदी में।", "बीसवीं सदी में।"),
        ("21वीं सदी।", "इक्कीसवीं सदी।"),
        ("वे (1864-1912) तक जीवित रहे।", "वे (अठारह सौ चौंसठ से उन्नीस सौ बारह तक) तक जीवित रहे।"),
        ("2014 में।", "दो हज़ार चौदह में।"),
        ("99% लोग।", "निन्यानबे प्रतिशत लोग।"),
        ("$20K का निवेश।", "बीस हज़ार डॉलर का निवेश।"),
        ("₹500 खर्च।", "पाँच सौ रुपये खर्च।"),
        ("वेब 3.0 आया।", "वेब तीन दशमलव शून्य आया।"),
        ("10,00,000 पाठक।", "दस लाख पाठक।"),
        ("2x तेज़।", "दो गुना तेज़।"),
        ("40+ किताबें।", "चालीस से अधिक किताबें।"),
        ("1500 कैलोरी।", "पंद्रह सौ कैलोरी।"),
    ])
    def test_numbers_in_hindi_text(self, text, spoken):
        assert normalize(text, "Hindi") == spoken

    @pytest.mark.parametrize("text, spoken", [
        # Review findings, 30 Nov 2026.
        ("1984, जब वह आए।", "उन्नीस सौ चौरासी, जब वह आए।"),     # the comma (pause) survives
        ("1, 2 और 3।", "एक, दो और तीन।"),
        ("(1864, 1912)", "(अठारह सौ चौंसठ, उन्नीस सौ बारह)"),
        ("₹500 करोड़ का सौदा।", "पाँच सौ करोड़ रुपये का सौदा।"),  # the unit after the scale word
        ("₹2 लाख।", "दो लाख रुपये।"),
        ("$5 billion की कंपनी।", "पाँच बिलियन डॉलर की कंपनी।"),
        ("₹500 करोड़पति", "पाँच सौ रुपये करोड़पति"),              # not a scale word
        ("1,984 लोग।", "एक हज़ार नौ सौ चौरासी लोग।"),             # a grouped number is not a year
        ("4 वें दिन।", "चौथे दिन।"),                                # irregular ordinals
        ("6 वीं बार।", "छठी बार।"),
        ("1 वाँ।", "पहला।"),
        ("2वीं।", "दूसरी।"),
        ("5 वे लोग।", "पाँच वे लोग।"),                             # "they", not an ordinal
    ])
    def test_review_cases(self, text, spoken):
        assert normalize(text, "Hindi") == spoken

    def test_numbers_glued_to_latin_letters_are_left_alone(self):
        assert normalize("B2B और MP3।", "Hindi") == "B2B और MP3।"


class TestHindiText:
    def test_abbreviations_are_spoken_in_hindi_not_english(self):
        out = normalize("डॉ. स्मिथ & प्रो. शर्मा।", "Hindi")
        assert out == "डॉक्टर स्मिथ और प्रोफ़ेसर शर्मा।"
        assert "Doctor" not in out and " and " not in out

    def test_english_rules_never_run_on_hindi(self):
        # "St." would become "Saint" and 1984 "nineteen eighty-four".
        out = normalize("1984 में St. लिखा था।", "Hindi")
        assert "nineteen" not in out and "Saint" not in out

    def test_the_language_code_works_as_well_as_the_name(self):
        assert normalize("5 नियम।", "hi") == normalize("5 नियम।", "Hindi")

    def test_paragraphs_survive(self):
        assert normalize("पहला।\n\nदूसरा।", "Hindi") == "पहला।\n\nदूसरा।"


class TestHindiSentences:
    def test_the_danda_ends_a_sentence(self):
        assert split_sentences("यह पहला है। यह दूसरा है? और तीसरा!", "Hindi") == [
            "यह पहला है।", "यह दूसरा है?", "और तीसरा!",
        ]

    def test_a_period_is_not_a_sentence_end_in_hindi(self):
        # Initials and abbreviations: splitting at each "." paused mid-name.
        text = "जे. के. रोलिंग ने लिखा। एम. एस. धोनी खेले।"
        assert split_sentences(text, "Hindi") == ["जे. के. रोलिंग ने लिखा।", "एम. एस. धोनी खेले।"]

    def test_english_splitting_is_unchanged(self):
        text = "J. K. Rowling wrote it. It sold well!"
        assert split_sentences(text) == split_sentences(text, "English") == [
            "J. K. Rowling wrote it.", "It sold well!",
        ]

    def test_each_hindi_sentence_is_its_own_chunk(self):
        chunks = chunk_text("एक। दो। तीन।\n\nचार।", language="Hindi")
        assert [c.text for c in chunks] == ["एक।", "दो।", "तीन।", "चार।"]
        assert [c.ends_paragraph for c in chunks] == [False, False, True, True]

    def test_hindi_headings_from_the_speech_script_get_heading_pauses(self):
        # The backend's speech script: "<book>। <author> द्वारा लिखित।", then
        # "परिचय।", each its own paragraph.
        text = "एटॉमिक हैबिट्स। जेम्स क्लियर द्वारा लिखित।\n\nपरिचय।\n\nछोटी आदतें। बड़ा फर्क।"
        chunks = chunk_text(normalize(text, "Hindi"), language="Hindi")
        assert [c.text for c in chunks][:3] == ["एटॉमिक हैबिट्स।", "जेम्स क्लियर द्वारा लिखित।", "परिचय।"]
        assert chunks[2].is_heading
        assert not chunks[-1].is_heading


class TestShortExclaims:
    """A short "!" / "?" piece is read with the sentence after it (22 Dec 2026)."""

    CRUSH = ("उनके पास पहले ये अवसर नहीं थे। क्रश इट! में वे समझाते हैं कि सोशल मीडिया "
             "का इस्तेमाल किया जा सकता है।")

    def test_a_title_inside_a_sentence_stays_with_it(self):
        chunks = chunk_text(self.CRUSH, language="Hindi")
        assert [c.text for c in chunks] == [
            "उनके पास पहले ये अवसर नहीं थे।",
            "क्रश इट! में वे समझाते हैं कि सोशल मीडिया का इस्तेमाल किया जा सकता है।",
        ]
        assert [c.joined for c in chunks] == [False, True]

    def test_a_short_question_joins_too_and_quotes_after_it_count(self):
        chunks = chunk_text("‘क्यों?’ यह सवाल बार-बार आता है।", language="Hindi")
        assert [c.text for c in chunks] == ["‘क्यों?’ यह सवाल बार-बार आता है।"]

    def test_left_alone_title_line_long_sentences_and_paragraph_ends(self):
        # "!।" ends in a danda: the opening "<book>। <author>…" line is two sentences.
        opening = chunk_text("क्रश इट!। गैरी वायनेरचुक द्वारा लिखित।", language="Hindi")
        assert [c.text for c in opening] == ["क्रश इट!।", "गैरी वायनेरचुक द्वारा लिखित।"]
        long = chunk_text("यह सच में बहुत बड़ी बात है! फिर भी लोग रुकते नहीं।", language="Hindi")
        assert len(long) == 2 and not any(c.joined for c in long)
        last = chunk_text("एक वाक्य है। बिल्कुल नहीं!", language="Hindi")
        assert [c.text for c in last] == ["एक वाक्य है।", "बिल्कुल नहीं!"]

    def test_english_is_unchanged(self):
        chunks = chunk_text("Crush It! explains the idea. It works.", language="English")
        assert [c.text for c in chunks] == ["Crush It!", "explains the idea.", "It works."]

    def test_only_a_joined_chapter_gets_a_new_id(self, tmp_path):
        ref = tmp_path / "v.wav"
        ref.write_bytes(b"reference")
        runner = Runner(Config(voice_mode="clone", ref_audio=str(ref), ref_text="x"), tmp_path)
        assert runner._render_id("पाठ।", "Hindi") == runner._render_id("पाठ।", "Hindi", joined=False)
        assert runner._render_id("पाठ।", "Hindi") != runner._render_id("पाठ।", "Hindi", joined=True)


class TestEngineChoice:
    def test_hindi_goes_to_voxcpm_everything_else_to_qwen(self):
        cfg = Config(voice_mode="clone")
        assert cfg.engine_for("Hindi") == "voxcpm"
        assert cfg.engine_for("hindi") == "voxcpm"
        for language in ("English", "German", "French", "Spanish", "Japanese"):
            assert cfg.engine_for(language) == "qwen"
        assert cfg.model_path_for("Hindi") == "openbmb/VoxCPM2"
        assert cfg.model_path_for("English") == cfg.active_model_path

    def test_the_hindi_code_picks_the_same_engine_as_the_name(self):
        # normalize() treats "hi" as Hindi; the engine must agree, or Hindi
        # text would go to Qwen under a Qwen render id.
        assert Config().engine_for("hi") == "voxcpm"
        assert Config().engine_for("en") == "qwen"

    def test_lanes_sharing_a_runner_get_one_voxcpm(self, tmp_path):
        import threading

        runner = Runner(Config(), tmp_path)
        seen = []
        threads = [threading.Thread(target=lambda: seen.append(runner._engine("Hindi"))) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len({id(e) for e in seen}) == 1

    def test_the_list_comes_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("PENSPACE_VOXCPM_LANGUAGES", "")
        assert Config.from_env().engine_for("Hindi") == "qwen"
        monkeypatch.setenv("PENSPACE_VOXCPM_LANGUAGES", "Hindi, Bengali")
        assert Config.from_env().engine_for("Bengali") == "voxcpm"

    def test_an_unknown_clone_mode_is_refused(self, monkeypatch):
        monkeypatch.setenv("PENSPACE_VOXCPM_CLONE", "sideways")
        with pytest.raises(ValueError, match="PENSPACE_VOXCPM_CLONE"):
            Config.from_env()

    def test_the_runner_does_not_load_voxcpm_until_a_hindi_job(self, tmp_path):
        runner = Runner(Config(), tmp_path)
        assert runner._engine("English") is runner.synth
        assert runner._voxcpm is None
        assert isinstance(runner._engine("Hindi"), VoxCPMSynthesizer)


class TestVoiceReference:
    def test_reference_mode_uses_timbre_only(self):
        cfg = Config(ref_audio="/ref.mp3", ref_text="English words")
        assert prompt_args(cfg) == {"reference_wav_path": "/ref.mp3"}

    def test_continuation_and_both_send_the_transcript(self):
        cfg = Config(ref_audio="/ref.mp3", ref_text="words", voxcpm_clone_mode="continuation")
        assert prompt_args(cfg) == {"prompt_wav_path": "/ref.mp3", "prompt_text": "words"}
        cfg.voxcpm_clone_mode = "both"
        assert prompt_args(cfg) == {
            "reference_wav_path": "/ref.mp3", "prompt_wav_path": "/ref.mp3", "prompt_text": "words",
        }

    def test_a_hindi_reference_overrides_the_shared_one(self):
        cfg = Config(ref_audio="/julian.mp3", ref_text="English", voxcpm_ref_audio="/hindi.wav",
                     voxcpm_ref_text="हिंदी", voxcpm_clone_mode="continuation")
        assert prompt_args(cfg) == {"prompt_wav_path": "/hindi.wav", "prompt_text": "हिंदी"}

    def test_none_is_the_models_own_voice(self):
        assert prompt_args(Config(ref_audio="/ref.mp3", voxcpm_clone_mode="none")) is None

    def test_a_mode_without_what_it_needs_is_refused(self):
        with pytest.raises(ValueError, match="reference recording"):
            prompt_args(Config())
        with pytest.raises(ValueError, match="transcript"):
            prompt_args(Config(ref_audio="/ref.mp3", voxcpm_clone_mode="continuation"))


class TestVoiceOnTheVolume:
    """The Hindi voice is copied onto the volume by hand; a pod without it must say so."""

    def test_a_missing_voice_fails_before_the_model_loads(self, tmp_path):
        cfg = Config(voxcpm_ref_audio=str(tmp_path / "voices" / "amit_hindi_ref.wav"))
        with pytest.raises(FileNotFoundError, match="Hindi voice reference not found"):
            check_reference(cfg)
        with pytest.raises(FileNotFoundError):
            VoxCPMSynthesizer(cfg).load()  # raises before importing torch or voxcpm

    def test_a_voice_on_disk_passes(self, tmp_path):
        ref = tmp_path / "amit_hindi_ref.wav"
        ref.write_bytes(b"RIFF")
        check_reference(Config(voxcpm_ref_audio=str(ref)))

    def test_the_models_own_voice_needs_no_file(self):
        check_reference(Config(voxcpm_clone_mode="none"))

    def test_the_images_point_at_the_volume(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[2]
        pod = (root / "penspace" / "Dockerfile").read_text()
        serverless = (root / "penspace" / "Dockerfile.serverless").read_text()
        assert "ENV PENSPACE_VOXCPM_REF_AUDIO=/workspace/voices/amit_hindi_ref.wav" in pod
        assert "ENV PENSPACE_VOXCPM_REF_AUDIO=/runpod-volume/voices/amit_hindi_ref.wav" in serverless
        assert "amit" not in "".join(l for l in (pod + serverless).splitlines(True) if l.startswith("COPY"))


class TestRenderIdentity:
    def _cfg(self, tmp_path, **kw):
        ref = tmp_path / "julian.mp3"
        ref.write_bytes(b"reference")
        return Config(voice_mode="clone", ref_audio=str(ref), ref_text="A mistake happens.", **kw)

    def test_hindi_and_qwen_ids_differ_for_the_same_text(self, tmp_path):
        runner = Runner(self._cfg(tmp_path), tmp_path)
        assert runner._render_id("पाठ।", "Hindi") != runner._render_id("पाठ।", "English")

    def test_voxcpm_settings_change_a_hindi_id_and_only_a_hindi_id(self, tmp_path):
        base = Runner(self._cfg(tmp_path), tmp_path)
        tuned = Runner(self._cfg(tmp_path, voxcpm_steps=20), tmp_path)
        assert base._render_id("पाठ।", "Hindi") != tuned._render_id("पाठ।", "Hindi")
        assert base._render_id("Text.", "English") == tuned._render_id("Text.", "English")

    def test_clone_mode_changes_a_hindi_id(self, tmp_path):
        a = Runner(self._cfg(tmp_path), tmp_path)._render_id("पाठ।", "Hindi")
        b = Runner(self._cfg(tmp_path, voxcpm_clone_mode="none"), tmp_path)._render_id("पाठ।", "Hindi")
        assert a != b

    def test_settings_record_which_model_narrated(self, tmp_path):
        runner = Runner(self._cfg(tmp_path), tmp_path)
        hindi = runner._render_settings("Hindi")
        assert hindi["model"] == "openbmb/VoxCPM2"
        assert hindi["engine"] == "voxcpm"
        assert hindi["voice_ref"] == "julian.mp3"
        assert hindi["voxcpm_clone_mode"] == "reference"
        assert hindi["sample_rate"] == 24000
        english = runner._render_settings("English")
        assert english["model"].endswith("Qwen3-TTS-12Hz-1.7B-Base")
        assert english["engine"] == "qwen"
        assert "voxcpm_steps" not in english

    def test_the_models_own_voice_records_no_reference(self, tmp_path):
        settings = Runner(self._cfg(tmp_path, voxcpm_clone_mode="none"), tmp_path)._render_settings("Hindi")
        assert settings["voice_ref"] is None and settings["voice_ref_sha"] is None


class TestHindiPacing:
    """Hindi has its own pauses and speed; English pods' settings never reach it."""

    def test_defaults_are_the_tuned_hindi_pacing(self):
        p = Config().paced_for("Hindi")
        assert (p.sentence_gap_ms, p.paragraph_gap_ms) == (500, 800)
        assert (p.heading_lead_gap_ms, p.heading_gap_ms) == (1200, 1000)
        assert (p.lead_in_ms, p.tail_ms, p.speech_rate) == (200, 1200, 0.95)
        assert Config().paced_for("hi").sentence_gap_ms == 500

    def test_english_is_left_exactly_as_it_was(self):
        cfg = Config()
        assert cfg.paced_for("English") is cfg

    def test_english_pod_settings_do_not_reach_hindi(self, monkeypatch):
        for k, v in {"PENSPACE_SENTENCE_GAP_MS": "450", "PENSPACE_PARAGRAPH_GAP_MS": "700",
                     "PENSPACE_TAIL_MS": "1500", "PENSPACE_SPEECH_RATE": "0.9"}.items():
            monkeypatch.setenv(k, v)
        cfg = Config.from_env()
        english, hindi = cfg.paced_for("English"), cfg.paced_for("Hindi")
        assert (english.sentence_gap_ms, english.paragraph_gap_ms, english.tail_ms, english.speech_rate) == (450, 700, 1500, 0.9)
        assert (hindi.sentence_gap_ms, hindi.paragraph_gap_ms, hindi.tail_ms, hindi.speech_rate) == (500, 800, 1200, 0.95)

    def test_hindi_pacing_comes_from_its_own_environment(self, monkeypatch):
        monkeypatch.setenv("PENSPACE_VOXCPM_SENTENCE_GAP_MS", "600")
        monkeypatch.setenv("PENSPACE_VOXCPM_SPEECH_RATE", "1.0")
        cfg = Config.from_env()
        assert cfg.paced_for("Hindi").sentence_gap_ms == 600
        assert cfg.paced_for("Hindi").speech_rate == 1.0
        assert cfg.paced_for("English").sentence_gap_ms == Config().sentence_gap_ms
        monkeypatch.setenv("PENSPACE_VOXCPM_SPEECH_RATE", "3")
        with pytest.raises(ValueError, match="PENSPACE_VOXCPM_SPEECH_RATE"):
            Config.from_env()

    def test_settings_record_the_pacing_each_language_got(self, tmp_path):
        runner = Runner(Config(sentence_gap_ms=450, speech_rate=0.9), tmp_path)
        hindi, english = runner._render_settings("Hindi"), runner._render_settings("English")
        assert (hindi["sentence_gap_ms"], hindi["paragraph_gap_ms"], hindi["speech_rate"]) == (500, 800, 0.95)
        assert (english["sentence_gap_ms"], english["speech_rate"]) == (450, 0.9)

    def test_hindi_speed_is_in_the_hindi_id_only(self, tmp_path):
        base = Runner(Config(), tmp_path)
        slower = Runner(Config(voxcpm_speech_rate=0.9), tmp_path)
        english_rate = Runner(Config(speech_rate=0.9), tmp_path)
        assert base._render_id("पाठ।", "Hindi") != slower._render_id("पाठ।", "Hindi")
        assert base._render_id("Text.", "English") == slower._render_id("Text.", "English")
        assert base._render_id("पाठ।", "Hindi") == english_rate._render_id("पाठ।", "Hindi")

    def test_a_hindi_chapter_is_assembled_with_hindi_gaps(self, tmp_path):
        import json

        tone = (0.3 * np.sin(np.linspace(0, 2000, 12000))).astype(np.float32)

        class Engine:
            decode_seconds = 0.0
            def iter_synthesize(self, texts, indices, seed=None, speaker=None, language=None):
                for i in indices:
                    yield ChunkAudio(i, tone, 24000, False)

        runner = Runner(Config(qa_enabled=False, sentence_gap_ms=450, paragraph_gap_ms=700), tmp_path)
        runner._voxcpm = Engine()
        text = "पहला वाक्य यहाँ है। दूसरा वाक्य यहाँ है।\n\nतीसरा वाक्य यहाँ है। चौथा वाक्य यहाँ है।"
        result = runner.render(SummaryJob(id="ch", text=text, language="Hindi"))
        timing = json.loads(result.timing_path.read_text())
        c = timing["chunks"]
        gaps = [round(b["start"] - a["end"], 2) for a, b in zip(c, c[1:])]
        assert gaps == [0.5, 0.8, 0.5]
        assert round(c[0]["start"], 2) == 0.2
        assert round(timing["duration"] - c[-1]["end"], 1) == 1.2
        # 0.5 s of speech played at 0.95 speed (≈0.526 s; ffmpeg's tempo filter rounds)
        assert abs((c[0]["end"] - c[0]["start"]) - 0.5 / 0.95) < 0.01
        assert timing["settings"]["speech_rate"] == 0.95


class _Tensor:
    """Just enough of a torch tensor for VoxCPMSynthesizer."""
    def __init__(self, array):
        self.array = np.asarray(array, dtype=np.float32)
        self.shape = self.array.shape
    def squeeze(self, _):
        return _Tensor(self.array.reshape(-1))
    def float(self):
        return self
    def cpu(self):
        return self
    def numpy(self):
        return self.array


class _FakeVoxCPM2:
    sample_rate = 48000
    def __init__(self, frames=10):
        self.calls = []
        self.frames = frames
    def text_tokenizer(self, text):
        return list(text)
    def generate_with_prompt_cache(self, **kw):
        self.calls.append(kw)
        return _Tensor(np.ones((1, 4800))), None, _Tensor(np.zeros((self.frames, 4, 64)))


def _loaded(cfg, fake):
    synth = VoxCPMSynthesizer(cfg)
    synth._model = type("M", (), {"tts_model": fake})()
    synth._torch = type("T", (), {"manual_seed": staticmethod(lambda s: None)})()
    synth._native_rate = 48000
    synth._prompt_cache = {"mode": "reference"}
    return synth


class TestVoxCPMSynthesizer:
    def test_one_call_per_sentence_with_the_configured_settings(self):
        fake = _FakeVoxCPM2()
        cfg = Config(voxcpm_sample_rate=0, voxcpm_steps=12, voxcpm_cfg=1.5)
        out = list(_loaded(cfg, fake).iter_synthesize(["पहला।", "दूसरा।"], [4, 9]))
        assert [o.index for o in out] == [4, 9]
        assert all(o.sample_rate == 48000 and o.wav.size == 4800 for o in out)
        assert [c["target_text"] for c in fake.calls] == ["पहला।", "दूसरा।"]
        assert fake.calls[0]["inference_timesteps"] == 12
        assert fake.calls[0]["cfg_value"] == 1.5
        assert fake.calls[0]["prompt_cache"] == {"mode": "reference"}
        assert fake.calls[0]["max_len"] == max_len_for("पहला।")

    def test_a_sentence_that_hits_the_ceiling_is_flagged(self):
        # 3 characters -> cap of 3 * 6 + 10 = 28 frames.
        out = list(_loaded(Config(voxcpm_sample_rate=0), _FakeVoxCPM2(frames=28)).iter_synthesize(["एक।"]))
        assert out[0].truncated
        out = list(_loaded(Config(voxcpm_sample_rate=0), _FakeVoxCPM2(frames=10)).iter_synthesize(["एक।"]))
        assert not out[0].truncated

    def test_output_is_resampled_to_the_pipeline_rate(self):
        pytest.importorskip("librosa")
        out = list(_loaded(Config(), _FakeVoxCPM2()).iter_synthesize(["एक।"]))
        assert out[0].sample_rate == 24000
        assert abs(out[0].wav.size - 2400) <= 2


class TestVoxCPMIsSerialised:
    def test_two_lanes_never_generate_at_once(self):
        # The model holds one static KV cache: concurrent generations would
        # write into each other's.
        import threading
        import time

        class Guarded(_FakeVoxCPM2):
            active = 0
            peak = 0
            def generate_with_prompt_cache(self, **kw):
                Guarded.active += 1
                Guarded.peak = max(Guarded.peak, Guarded.active)
                time.sleep(0.01)
                Guarded.active -= 1
                return super().generate_with_prompt_cache(**kw)

        synth = _loaded(Config(voxcpm_sample_rate=0), Guarded())
        lanes = [threading.Thread(target=lambda: list(synth.iter_synthesize(["एक।", "दो।", "तीन।"])))
                 for _ in range(4)]
        for t in lanes:
            t.start()
        for t in lanes:
            t.join()
        assert Guarded.peak == 1


class TestHindiSkipsTheEnglishQAGate:
    def test_no_whisper_check_and_no_retries_for_hindi(self, tmp_path):
        pytest.importorskip("soundfile")

        class Gate:
            def check(self, *a):
                raise AssertionError("the English Whisper gate ran on Hindi")

        class Engine:
            decode_seconds = 0.0
            def iter_synthesize(self, texts, indices, seed=None, speaker=None, language=None):
                for i in indices:
                    yield ChunkAudio(i, np.zeros(2400, dtype=np.float32), 24000, False)

        runner = Runner(Config(qa_enabled=False), tmp_path)
        runner.qa = Gate()
        runner._voxcpm = Engine()
        chunks = chunk_text("एक। दो।", language="Hindi")
        audios, failed, worst = runner._synthesize_chunks(tmp_path, chunks, "Hindi")
        assert sorted(audios) == [0, 1] and failed == [] and worst == 0.0

    def test_manifest_rows_may_name_their_language(self, tmp_path):
        from penspace.runner import load_manifest

        manifest = tmp_path / "m.jsonl"
        manifest.write_text('{"id": "a", "text": "पाठ।", "language": "Hindi"}\n')
        assert load_manifest(manifest) == [SummaryJob(id="a", text="पाठ।", language="Hindi")]


class TestHeaderLines:
    """Headings come out of VoxCPM2 slow and flat; the renderer picks the best
    of a few takes and brings it up to the body's speed (headings.py)."""

    CH1 = "किताब का नाम। लेखक द्वारा लिखित।\n\nपरिचय।\n\n" + " ".join(["यह शरीर का एक सामान्य वाक्य है।"] * 6)
    INSIGHT = "अंतर्दृष्टि 7 में से 1।\n\n" + " ".join(["यह शरीर का एक सामान्य वाक्य है।"] * 6)

    @staticmethod
    def _speech(seconds, pause=0.0, sr=24000):
        """A voiced tone of [seconds], with a silent gap of [pause] in the middle."""
        n = int(sr * seconds / 2)
        tone = (0.3 * np.sin(2 * np.pi * 150 * np.arange(n) / sr)).astype(np.float32)
        return np.concatenate([tone, np.zeros(int(sr * pause), np.float32), tone])

    def test_header_lines_are_headings_plus_the_opening(self):
        from penspace.headings import header_indices

        assert header_indices(chunk_text(self.CH1, language="Hindi")) == [0, 1, 2]
        assert header_indices(chunk_text(self.INSIGHT, language="Hindi")) == [0]
        assert header_indices(chunk_text("एक वाक्य। दूसरा वाक्य।", language="Hindi")) == []

    def test_letters_skip_spaces_and_the_danda(self):
        from penspace.headings import _letters

        assert _letters("परिचय।") == 5 and _letters("अंतर्दृष्टि 7 में से 1।") == _letters("अंतर्दृष्टि7मेंसे1")
        assert _letters("अंतर्दृष्टि") == len("अंतर्दृष्टि") - 2  # two viramas are not sounds
        assert _letters("ज़") == 1  # nor is the nukta

    def test_measure_finds_speed_and_a_break(self):
        from penspace.headings import measure

        smooth = measure(self._speech(1.0), 24000, "परिचय।")
        broken = measure(self._speech(1.0, pause=0.4), 24000, "परिचय।")
        assert abs(smooth.rate - 5.0) < 0.3
        assert smooth.longest_pause < 0.05 and abs(broken.longest_pause - 0.4) < 0.05

    def test_the_take_closest_to_the_body_wins(self):
        from penspace.headings import Voice, pick, score

        body = Voice(rate=15.0, pitch_range=0.0, longest_pause=0.0)
        slow, right, broken = self._speech(1.0), self._speech(5 / 15), self._speech(5 / 15, pause=0.3)
        takes = [(slow, 24000, "परिचय।", False), (broken, 24000, "परिचय।", False), (right, 24000, "परिचय।", False)]
        assert pick(takes, body)[0] == 2
        assert score(None, body) == float("inf")
        assert score(Voice(15.0, 0.0, 0.0), body, truncated=True) == float("inf")

    def test_tempo_meets_the_body_speed_within_the_cap_either_way(self):
        from penspace.headings import Voice, tempo_for

        body = Voice(rate=15.0, pitch_range=70.0, longest_pause=0.0)
        assert tempo_for(Voice(13.0, 70.0, 0.0), body, 1.25) == round(15 / 13, 3)
        assert tempo_for(Voice(9.0, 70.0, 0.0), body, 1.25) == 1.25  # slow: sped up, capped
        assert tempo_for(Voice(17.0, 70.0, 0.0), body, 1.25) == round(15 / 17, 3)  # rushed: slowed
        assert tempo_for(Voice(30.0, 70.0, 0.0), body, 1.25) == 0.8  # capped the other way too
        assert tempo_for(Voice(9.0, 70.0, 0.0), body, 1.0) == 1.0  # off

    def _engine(self, calls):
        speech = self._speech

        class Engine:
            decode_seconds = 0.0
            def continuation_cache(self, wav_path, text):
                import os
                assert os.path.exists(wav_path)  # the prompt is a sentence already on disk
                calls.append(("continue", text))
                return {"continues": text}
            def iter_synthesize(self, texts, indices, seed=None, speaker=None, language=None, prompt_cache=None):
                calls.append(seed)
                for text, i in zip(texts, indices):
                    body = not text.startswith(("परिचय", "किताब", "लेखक", "अंतर्दृष्टि"))
                    # The body speaks at 15 letters/s. A header line generated
                    # on its own is slow (9/s); continuing a sentence, close (13/s).
                    rate = 15.0 if body else (13.0 if prompt_cache else 9.0)
                    from penspace.headings import _letters
                    letters = _letters(text)
                    yield ChunkAudio(i, speech(letters / rate), 24000, False)
        return Engine()

    def test_a_chapter_gets_better_takes_at_the_body_speed(self, tmp_path):
        import json

        calls = []
        runner = Runner(Config(qa_enabled=False), tmp_path)
        runner._voxcpm = self._engine(calls)
        result = runner.render(SummaryJob(id="ch01", text=self.CH1, language="Hindi"))
        timing = json.loads(result.timing_path.read_text())

        # The chapter, then 3 takes of the header lines continuing its first body sentence.
        assert calls == [None, ("continue", "यह शरीर का एक सामान्य वाक्य है।"), 50_000, 100_000, 150_000]
        lines = timing["header_lines"]
        assert set(lines) == {"0", "1", "2"}
        for line in lines.values():
            assert line["takes"] == 3 and line["chose"] in (1, 2, 3) and line["continued_from"] == 3
            assert abs(line["tempo"] - 15 / 13) < 0.02  # then brought up to the body's pace (10 ms frames)
        assert timing["settings"]["heading_takes"] == 3 and timing["settings"]["heading_max_tempo"] == 1.25
        assert (result.timing_path.parent / "headings.json").exists()

        # Played faster: the heading's slot in the timing map is shorter than its take.
        heading = next(c for c in timing["chunks"] if c["index"] == 2)
        assert heading["end"] - heading["start"] < (5 / 13) / 0.95

    def test_a_heading_regenerated_later_is_judged_again(self, tmp_path):
        import json

        calls = []
        runner = Runner(Config(qa_enabled=False), tmp_path)
        runner._voxcpm = self._engine(calls)
        job = SummaryJob(id="ch", text=self.INSIGHT, language="Hindi")
        first = runner.render(job)
        out = first.timing_path.parent
        # What the sentence check does to a garbled heading: delete it and render again.
        (out / "chunks" / "0000.wav").unlink()
        first.audio_path.unlink()
        calls.clear()
        second = runner.render(job)
        assert calls == [None, ("continue", "यह शरीर का एक सामान्य वाक्य है।"), 50_000, 100_000, 150_000]
        record = json.loads((out / "headings.json").read_text())["0"]
        assert record["chose"] in (1, 2, 3) and abs(record["tempo"] - 15 / 13) < 0.02
        assert json.loads(second.timing_path.read_text())["header_lines"]["0"] == record

    def test_pitch_level_counts(self):
        from penspace.headings import Voice, score

        body = Voice(rate=15.0, pitch_range=70.0, longest_pause=0.0, pitch=116.0)
        assert score(Voice(15.0, 70.0, 0.0, 116.0), body) < score(Voice(15.0, 70.0, 0.0, 140.0), body)

    def test_a_resumed_chapter_does_not_take_its_headings_again(self, tmp_path):
        calls = []
        runner = Runner(Config(qa_enabled=False), tmp_path)
        runner._voxcpm = self._engine(calls)
        job = SummaryJob(id="ch", text=self.INSIGHT, language="Hindi")
        first = runner.render(job)
        first.audio_path.unlink()  # force a re-assembly from the cache
        calls.clear()
        runner.render(job)
        assert calls == []

    def test_off_switch_and_english_are_untouched(self, tmp_path):
        calls = []
        runner = Runner(Config(qa_enabled=False, voxcpm_heading_takes=0, voxcpm_heading_max_tempo=1.0), tmp_path)
        runner._voxcpm = self._engine(calls)
        result = runner.render(SummaryJob(id="ch", text=self.INSIGHT, language="Hindi"))
        assert calls == [None] and "header_lines" not in result.timing_path.read_text()
        assert Runner(Config(), tmp_path)._polish_headings(tmp_path, chunk_text(self.INSIGHT), {}, "English") == {}

    def test_no_takes_still_matches_the_speed(self, tmp_path):
        import json

        calls = []
        runner = Runner(Config(qa_enabled=False, voxcpm_heading_takes=0), tmp_path)
        runner._voxcpm = self._engine(calls)
        result = runner.render(SummaryJob(id="ch", text=self.INSIGHT, language="Hindi"))
        line = json.loads(result.timing_path.read_text())["header_lines"]["0"]
        assert calls == [None]  # nothing generated again
        assert line["takes"] == 0 and line["chose"] == 0 and line["tempo"] == 1.25  # 9/s → capped

    def test_unusable_takes_keep_the_original(self, tmp_path):
        import json

        calls = []
        runner = Runner(Config(qa_enabled=False), tmp_path)
        engine = self._engine(calls)
        real = engine.iter_synthesize
        def silent(texts, indices, prompt_cache=None, **kw):
            for item in real(texts, indices, prompt_cache=prompt_cache, **kw):
                if prompt_cache:
                    item = ChunkAudio(item.index, np.zeros(2400, np.float32), 24000, False)
                yield item
        engine.iter_synthesize = silent
        runner._voxcpm = engine
        result = runner.render(SummaryJob(id="ch", text=self.INSIGHT, language="Hindi"))
        line = json.loads(result.timing_path.read_text())["header_lines"]["0"]
        assert line["chose"] == 0 and line["tempo"] == 1.25

    def test_the_prompt_is_an_ordinary_body_sentence(self):
        from penspace.headings import prompt_index

        text = "अंतर्दृष्टि एक।\n\nछोटा वाक्य है। " + "यह एक सामान्य लंबाई का वाक्य है जो साठ अक्षरों से अधिक लंबा होना चाहिए यहाँ पर।" + " अंत।"
        ch = chunk_text(text, language="Hindi")
        i = prompt_index(ch, {0})
        assert 60 <= len(ch[i].text) <= 160
        assert prompt_index(ch[:1], {0}) is None

    def test_heading_treatment_is_in_the_hindi_id(self, tmp_path):
        a = Runner(Config(), tmp_path)._render_id("पाठ।", "Hindi")
        assert a != Runner(Config(voxcpm_heading_takes=1), tmp_path)._render_id("पाठ।", "Hindi")
        assert a != Runner(Config(voxcpm_heading_max_tempo=1.1), tmp_path)._render_id("पाठ।", "Hindi")
        assert Runner(Config(), tmp_path)._render_id("Text.", "English") == \
            Runner(Config(voxcpm_heading_takes=1), tmp_path)._render_id("Text.", "English")

    def test_heading_settings_are_checked(self, monkeypatch):
        monkeypatch.setenv("PENSPACE_VOXCPM_HEADING_TAKES", "11")
        with pytest.raises(ValueError, match="HEADING_TAKES"):
            Config.from_env()
        monkeypatch.setenv("PENSPACE_VOXCPM_HEADING_TAKES", "3")
        monkeypatch.setenv("PENSPACE_VOXCPM_HEADING_MAX_TEMPO", "0.9")
        with pytest.raises(ValueError, match="HEADING_MAX_TEMPO"):
            Config.from_env()
