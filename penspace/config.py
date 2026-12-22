"""Configuration for the Penspace book-summary narration pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, asdict, replace
from typing import Optional

# Fixed properties of Qwen3-TTS-Tokenizer-12Hz. See
# qwen_tts/core/tokenizer_12hz/configuration_qwen3_tts_tokenizer_v2.py
SAMPLE_RATE = 24000
DECODE_UPSAMPLE_RATE = 1920
CODEC_HZ = SAMPLE_RATE / DECODE_UPSAMPLE_RATE  # 12.5 frames per second of audio


# ISO code -> the lower-cased language name the backend sends, for engine_for.
LANGUAGE_CODES = {"hi": "hindi", "en": "english", "de": "german", "fr": "french",
                  "es": "spanish", "ja": "japanese"}


def _env_str(key: str, default):
    return os.environ.get(key, default)


def _env_int(key: str, default):
    v = os.environ.get(key)
    return int(v) if v else default


def _env_float(key: str, default):
    v = os.environ.get(key)
    return float(v) if v else default


def _env_bool(key: str, default):
    v = os.environ.get(key)
    return v.lower() in ("1", "true", "yes") if v else default


@dataclass
class Config:
    # --- model ---
    # "custom_voice" uses the built-in speakers; "clone" reproduces a voice from
    # a reference recording using the Base model.
    voice_mode: str = "custom_voice"
    model_path: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    clone_model_path: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

    # --- voice clone (voice_mode="clone") ---
    # Path, URL or base64 of the reference recording, plus its transcript. The
    # transcript is required for ICL mode, which is the higher-quality path;
    # penspace transcribes it with Whisper automatically when not supplied.
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None
    # Speaker-embedding-only cloning: no transcript needed, lower fidelity.
    x_vector_only: bool = False

    speaker: str = "Aiden"
    language: str = "English"
    # Applied to every chunk so the narration voice stays consistent catalog-wide.
    instruct: str = "Calm, warm, measured narration at an unhurried pace."
    # All "auto": cuda -> mps -> cpu, with a matching dtype and attention
    # backend. See runtime.py.
    device: str = "auto"
    # Where the speech tokenizer — the 154M-parameter decoder that turns the
    # model's codes into a waveform — runs. "cpu" is what every render so far
    # has done, not by choice: the model is loaded on the CPU and only its
    # language model is moved to the GPU, because the tokenizer is held as a
    # plain attribute rather than a registered submodule and .to() skips it.
    # On a CUDA pod that leaves it decoding on the CPU in bfloat16, which the
    # pod's Zen 3 CPU has no native support for. "model" moves it to wherever
    # the language model is. Left at "cpu" until a benchmark on the pod says
    # otherwise (penspace.profile_decode).
    decoder_device: str = "cpu"
    attn_implementation: str = "auto"
    dtype: str = "auto"

    # --- generation ---
    batch_size: int = 8
    max_new_tokens: int = 2048
    # Lower than the repo examples' 0.9: long-form narration wants stability
    # over expressiveness.
    temperature: float = 0.75
    top_k: int = 50
    top_p: float = 1.0
    repetition_penalty: float = 1.05

    # --- chunking ---
    # The model caps at max_new_tokens codec frames (~164s at 2048). We stay far
    # under that: smaller chunks give finer QA granularity and cheaper retries.
    max_chunk_chars: int = 300
    # Pause lengths, in milliseconds.
    #
    # These were 120/350 and listeners called the result rushed. A narrator
    # leaves roughly 350-600ms at a sentence end and the better part of a
    # second between paragraphs; join() also trims the model's own trailing
    # breath off every chunk, so whatever is set here is the ONLY pause the
    # listener gets. Too short reads as clipped, not as brisk.
    sentence_gap_ms: int = 380
    paragraph_gap_ms: int = 750
    # Between the parts of one over-long sentence cut at a comma. None = the
    # sentence gap, as English has always had.
    clause_gap_ms: Optional[int] = None
    # A heading — a chapter title, or the "<book> by <author>" line that opens
    # a summary — is a short paragraph of its own, and running it into the body
    # at a normal paragraph gap is what made "...by James Clear. Introduction."
    # sound like one breathless sentence.
    heading_gap_ms: int = 1000
    # The pause BEFORE a heading, which is the one a listener actually notices.
    # Announcing "Introduction" or "Insight 3" straight off the back of the
    # previous sentence is what makes a summary run together; the ear needs the
    # previous thought to land before the next one is named.
    heading_lead_gap_ms: int = 1100
    # What counts as a heading: a short paragraph that is one chunk long.
    heading_max_chars: int = 70
    # Give every sentence its own chunk, so every full stop gets a real pause.
    # See chunk_text() for why packing sentences made them run together.
    one_sentence_per_chunk: bool = True
    lead_in_ms: int = 200
    tail_ms: int = 400
    # Tempo of the spoken words, pitch unchanged: 0.95 is 5% slower. Applied
    # to each sentence after trimming, so the configured pauses stay exactly
    # as set and timing.json follows the stretched audio. 1.0 leaves the
    # model's own pace untouched (no processing at all).
    speech_rate: float = 1.0

    # --- QA gate ---
    qa_enabled: bool = True
    whisper_model: str = "small.en"
    max_wer: float = 0.15
    max_retries: int = 2

    # --- mastering ---
    target_lufs: float = -16.0  # spoken-word / podcast standard
    peak_ceiling_db: float = -1.0
    bitrate: str = "64k"

    # --- storage ---
    s3_bucket: Optional[str] = None
    s3_prefix: str = "penspace/audio"
    s3_region: Optional[str] = None
    presign_ttl: int = 3600
    # Object keys are content-addressed by summary id + revision, so immutable
    # caching is safe and keeps CDN egress near zero on repeat plays.
    cache_control: str = "public, max-age=31536000, immutable"

    # --- second engine: VoxCPM2, for languages Qwen3-TTS cannot speak ---
    # Qwen3-TTS speaks ten languages and Hindi is not one of them. A job whose
    # language is listed here is narrated by VoxCPM2 (openbmb, Apache-2.0,
    # 30 languages incl. Hindi) instead; every other language stays on Qwen,
    # byte for byte. The name is the job's language as the backend sends it
    # (config/audioLanguages.js there). Loaded lazily: a pod that never claims
    # a Hindi job never loads VoxCPM2.
    voxcpm_languages: tuple = ("Hindi",)
    voxcpm_model_path: str = "openbmb/VoxCPM2"
    # How the narrator's reference conditions VoxCPM2:
    #   "reference"    — timbre only (ref_audio). The default: our reference
    #                    transcript is English, and continuation mode asks the
    #                    model to carry on from that English utterance.
    #   "continuation" — ref_audio + ref_text, as Qwen's ICL cloning does.
    #   "both"         — both of the above.
    #   "none"         — the model's own voice; no reference at all.
    voxcpm_clone_mode: str = "reference"
    # A separate reference for the VoxCPM2 languages, e.g. a native Hindi
    # narrator. Unset = the same ref_audio / ref_text Qwen clones.
    voxcpm_ref_audio: Optional[str] = None
    voxcpm_ref_text: Optional[str] = None
    # Upstream defaults: 10 diffusion steps, guidance 2.0.
    voxcpm_steps: int = 10
    voxcpm_cfg: float = 2.0
    # torch.compile on load: faster per sentence once warm, slow to start and
    # the less-trodden path. Off until a pod benchmark says otherwise.
    voxcpm_optimize: bool = False
    # What runs the VoxCPM2 weights. "standard" is the voxcpm package, one
    # sentence at a time; "nano" is Nano-vLLM (voxcpm_nano.py), voxcpm_batch
    # sentences at once: the same voice, several times the speed. Needs an
    # NVIDIA GPU with flash_attn installed.
    voxcpm_runtime: str = "standard"
    voxcpm_batch: int = 32
    # Share of the GPU Nano-vLLM may take. Lower it when Qwen shares the pod.
    voxcpm_gpu_memory: float = 0.8
    # Processes that measure sentences for the voice checks (measuring.py).
    # None = 8 with "nano", where measuring one by one would be the slow part,
    # and none otherwise.
    voxcpm_measure_workers: Optional[int] = None
    # VoxCPM2 speaks at 48 kHz; everything after synthesis (chunk cache,
    # trimming, speech-rate stretch, loudness, a 64k AAC encode) was built and
    # tuned at Qwen's 24 kHz, and 64 kbit/s spends its bits better at 24 kHz.
    # So its output is resampled to this. 0 keeps the model's native rate.
    voxcpm_sample_rate: int = SAMPLE_RATE
    # Pacing for the VoxCPM2 languages, separate from the Qwen (English) pacing
    # above so one pod can narrate both without either changing the other.
    # Tuned by ear on Hindi books narrated with the Amit reference, Dec 2026:
    # the English gaps (1200 before a heading, 1000 after, 200 in, 1200 out)
    # with slightly longer sentence and paragraph pauses, at 0.95 speed.
    voxcpm_sentence_gap_ms: int = 500
    voxcpm_paragraph_gap_ms: int = 800
    voxcpm_clause_gap_ms: int = 200
    voxcpm_heading_lead_gap_ms: int = 1200
    voxcpm_heading_gap_ms: int = 1000
    voxcpm_lead_in_ms: int = 200
    voxcpm_tail_ms: int = 1200
    voxcpm_speech_rate: float = 0.95
    # Header lines (headings, and chapter 1's title and author) come out of
    # VoxCPM2 slower and pitched unlike the body: see headings.py. Generate this
    # many takes of each as a continuation of one of the chapter's own
    # sentences, keep the one closest to the body's voice, then play it up to
    # the body's speed, at most this much faster or slower. 0 takes keeps the
    # line as first generated; 0 / 1.0 = off.
    voxcpm_heading_takes: int = 3
    voxcpm_heading_max_tempo: float = 1.25
    # Every body sentence is measured against its chapter, and one that sounds
    # like somebody else (pitch, speed, a hole in the middle, cut off) is
    # generated again, this many takes a round for at most two rounds. 0 = off.
    voxcpm_body_takes: int = 3

    @property
    def is_clone(self) -> bool:
        return self.voice_mode == "clone"

    @property
    def active_model_path(self) -> str:
        """Cloning needs the Base checkpoint; built-in speakers need CustomVoice."""
        return self.clone_model_path if self.is_clone else self.model_path

    def engine_for(self, language: Optional[str]) -> str:
        """"voxcpm" for a language Qwen cannot speak, otherwise "qwen"."""
        wanted = (language or self.language or "").strip().lower()
        # The backend sends model names ("Hindi"); a hand-written manifest may
        # use the code. Both must pick the same engine as normalize() does.
        wanted = LANGUAGE_CODES.get(wanted, wanted)
        return "voxcpm" if wanted in {l.strip().lower() for l in self.voxcpm_languages} else "qwen"

    def model_path_for(self, language: Optional[str]) -> str:
        return self.voxcpm_model_path if self.engine_for(language) == "voxcpm" else self.active_model_path

    def paced_for(self, language: Optional[str]) -> "Config":
        """This config with the pauses and speed [language] is narrated at.

        Qwen languages keep the shared fields above; a VoxCPM2 language gets
        its own. Everything that assembles, ids or records a chapter reads
        the pacing from here, never straight off the shared fields.
        """
        if self.engine_for(language) != "voxcpm":
            return self
        return replace(
            self,
            sentence_gap_ms=self.voxcpm_sentence_gap_ms,
            paragraph_gap_ms=self.voxcpm_paragraph_gap_ms,
            clause_gap_ms=self.voxcpm_clause_gap_ms,
            heading_lead_gap_ms=self.voxcpm_heading_lead_gap_ms,
            heading_gap_ms=self.voxcpm_heading_gap_ms,
            lead_in_ms=self.voxcpm_lead_in_ms,
            tail_ms=self.voxcpm_tail_ms,
            speech_rate=self.voxcpm_speech_rate,
        )

    @property
    def measure_workers(self) -> int:
        if self.voxcpm_measure_workers is not None:
            return self.voxcpm_measure_workers
        return 8 if self.voxcpm_runtime == "nano" else 0

    @property
    def voxcpm_reference(self) -> tuple:
        """(audio, text) VoxCPM2 clones from; its own pair if set, else Qwen's."""
        if self.voxcpm_ref_audio:
            return self.voxcpm_ref_audio, self.voxcpm_ref_text
        return self.ref_audio, self.ref_text

    @property
    def max_chunk_seconds(self) -> float:
        """Audio ceiling implied by max_new_tokens. Chunks near this are truncated."""
        return self.max_new_tokens / CODEC_HZ

    @classmethod
    def from_env(cls) -> "Config":
        c = cls()
        c.model_path = _env_str("PENSPACE_MODEL", c.model_path)
        c.speaker = _env_str("PENSPACE_SPEAKER", c.speaker)
        c.language = _env_str("PENSPACE_LANGUAGE", c.language)
        c.instruct = _env_str("PENSPACE_INSTRUCT", c.instruct)
        c.device = _env_str("PENSPACE_DEVICE", c.device)
        c.decoder_device = _env_str("PENSPACE_DECODER_DEVICE", c.decoder_device)
        c.attn_implementation = _env_str("PENSPACE_ATTN", c.attn_implementation)
        c.dtype = _env_str("PENSPACE_DTYPE", c.dtype)
        # Pinning the reference transcript keeps render ids stable across
        # machines: Whisper runs at a different precision on CUDA than on MPS,
        # and a differing transcript would change the fingerprint.
        c.ref_audio = _env_str("PENSPACE_REF_AUDIO", c.ref_audio)
        c.ref_text = _env_str("PENSPACE_REF_TEXT", c.ref_text)
        if c.ref_audio:
            c.voice_mode = "clone"
        c.batch_size = _env_int("PENSPACE_BATCH_SIZE", c.batch_size)
        c.max_new_tokens = _env_int("PENSPACE_MAX_NEW_TOKENS", c.max_new_tokens)
        c.temperature = _env_float("PENSPACE_TEMPERATURE", c.temperature)
        c.max_chunk_chars = _env_int("PENSPACE_MAX_CHUNK_CHARS", c.max_chunk_chars)
        # Tunable without rebuilding the image: pacing is a matter of taste and
        # a listener's note should not cost a 20 minute CI run to act on.
        c.sentence_gap_ms = _env_int("PENSPACE_SENTENCE_GAP_MS", c.sentence_gap_ms)
        c.paragraph_gap_ms = _env_int("PENSPACE_PARAGRAPH_GAP_MS", c.paragraph_gap_ms)
        c.heading_gap_ms = _env_int("PENSPACE_HEADING_GAP_MS", c.heading_gap_ms)
        c.heading_lead_gap_ms = _env_int("PENSPACE_HEADING_LEAD_GAP_MS", c.heading_lead_gap_ms)
        c.heading_max_chars = _env_int("PENSPACE_HEADING_MAX_CHARS", c.heading_max_chars)
        c.one_sentence_per_chunk = _env_bool(
            "PENSPACE_ONE_SENTENCE_PER_CHUNK", c.one_sentence_per_chunk
        )
        c.lead_in_ms = _env_int("PENSPACE_LEAD_IN_MS", c.lead_in_ms)
        c.tail_ms = _env_int("PENSPACE_TAIL_MS", c.tail_ms)
        c.speech_rate = _env_float("PENSPACE_SPEECH_RATE", c.speech_rate)
        if not 0.5 <= c.speech_rate <= 2.0:
            raise ValueError(f"PENSPACE_SPEECH_RATE must be 0.5–2.0, got {c.speech_rate}")
        c.qa_enabled = _env_bool("PENSPACE_QA", c.qa_enabled)
        c.whisper_model = _env_str("PENSPACE_WHISPER_MODEL", c.whisper_model)
        c.max_wer = _env_float("PENSPACE_MAX_WER", c.max_wer)
        c.max_retries = _env_int("PENSPACE_MAX_RETRIES", c.max_retries)
        c.target_lufs = _env_float("PENSPACE_TARGET_LUFS", c.target_lufs)
        c.bitrate = _env_str("PENSPACE_BITRATE", c.bitrate)
        langs = os.environ.get("PENSPACE_VOXCPM_LANGUAGES")
        if langs is not None:
            c.voxcpm_languages = tuple(l.strip() for l in langs.split(",") if l.strip())
        c.voxcpm_model_path = _env_str("PENSPACE_VOXCPM_MODEL", c.voxcpm_model_path)
        c.voxcpm_clone_mode = _env_str("PENSPACE_VOXCPM_CLONE", c.voxcpm_clone_mode)
        if c.voxcpm_clone_mode not in ("reference", "continuation", "both", "none"):
            raise ValueError(
                "PENSPACE_VOXCPM_CLONE must be reference, continuation, both or none, "
                f"got {c.voxcpm_clone_mode!r}"
            )
        c.voxcpm_ref_audio = _env_str("PENSPACE_VOXCPM_REF_AUDIO", c.voxcpm_ref_audio)
        c.voxcpm_ref_text = _env_str("PENSPACE_VOXCPM_REF_TEXT", c.voxcpm_ref_text)
        c.voxcpm_steps = _env_int("PENSPACE_VOXCPM_STEPS", c.voxcpm_steps)
        c.voxcpm_cfg = _env_float("PENSPACE_VOXCPM_CFG", c.voxcpm_cfg)
        c.voxcpm_optimize = _env_bool("PENSPACE_VOXCPM_OPTIMIZE", c.voxcpm_optimize)
        c.voxcpm_sample_rate = _env_int("PENSPACE_VOXCPM_SAMPLE_RATE", c.voxcpm_sample_rate)
        c.voxcpm_runtime = _env_str("PENSPACE_VOXCPM_RUNTIME", c.voxcpm_runtime)
        if c.voxcpm_runtime not in ("standard", "nano"):
            raise ValueError(f"PENSPACE_VOXCPM_RUNTIME must be standard or nano, got {c.voxcpm_runtime!r}")
        c.voxcpm_batch = _env_int("PENSPACE_VOXCPM_BATCH", c.voxcpm_batch)
        if not 1 <= c.voxcpm_batch <= 128:
            raise ValueError(f"PENSPACE_VOXCPM_BATCH must be 1–128, got {c.voxcpm_batch}")
        c.voxcpm_gpu_memory = _env_float("PENSPACE_VOXCPM_GPU_MEMORY", c.voxcpm_gpu_memory)
        if not 0.1 <= c.voxcpm_gpu_memory <= 0.95:
            raise ValueError(f"PENSPACE_VOXCPM_GPU_MEMORY must be 0.1–0.95, got {c.voxcpm_gpu_memory}")
        c.voxcpm_measure_workers = _env_int("PENSPACE_VOXCPM_MEASURE_WORKERS", c.voxcpm_measure_workers)
        c.voxcpm_sentence_gap_ms = _env_int("PENSPACE_VOXCPM_SENTENCE_GAP_MS", c.voxcpm_sentence_gap_ms)
        c.voxcpm_paragraph_gap_ms = _env_int("PENSPACE_VOXCPM_PARAGRAPH_GAP_MS", c.voxcpm_paragraph_gap_ms)
        c.voxcpm_clause_gap_ms = _env_int("PENSPACE_VOXCPM_CLAUSE_GAP_MS", c.voxcpm_clause_gap_ms)
        c.voxcpm_body_takes = _env_int("PENSPACE_VOXCPM_BODY_TAKES", c.voxcpm_body_takes)
        if not 0 <= c.voxcpm_body_takes <= 10:
            raise ValueError(f"PENSPACE_VOXCPM_BODY_TAKES must be 0–10, got {c.voxcpm_body_takes}")
        c.voxcpm_heading_lead_gap_ms = _env_int("PENSPACE_VOXCPM_HEADING_LEAD_GAP_MS", c.voxcpm_heading_lead_gap_ms)
        c.voxcpm_heading_gap_ms = _env_int("PENSPACE_VOXCPM_HEADING_GAP_MS", c.voxcpm_heading_gap_ms)
        c.voxcpm_lead_in_ms = _env_int("PENSPACE_VOXCPM_LEAD_IN_MS", c.voxcpm_lead_in_ms)
        c.voxcpm_tail_ms = _env_int("PENSPACE_VOXCPM_TAIL_MS", c.voxcpm_tail_ms)
        c.voxcpm_speech_rate = _env_float("PENSPACE_VOXCPM_SPEECH_RATE", c.voxcpm_speech_rate)
        if not 0.5 <= c.voxcpm_speech_rate <= 2.0:
            raise ValueError(f"PENSPACE_VOXCPM_SPEECH_RATE must be 0.5–2.0, got {c.voxcpm_speech_rate}")
        c.voxcpm_heading_takes = _env_int("PENSPACE_VOXCPM_HEADING_TAKES", c.voxcpm_heading_takes)
        c.voxcpm_heading_max_tempo = _env_float("PENSPACE_VOXCPM_HEADING_MAX_TEMPO", c.voxcpm_heading_max_tempo)
        if not 0 <= c.voxcpm_heading_takes <= 10:
            raise ValueError(f"PENSPACE_VOXCPM_HEADING_TAKES must be 0–10, got {c.voxcpm_heading_takes}")
        if not 1.0 <= c.voxcpm_heading_max_tempo <= 2.0:
            raise ValueError(f"PENSPACE_VOXCPM_HEADING_MAX_TEMPO must be 1.0–2.0, got {c.voxcpm_heading_max_tempo}")
        c.s3_bucket = _env_str("PENSPACE_S3_BUCKET", c.s3_bucket)
        c.s3_prefix = _env_str("PENSPACE_S3_PREFIX", c.s3_prefix)
        c.s3_region = _env_str("AWS_REGION", c.s3_region)
        c.presign_ttl = _env_int("PENSPACE_PRESIGN_TTL", c.presign_ttl)
        return c

    def to_dict(self) -> dict:
        return asdict(self)
