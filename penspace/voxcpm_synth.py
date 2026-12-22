"""VoxCPM2 generation, for the languages Qwen3-TTS cannot speak (Hindi).

Same surface as synth.Synthesizer — load(), iter_synthesize() yielding
ChunkAudio, decode_seconds — so the runner treats the two alike. Differences
that matter:

- One sentence per call. VoxCPM2's generate takes a single text; there is no
  batch dimension to fill, so batch_size does not apply here.
- The voice prompt is built ONCE (build_prompt_cache) and reused for every
  sentence, as Synthesizer.clone_prompt does for Qwen: re-encoding the
  reference per sentence would be slower and drift.
- NOT safe to call from two threads at once: the model holds one static KV
  cache (MiniCPM4 setup_cache, batch size 1) that every generation writes.
  The worker's --concurrency shares one Runner across threads, so loading
  and every generation hold a lock; Hindi sentences render one at a time
  per pod however many lanes run.
- VoxCPM2 speaks at 48 kHz. Output is resampled to cfg.voxcpm_sample_rate
  (24 kHz by default) so the chunk cache, trimming, stretch, loudness and
  encode see exactly what they see from Qwen.

The voxcpm package is imported lazily, so the text stages and the tests run
on machines without it.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import List, Optional

import numpy as np

from . import runtime
from .config import Config
from .synth import ChunkAudio

log = logging.getLogger(__name__)

# Upper bound on generated audio tokens per sentence, scaled by its length so a
# short sentence cannot run on for minutes (the same bound VoiceStudio uses).
MAX_LEN_CEILING = 4096
MAX_LEN_FLOOR = 256
MAX_LEN_PER_CHAR = 6


def max_len_for(text: str) -> int:
    return min(MAX_LEN_CEILING, max(MAX_LEN_FLOOR, len(text) * MAX_LEN_PER_CHAR))


def prompt_args(cfg: Config) -> Optional[dict]:
    """Keyword arguments for build_prompt_cache, or None for the model's own voice.

    Raises when the chosen mode needs something the config does not have,
    rather than quietly narrating in a voice nobody picked.
    """
    mode = cfg.voxcpm_clone_mode
    if mode == "none":
        return None
    audio, text = cfg.voxcpm_reference
    if not audio:
        raise ValueError(
            f"PENSPACE_VOXCPM_CLONE={mode} needs a reference recording "
            "(PENSPACE_VOXCPM_REF_AUDIO, or PENSPACE_REF_AUDIO)"
        )
    args: dict = {}
    if mode in ("reference", "both"):
        args["reference_wav_path"] = audio
    if mode in ("continuation", "both"):
        if not text:
            raise ValueError(
                f"PENSPACE_VOXCPM_CLONE={mode} needs the reference transcript "
                "(PENSPACE_VOXCPM_REF_TEXT, or PENSPACE_REF_TEXT)"
            )
        args["prompt_wav_path"] = audio
        args["prompt_text"] = text
    return args


def check_reference(cfg: Config) -> None:
    """Refuse to start when the reference recording is not on disk.

    The images point PENSPACE_VOXCPM_REF_AUDIO at the Network Volume, where
    the Hindi voice is copied by hand. A pod without it must fail its Hindi
    jobs loudly, before downloading several GB of weights, not narrate them
    in some other voice.
    """
    args = prompt_args(cfg)
    if args is None:
        return
    path = args.get("reference_wav_path") or args.get("prompt_wav_path")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Hindi voice reference not found at {path}. Copy amit_hindi_ref.wav "
            "onto the Network Volume (DEPLOY_RUNPOD.md §5b) or set PENSPACE_VOXCPM_REF_AUDIO."
        )


def resample(wav: np.ndarray, source: int, target: int) -> np.ndarray:
    if not target or source == target or wav.size == 0:
        return wav
    import librosa

    return librosa.resample(wav, orig_sr=source, target_sr=target).astype(np.float32)


class VoxCPMSynthesizer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._model = None
        self._torch = None
        self._prompt_cache = None
        self._native_rate: Optional[int] = None
        self._lock = threading.Lock()
        # Kept for the runner's per-chapter stage log; VoxCPM2 decodes inside
        # generate, so there is no separate decode stage to time.
        self.decode_seconds = 0.0

    @property
    def sample_rate(self) -> int:
        return self.cfg.voxcpm_sample_rate or (self._native_rate or 48000)

    def load(self):
        with self._lock:
            self._load_locked()

    def _load_locked(self):
        if self._model is not None:
            return
        check_reference(self.cfg)
        import torch
        from voxcpm import VoxCPM

        self._torch = torch
        device = runtime.resolve_device(self.cfg.device)
        log.info("Loading %s on %s", self.cfg.voxcpm_model_path, device)
        self._model = VoxCPM.from_pretrained(
            self.cfg.voxcpm_model_path,
            # The denoiser is a separate ModelScope download for cleaning a
            # noisy reference; ours is a clean studio clip.
            load_denoiser=False,
            optimize=self.cfg.voxcpm_optimize,
            device=device,
        )
        tts = self._model.tts_model
        self._native_rate = int(getattr(tts, "sample_rate", 48000))
        log.info("VoxCPM2 speaks at %d Hz; output at %d Hz", self._native_rate, self.sample_rate)

        args = prompt_args(self.cfg)
        if args is None:
            log.info("VoxCPM2 voice: the model's own (no reference)")
        else:
            log.info("VoxCPM2 voice: %s mode from %s", self.cfg.voxcpm_clone_mode,
                     args.get("reference_wav_path") or args.get("prompt_wav_path"))
            self._prompt_cache = tts.build_prompt_cache(**args)

    def continuation_cache(self, wav_path: str, text: str):
        """A prompt that carries on from [text] as spoken in [wav_path].

        For header lines: generated on its own, "परिचय।" comes out slow and in a
        voice of its own; generated as the next words after one of the
        chapter's own sentences, it keeps that sentence's pace and pitch. The
        narrator's reference stays in (same voice); only the context is added.
        """
        self.load()
        reference = (prompt_args(self.cfg) or {}).get("reference_wav_path")
        with self._lock:
            return self._model.tts_model.build_prompt_cache(
                reference_wav_path=reference, prompt_wav_path=wav_path, prompt_text=text,
            )

    def iter_synthesize(
        self,
        texts: List[str],
        indices: Optional[List[int]] = None,
        seed: Optional[int] = None,
        speaker: Optional[str] = None,
        language: Optional[str] = None,
        prompt_cache=None,
    ):
        """Yield ChunkAudio per sentence. `speaker` and `language` are unused:
        the voice is the prompt, and VoxCPM2 reads the language off the text.
        [prompt_cache] replaces the voice prompt for these sentences only."""
        self.load()
        if indices is None:
            indices = list(range(len(texts)))
        tts = self._model.tts_model
        for offset, (index, text) in enumerate(zip(indices, texts)):
            if seed is not None:
                # Vary per sentence so a retry does not reproduce a failure.
                # (Global RNG: with --concurrency > 1 another lane may reseed it.)
                self._torch.manual_seed(seed + offset)
            max_len = max_len_for(text)
            with self._lock:
                wav, _, feat = tts.generate_with_prompt_cache(
                    target_text=text,
                    prompt_cache=self._prompt_cache if prompt_cache is None else prompt_cache,
                    max_len=max_len,
                    inference_timesteps=self.cfg.voxcpm_steps,
                    cfg_value=self.cfg.voxcpm_cfg,
                    # Upstream's guard against a sentence that runs on (audio far
                    # longer than its text): regenerate, at most twice.
                    retry_badcase=True,
                    retry_badcase_max_times=2,
                )
            audio = np.asarray(wav.squeeze(0).float().cpu().numpy(), dtype=np.float32).reshape(-1)
            audio = resample(audio, self._native_rate, self.cfg.voxcpm_sample_rate)
            # Hitting the ceiling means the sentence was cut off (or ran on and
            # was stopped). Upstream caps a sentence at 6 audio frames per text
            # token, under our max_len; the badcase retry fires at the same 6x.
            cap = min(int(len(tts.text_tokenizer(text)) * 6 + 10), max_len)
            frames = int(feat.shape[0]) if hasattr(feat, "shape") else 0
            truncated = frames >= cap - 1
            if truncated:
                log.warning("chunk %d hit VoxCPM2's %d-token ceiling and is likely truncated", index, max_len)
            yield ChunkAudio(index=index, wav=audio, sample_rate=self.sample_rate, truncated=truncated)
