"""VoxCPM2 on Nano-vLLM: the same model and voice, many sentences at once.

The voxcpm package (voxcpm_synth.py) generates one sentence per call.
nano-vllm-voxcpm (MIT) serves the same weights with continuous batching.
Measured on an RTX 4090 with the 199 sentences of one Hindi book (22 Dec
2026): 69x realtime with 32 at once, against 8x one at a time.

Same surface as VoxCPMSynthesizer, so the runner treats the two alike:
load(), iter_synthesize(), continuation_cache(), sample_rate. Differences:

- The model runs in a process of its own (the package's design), talked to
  from an asyncio loop on a background thread. Any number of worker lanes may
  generate at the same time; their sentences share one batch.
- Sentences come back in the order they finish, not the order asked for.
- If that process dies, or stops answering, it is started again once and the
  sentences still owed are generated there. Left dead, it would fail every
  chapter a pod claimed for the rest of the night.

Chosen with PENSPACE_VOXCPM_RUNTIME=nano; imported lazily.
"""

from __future__ import annotations

import asyncio
import atexit
import io
import json
import logging
import math
import os
import threading
from concurrent.futures import TimeoutError as FutureTimeout, as_completed
from typing import Dict, List, Optional

import numpy as np

from .config import Config
from .synth import ChunkAudio
from .voxcpm_synth import check_reference, max_len_for, prompt_args, resample

log = logging.getLogger(__name__)

# Upstream's guard against a sentence that runs on: at most this many audio
# frames per text token, plus ten; a sentence that reaches it is generated
# again, at most twice. (voxcpm does this itself; Nano-vLLM does not.)
FRAMES_PER_TOKEN = 6
RUN_ON_RETRIES = 2
RETRY_SEED_STEP = 1_000_003
# Longest wait for one call's sentences (a chapter at most). With every lane
# busy that is under a minute; this long means it hangs.
STALL_SECONDS = 300
START_SECONDS = 900


class _Server:
    """One running Nano-vLLM process and what is needed to talk to it."""

    def __init__(self, pool, tokenizer, info: dict, frame_samples: int, batch: int):
        self.pool = pool
        self.tokenizer = tokenizer
        self.encoder_rate = int(info["encoder_sample_rate"])
        self.output_rate = int(info["output_sample_rate"])
        self.frame_samples = frame_samples
        self.slots = asyncio.Semaphore(batch)

    @property
    def alive(self) -> bool:
        return all(s.process.is_alive() for s in self.pool.servers)


def frame_samples_of(model_dir: str) -> int:
    """Input samples per audio frame: the encoder's stride times the patch."""
    with open(os.path.join(model_dir, "config.json")) as f:
        config = json.load(f)
    return int(math.prod(config["audio_vae_config"]["encoder_rates"]) * config["patch_size"])


def padded_wav(path: str, rate: int, frame_samples: int, side: str) -> bytes:
    """[path] at [rate] as WAV bytes, filled with silence to whole frames.

    voxcpm fills a reference at its END and a prompt at its START. Nano-vLLM
    fills everything at the start; handed whole frames, it adds nothing.
    """
    import librosa
    import soundfile as sf

    wav, _ = librosa.load(path, sr=rate, mono=True)
    short = -len(wav) % frame_samples
    wav = np.pad(wav, (0, short) if side == "end" else (short, 0))
    out = io.BytesIO()
    sf.write(out, wav, rate, format="WAV", subtype="FLOAT")
    return out.getvalue()


class NanoVoxCPMSynthesizer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._server: Optional[_Server] = None
        self._voice: Optional[dict] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock = threading.Lock()
        # As in VoxCPMSynthesizer: decoding happens inside generation.
        self.decode_seconds = 0.0

    @property
    def sample_rate(self) -> int:
        return self.cfg.voxcpm_sample_rate or (self._server.output_rate if self._server else 48000)

    # --- the process ----------------------------------------------------------

    def load(self) -> None:
        self._ready()

    def _run(self, coroutine, timeout: float):
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result(timeout)

    def _ready(self) -> _Server:
        with self._lock:
            if self._server is None:
                check_reference(self.cfg)
                if self._loop is None:
                    self._loop = asyncio.new_event_loop()
                    threading.Thread(target=self._loop.run_forever, name="voxcpm-nano", daemon=True).start()
                    atexit.register(self.close)
                self._server = self._run(self._start(), START_SECONDS)
            if self._voice is None:
                self._voice = self._encode_voice(self._server)
            return self._server

    async def _start(self) -> _Server:
        from huggingface_hub import snapshot_download
        from nanovllm_voxcpm import VoxCPM
        from transformers import LlamaTokenizerFast

        path = self.cfg.voxcpm_model_path
        model_dir = path if os.path.isdir(path) else snapshot_download(repo_id=path)
        log.info("Loading %s on Nano-vLLM, up to %d sentences at once", path, self.cfg.voxcpm_batch)
        pool = VoxCPM.from_pretrained(
            model=model_dir,
            inference_timesteps=self.cfg.voxcpm_steps,
            max_num_seqs=self.cfg.voxcpm_batch,
            gpu_memory_utilization=self.cfg.voxcpm_gpu_memory,
            devices=[0],
        )
        try:
            await pool.wait_for_ready()
            return _Server(pool, LlamaTokenizerFast.from_pretrained(model_dir), await pool.get_model_info(),
                           frame_samples_of(model_dir), self.cfg.voxcpm_batch)
        except BaseException:
            await pool.stop()
            raise

    def _drop(self, server: _Server) -> None:
        """Forget a dead or stuck process; the next _ready() starts another."""
        with self._lock:
            if self._server is not server:
                return  # another lane already did
            self._server = None
        try:
            self._run(server.pool.stop(), 30)
        except Exception:  # noqa: BLE001 — it is being thrown away
            log.info("the old Nano-vLLM process did not stop by itself")

    def close(self) -> None:
        if self._server is not None:
            self._drop(self._server)

    # --- the voice ------------------------------------------------------------

    def _encode(self, server: _Server, path: str, side: str) -> bytes:
        wav = padded_wav(path, server.encoder_rate, server.frame_samples, side)
        return self._run(server.pool.encode_latents(wav, "wav"), STALL_SECONDS)

    def _encode_voice(self, server: _Server) -> dict:
        args = prompt_args(self.cfg) or {}
        voice = {}
        if "reference_wav_path" in args:
            voice["ref_audio_latents"] = self._encode(server, args["reference_wav_path"], "end")
        if "prompt_wav_path" in args:
            voice["prompt_latents"] = self._encode(server, args["prompt_wav_path"], "start")
            voice["prompt_text"] = args["prompt_text"]
        log.info("VoxCPM2 voice: %s mode from %s", self.cfg.voxcpm_clone_mode,
                 args.get("reference_wav_path") or args.get("prompt_wav_path") or "the model itself")
        return voice

    def continuation_cache(self, wav_path: str, text: str) -> dict:
        """A prompt that carries on from [text] as spoken in [wav_path]; the
        narrator's reference stays in. See VoxCPMSynthesizer."""
        server = self._ready()
        voice = {"prompt_latents": self._encode(server, wav_path, "start"), "prompt_text": text}
        if "ref_audio_latents" in self._voice:
            voice["ref_audio_latents"] = self._voice["ref_audio_latents"]
        return voice

    # --- generation -----------------------------------------------------------

    async def _one(self, server: _Server, text: str, voice: dict, seed: Optional[int]) -> tuple:
        cap = min(len(server.tokenizer.tokenize(text)) * FRAMES_PER_TOKEN + 10, max_len_for(text))
        async with server.slots:
            for attempt in range(RUN_ON_RETRIES + 1):
                frames = [f async for f in server.pool.generate(
                    text, max_generate_length=cap, cfg_value=self.cfg.voxcpm_cfg,
                    seed=None if seed is None else seed + RETRY_SEED_STEP * attempt, **voice)]
                truncated = len(frames) >= cap - 1
                if not truncated:
                    break
        wav = np.concatenate([np.asarray(f, dtype=np.float32).reshape(-1) for f in frames]) if frames \
            else np.zeros(0, dtype=np.float32)
        return wav, truncated

    def iter_synthesize(
        self,
        texts: List[str],
        indices: Optional[List[int]] = None,
        seed: Optional[int] = None,
        speaker: Optional[str] = None,
        language: Optional[str] = None,
        prompt_cache: Optional[dict] = None,
    ):
        """Yield ChunkAudio per sentence, as each finishes. Arguments as in
        VoxCPMSynthesizer.iter_synthesize."""
        if indices is None:
            indices = list(range(len(texts)))
        owed: Dict[int, tuple] = dict(enumerate(zip(indices, texts)))
        for attempt in (1, 2):
            server = self._ready()
            voice = self._voice if prompt_cache is None else prompt_cache
            jobs = {
                asyncio.run_coroutine_threadsafe(
                    self._one(server, text, voice, None if seed is None else seed + offset), self._loop): offset
                for offset, (_, text) in owed.items()
            }
            try:
                for job in as_completed(jobs, timeout=STALL_SECONDS):
                    wav, truncated = job.result()
                    index, text = owed[jobs[job]]
                    if truncated:
                        log.warning("chunk %d ran on and is likely truncated: %s", index, text[:60])
                    audio = resample(wav, server.output_rate, self.cfg.voxcpm_sample_rate)
                    del owed[jobs[job]]
                    yield ChunkAudio(index=index, wav=audio, sample_rate=self.sample_rate, truncated=truncated)
                return
            except Exception as exc:  # noqa: BLE001
                stuck = isinstance(exc, (TimeoutError, FutureTimeout))
                if not stuck and server.alive:
                    raise  # this sentence's own problem, not the process's
                self._drop(server)
                if attempt == 2:
                    raise
                log.warning("Nano-vLLM %s with %d sentences owed; starting it again",
                            "stopped answering" if stuck else "died", len(owed))
            finally:
                for job in jobs:
                    job.cancel()
