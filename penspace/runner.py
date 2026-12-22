"""Batch render orchestrator: text -> chunks -> audio -> QA -> master -> S3.

Resumable at chunk granularity. Re-running the same manifest re-uploads nothing
and re-synthesizes only chunks that are missing from the local cache, which
matters because you are paying per second for the GPU.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import audio as audio_mod
from . import headings
from .chunker import Chunk, chunk_text
from .config import Config
from .measuring import Measurer
from .normalize import normalize
from .qa import QAGate
from .storage import S3Storage, render_key
from .synth import ChunkAudio, Synthesizer

log = logging.getLogger(__name__)

RETRY_SEED_BASE = 1_000
# Extra takes of a header line; far from the retry seeds so they never repeat one.
HEADING_SEED_BASE = 50_000
# And re-generated body sentences.
BODY_SEED_BASE = 90_000


@dataclass
class SummaryJob:
    id: str
    text: str
    title: Optional[str] = None
    author: Optional[str] = None
    # The language to narrate IN — "German", "Japanese", as the model names
    # them. Absent means the endpoint's configured default, which is what every
    # job was before this and keeps older callers working unchanged.
    language: Optional[str] = None


@dataclass
class RenderResult:
    id: str
    render_id: str
    duration: float
    chunk_count: int
    audio_path: Optional[Path] = None
    timing_path: Optional[Path] = None
    audio_key: Optional[str] = None
    timing_key: Optional[str] = None
    failed_chunks: List[int] = field(default_factory=list)
    max_wer: float = 0.0
    skipped: bool = False
    # What produced this audio, so the backend can keep a track record of
    # which book was narrated with which pauses, speed, voice and build.
    render_settings: Dict = field(default_factory=dict)
    rendered_at: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "render_id": self.render_id,
            "duration": round(self.duration, 3),
            "chunk_count": self.chunk_count,
            "audio_key": self.audio_key,
            "timing_key": self.timing_key,
            "failed_chunks": self.failed_chunks,
            "max_wer": round(self.max_wer, 4),
            "render_settings": self.render_settings,
            "rendered_at": self.rendered_at,
        }


MIN_REF_SECONDS = 3.0
IDEAL_REF_SECONDS = 10.0


def _reference_fingerprint(cfg: Config) -> str:
    """Hash the reference recording's bytes, not just its path."""
    if not cfg.is_clone or not cfg.ref_audio:
        return ""
    path = Path(cfg.ref_audio)
    if not path.exists():
        return cfg.ref_audio  # URL or base64: fall back to the string itself
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return f"{digest}:{cfg.ref_text or ''}:{cfg.x_vector_only}"


def _voxcpm_fingerprint(cfg: Config) -> str:
    """The VoxCPM2 reference's bytes and transcript, as for Qwen's; "" with none."""
    if cfg.voxcpm_clone_mode == "none":
        return ""
    audio, text = cfg.voxcpm_reference
    if not audio:
        return ""
    path = Path(audio)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else audio
    return f"{digest}:{text or ''}"


def prepare_clone(cfg: Config) -> Config:
    """Validate the reference recording and fill in its transcript.

    ICL cloning needs the transcript of the reference audio. Rather than making
    you type it, transcribe it with the Whisper model already present for the
    QA gate.
    """
    if not cfg.is_clone:
        return cfg
    if not cfg.ref_audio:
        raise ValueError("voice_mode='clone' requires --ref-audio")

    path = Path(cfg.ref_audio)
    if path.exists():
        import soundfile as sf

        info = sf.info(str(path))
        log.info(
            "reference: %.1fs, %d Hz, %d channel(s)",
            info.duration,
            info.samplerate,
            info.channels,
        )
        if info.duration < MIN_REF_SECONDS:
            raise ValueError(
                f"reference audio is {info.duration:.1f}s; the model needs at "
                f"least {MIN_REF_SECONDS:.0f}s"
            )
        if info.duration < IDEAL_REF_SECONDS:
            log.warning(
                "reference is only %.1fs; %.0f-30s of clean speech clones "
                "noticeably better",
                info.duration,
                IDEAL_REF_SECONDS,
            )

    if cfg.ref_text or cfg.x_vector_only:
        return cfg

    log.info("no --ref-text given; transcribing the reference with Whisper")
    cfg.ref_text = QAGate(cfg).transcribe_file(str(path))
    log.info("reference transcript: %s", cfg.ref_text)
    if not cfg.ref_text.strip():
        raise ValueError(
            "Whisper heard nothing in the reference audio. Check it contains "
            "clear speech, or pass --ref-text manually."
        )
    return cfg


def load_manifest(path: Path) -> List[SummaryJob]:
    """Read a JSONL manifest of summaries.

    Each line: {"id", "title"?, "author"?, "language"?, and one of "text" | "text_file"}.
    "language" is the model's name for it ("Hindi"); absent = the configured one.
    """
    jobs: List[SummaryJob] = []
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        row = json.loads(line)
        if "id" not in row:
            raise ValueError(f"{path}:{lineno} missing required field 'id'")

        text = row.get("text")
        if text is None:
            text_file = row.get("text_file")
            if not text_file:
                raise ValueError(f"{path}:{lineno} needs either 'text' or 'text_file'")
            text = (path.parent / text_file).read_text()

        jobs.append(
            SummaryJob(
                id=row["id"],
                text=text,
                title=row.get("title"),
                author=row.get("author"),
                language=row.get("language"),
            )
        )
    return jobs


class Runner:
    def __init__(
        self,
        cfg: Config,
        work_dir: Path,
        storage: Optional[S3Storage] = None,
    ):
        self.cfg = cfg
        self.work_dir = Path(work_dir)
        self.storage = storage
        self.synth = Synthesizer(cfg)
        # VoxCPM2, for languages Qwen cannot speak. Built on first use so a
        # pod that never sees such a job never imports or loads it.
        self._voxcpm = None
        self._voxcpm_lock = threading.Lock()
        self._measure = Measurer(cfg.measure_workers)
        self.qa = QAGate(cfg) if cfg.qa_enabled else None

    def _engine(self, language: str):
        """The synthesizer that narrates [language]."""
        if self.cfg.engine_for(language) != "voxcpm":
            return self.synth
        # Locked: worker lanes share this Runner, and two lanes building their
        # own would load VoxCPM2 twice next to Qwen on one GPU.
        with self._voxcpm_lock:
            if self._voxcpm is None:
                if self.cfg.voxcpm_runtime == "nano":
                    from .voxcpm_nano import NanoVoxCPMSynthesizer as Engine
                else:
                    from .voxcpm_synth import VoxCPMSynthesizer as Engine

                self._voxcpm = Engine(self.cfg)
        return self._voxcpm

    def _render_settings(self, language: str) -> Dict:
        """Everything that shapes how a chapter sounds, recorded with it.

        Deliberately a superset of the render id: pauses and speed are not in
        the id yet, which is exactly why they have to be written down here.
        """
        # Paced for this language: Hindi records its own pauses and speed.
        c = self.cfg.paced_for(language)
        voxcpm = c.engine_for(language) == "voxcpm"
        fingerprint = _voxcpm_fingerprint(c) if voxcpm else _reference_fingerprint(c)
        ref_audio = c.voxcpm_reference[0] if voxcpm else c.ref_audio
        if voxcpm and c.voxcpm_clone_mode == "none":
            ref_audio = None
        settings = {
            # The model that narrated THIS chapter: Hindi and English chapters
            # of one book come from different models.
            "model": c.model_path_for(language),
            "engine": "voxcpm" if voxcpm else "qwen",
            "voice_ref": os.path.basename(ref_audio) if ref_audio else None,
            "voice_ref_sha": fingerprint.split(":", 1)[0] if fingerprint else None,
            "language": language,
            "sentence_gap_ms": c.sentence_gap_ms,
            "paragraph_gap_ms": c.paragraph_gap_ms,
            "heading_lead_gap_ms": c.heading_lead_gap_ms,
            "heading_gap_ms": c.heading_gap_ms,
            "lead_in_ms": c.lead_in_ms,
            "tail_ms": c.tail_ms,
            "speech_rate": c.speech_rate,
            "target_lufs": c.target_lufs,
            "bitrate": c.bitrate,
            # VoxCPM2 decodes inside generation, and batches only on Nano-vLLM.
            "batch_size": (c.voxcpm_batch if c.voxcpm_runtime == "nano" else 1) if voxcpm else c.batch_size,
            "decoder_device": "model" if voxcpm else c.decoder_device,
            # Baked into the image at build time (Dockerfile ARG GIT_SHA).
            "renderer_version": os.environ.get("PENSPACE_RENDERER_VERSION") or "unknown",
        }
        if voxcpm:
            settings.update({
                "voxcpm_clone_mode": c.voxcpm_clone_mode,
                "voxcpm_runtime": c.voxcpm_runtime,
                "voxcpm_steps": c.voxcpm_steps,
                "voxcpm_cfg": c.voxcpm_cfg,
                "heading_takes": c.voxcpm_heading_takes,
                "heading_max_tempo": c.voxcpm_heading_max_tempo,
                "body_takes": c.voxcpm_body_takes,
                "clause_gap_ms": c.clause_gap_ms,
                "sample_rate": c.voxcpm_sample_rate or "native",
            })
        return settings

    def _render_id(self, normalized_text: str, language: str, chunks: Sequence[Chunk] = ()) -> str:
        """Identity of this render: change the text or the voice, get a new id.

        For VoxCPM2 the way the text was cut into [chunks] is part of the id:
        the chunk cache is by number, so a chapter cut differently by newer
        code must not pick up sentences saved under the old numbering.
        """
        if self.cfg.engine_for(language) == "voxcpm":
            return self._voxcpm_render_id(normalized_text, language, chunks)
        fingerprint = "\x00".join(
            [
                normalized_text,
                self.cfg.active_model_path,
                self.cfg.voice_mode,
                # Swapping the reference recording changes the voice, so it has
                # to change the render id too.
                _reference_fingerprint(self.cfg),
                self.cfg.speaker,
                # THE JOB'S language, not the endpoint's. The same text narrated
                # in two languages is two different recordings, and an id that
                # could not tell them apart would let the S3 skip hand back the
                # wrong one.
                language,
                self.cfg.instruct,
                str(self.cfg.max_chunk_chars),
                str(self.cfg.target_lufs),
                self.cfg.bitrate,
            ]
            # Only when it is in use, so every render made at the model's own
            # pace keeps the id (and S3 key) it already has.
            + ([f"rate={self.cfg.speech_rate}"] if self.cfg.speech_rate != 1.0 else [])
        )
        return hashlib.sha256(fingerprint.encode()).hexdigest()[:12]

    def _voxcpm_render_id(self, normalized_text: str, language: str, chunks: Sequence[Chunk] = ()) -> str:
        """Its own id shape: everything that changes a VoxCPM2 recording, and a
        leading tag so it can never collide with a Qwen render's id."""
        c = self.cfg.paced_for(language)
        fingerprint = "\x00".join([
            "voxcpm",
            normalized_text,
            c.voxcpm_model_path,
            c.voxcpm_clone_mode,
            _voxcpm_fingerprint(c),
            language,
            str(c.voxcpm_steps),
            str(c.voxcpm_cfg),
            str(c.voxcpm_sample_rate),
            str(c.max_chunk_chars),
            str(c.target_lufs),
            c.bitrate,
            f"rate={c.speech_rate}",
            f"headings=continue{c.voxcpm_heading_takes}x{c.voxcpm_heading_max_tempo}both",
            f"body=continue{c.voxcpm_body_takes}",
            "\x1f".join(ch.text for ch in chunks),
        ]
            # Only when it is not the standard one, so every chapter already
            # recorded keeps the id (and S3 key) it has.
            + ([f"runtime={c.voxcpm_runtime}"] if c.voxcpm_runtime != "standard" else [])
        )
        return hashlib.sha256(fingerprint.encode()).hexdigest()[:12]

    # --- body sentences (VoxCPM2) --------------------------------------------

    def _check_body(
        self, out_dir: Path, chunks: List[Chunk], audios: Dict[int, ChunkAudio], language: str
    ) -> tuple[Dict[str, dict], List[int]]:
        """Re-generate body sentences that do not sound like their chapter.

        VoxCPM2 draws every sentence afresh, and now and then one comes out in
        another register whatever its text: no rule about where to cut can
        prevent that, so each is measured (headings.off_voice). An outlier is
        generated again as the continuation of a good sentence beside it, and
        the take nearest the chapter's voice — the first one included — kept.

        Returns ({"<chunk index>": what was wrong and what was done}, the
        sentences with no usable audio at all). The second list is reported as
        failed chunks, which the backend refuses to publish.
        """
        c = self.cfg
        if c.engine_for(language) != "voxcpm":
            return {}, []
        if c.voxcpm_body_takes <= 0:
            return {}, [i for i, a in audios.items() if a.truncated]
        path = out_dir / "voice_checks.json"
        record: Dict[str, dict] = json.loads(path.read_text()) if path.exists() else {}
        header = set(headings.header_indices(chunks))
        text = {ch.index: ch.text for ch in chunks if ch.index not in header}
        voices = dict(zip(text, self._measure([(audios[i].wav, audios[i].sample_rate, t) for i, t in text.items()])))
        heard = [v for v in voices.values() if v]
        unusable = [i for i in text if voices[i] is None or audios[i].truncated]
        if len(heard) < 5:
            # Too few to say what this chapter's voice is.
            return record, unusable
        body = headings.typical(heard)

        def why(i: int) -> str:
            return headings.off_voice(voices[i], body, audios[i].truncated)

        good = {i: t for i, t in text.items() if not why(i)}
        todo = [i for i in text if why(i)
                and record.get(str(i), {}).get("audio") != headings.fingerprint(audios[i].wav)]
        engine = self._engine(language)
        for i in todo:
            first, best, tries = why(i), headings.distance(voices[i], body, audios[i].truncated), 0
            # Tried in an earlier render: draw new takes, not the same ones.
            before = record.get(str(i), {}).get("takes", 0)
            near = headings.neighbour(i, good)
            cache = engine.continuation_cache(str(self._chunk_path(out_dir, near)), text[near]) if near is not None else None
            for round_ in range(1, 3):
                n = c.voxcpm_body_takes
                tries += n
                # One call for the round: an engine that batches makes the
                # takes together. Each still gets a seed of its own (+0, +1…).
                takes = list(engine.iter_synthesize(
                    [text[i]] * n, [i] * n, seed=BODY_SEED_BASE * round_ + 1 + i + 1000 * before,
                    language=language, prompt_cache=cache))
                for take, voice in zip(takes, self._measure([(t.wav, t.sample_rate, text[i]) for t in takes])):
                    d = headings.distance(voice, body, take.truncated)
                    if d < best:
                        best, audios[i], voices[i] = d, take, voice
                if not why(i):
                    break
            left = why(i)
            if voices[i] is not None and not audios[i].truncated:
                self._save_chunk(out_dir, audios[i])
            record[str(i)] = {"was": first, "takes": before + tries, "continued_from": near, "left": left,
                              "audio": headings.fingerprint(audios[i].wav)}
            path.write_text(json.dumps(record, ensure_ascii=False))
            log.log(logging.WARNING if left else logging.INFO, "sentence %d sounded off (%s); %d takes, %s: %s",
                    i, first, tries, f"still {left}" if left else "fixed", text[i][:60])
        return record, [i for i in text if voices[i] is None or audios[i].truncated]

    # --- header lines (VoxCPM2) ---------------------------------------------

    def _polish_headings(
        self, out_dir: Path, chunks: List[Chunk], audios: Dict[int, ChunkAudio], language: str
    ) -> Dict[str, dict]:
        """Best-of-N takes for a chapter's header lines, and the tempo each is
        played at; see headings.py. VoxCPM2 languages only — Qwen's headings
        were never the problem. Returns {"<chunk index>": {"takes", "chose",
        "tempo"}}, also kept in headings.json so a resumed render neither
        re-generates nor re-judges a line it already settled.
        """
        c = self.cfg
        if c.engine_for(language) != "voxcpm":
            return {}
        wanted = headings.header_indices(chunks)
        if not wanted or (c.voxcpm_heading_takes <= 0 and c.voxcpm_heading_max_tempo <= 1.0):
            return {}
        path = out_dir / "headings.json"
        record: Dict[str, dict] = json.loads(path.read_text()) if path.exists() else {}
        # A line counts as settled only while its audio is the take that was
        # judged: re-generated since (a garbled heading deleted and rendered
        # again), it is judged again rather than given the old take's tempo.
        todo = [i for i in wanted
                if record.get(str(i), {}).get("audio") != headings.fingerprint(audios[i].wav)]
        if todo:
            by_index = {ch.index: ch for ch in chunks}
            header = set(wanted)
            body = headings.body_voice([
                (audios[ch.index].wav, audios[ch.index].sample_rate, ch.text)
                for ch in chunks if ch.index not in header
            ], self._measure)
            if body is None:
                log.info("no body sentences to match header lines against; left as generated")
                return {}
            # Never carry on from a sentence that itself still sounds off.
            checks = out_dir / "voice_checks.json"
            off = {int(i) for i, r in json.loads(checks.read_text()).items() if r["left"]} if checks.exists() else set()
            # Nor from one that was cut off: it has no file to carry on from.
            off |= {ch.index for ch in chunks if not self._chunk_path(out_dir, ch.index).exists()}
            prompt = headings.prompt_index(chunks, header | off) if c.voxcpm_heading_takes > 0 else None
            # No takes asked for (or no sentence to continue from): judge the
            # line as first generated, and only match its speed.
            takes: Dict[int, List[ChunkAudio]] = {i: [] if prompt is not None else [audios[i]] for i in todo}
            if prompt is not None:
                engine = self._engine(language)
                cache = engine.continuation_cache(str(self._chunk_path(out_dir, prompt)), by_index[prompt].text)
                for k in range(1, c.voxcpm_heading_takes + 1):
                    for item in engine.iter_synthesize(
                        [by_index[i].text for i in todo], todo,
                        seed=HEADING_SEED_BASE * k, language=language, prompt_cache=cache,
                    ):
                        takes[item.index].append(item)
            for i in todo:
                pos, voice = headings.pick(
                    [(t.wav, t.sample_rate, by_index[i].text, t.truncated) for t in takes[i]], body, self._measure
                )
                if voice is None and prompt is not None:
                    # Every continuation take unusable: keep the original.
                    pos, voice = None, headings.measure(audios[i].wav, audios[i].sample_rate, by_index[i].text)
                elif prompt is not None:
                    audios[i] = takes[i][pos]
                    self._save_chunk(out_dir, audios[i])
                tempo = headings.tempo_for(voice, body, c.voxcpm_heading_max_tempo) if voice else 1.0
                record[str(i)] = {
                    "takes": len(takes[i]) if prompt is not None else 0,
                    "chose": pos + 1 if pos is not None and prompt is not None else 0,
                    "continued_from": prompt,
                    "tempo": tempo,
                    "audio": headings.fingerprint(audios[i].wav),
                }
                log.info("header line %d %r: %s, played at %.2fx", i, by_index[i].text,
                         f"take {pos + 1} of {len(takes[i])} continuing sentence {prompt}"
                         if record[str(i)]["chose"] else "as first generated", tempo)
            path.write_text(json.dumps(record, indent=2))
        return {k: v for k, v in record.items() if int(k) in set(wanted)}

    # --- chunk-level cache -------------------------------------------------

    def _chunk_path(self, out_dir: Path, index: int) -> Path:
        return out_dir / "chunks" / f"{index:04d}.wav"

    def _load_cached(self, out_dir: Path, chunks: List[Chunk]) -> Dict[int, ChunkAudio]:
        import soundfile as sf

        cached: Dict[int, ChunkAudio] = {}
        for chunk in chunks:
            path = self._chunk_path(out_dir, chunk.index)
            if not path.exists():
                continue
            wav, sr = sf.read(path, dtype="float32")
            cached[chunk.index] = ChunkAudio(chunk.index, wav, sr, truncated=False)
        if cached:
            log.info("resuming with %d cached chunks", len(cached))
        return cached

    def _save_chunk(self, out_dir: Path, item: ChunkAudio):
        import soundfile as sf

        path = self._chunk_path(out_dir, item.index)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, item.wav, item.sample_rate, subtype="FLOAT")

    # --- generation + QA ---------------------------------------------------

    def _synthesize_chunks(
        self, out_dir: Path, chunks: List[Chunk], language: Optional[str] = None
    ) -> tuple[Dict[int, ChunkAudio], List[int], float]:
        audios = self._load_cached(out_dir, chunks)
        by_index = {c.index: c for c in chunks}
        engine = self._engine(language)

        # Shortest first, so each batch holds sentences of similar length. The
        # model decodes a whole batch until its LONGEST sentence is done, so a
        # 40-character sentence batched with a 250-character one sits finished
        # while the GPU keeps working for the long one. Measured on 30 real
        # chapters at batch size 8, document order spent 18,452 units of decode
        # work and length order 15,370 — 17% less, for nothing. Order of
        # generation is free to change: results are kept by chunk index, and
        # assembly walks the chunks in document order, not in this order.
        todo = sorted(
            (c for c in chunks if c.index not in audios), key=lambda c: len(c.text)
        )
        if todo:
            log.info("synthesizing %d chunks", len(todo))
            started = time.perf_counter()
            done = 0
            # Save as each batch lands. Anything already on disk survives a
            # crash, a kill, or a machine that runs out of memory.
            for item in engine.iter_synthesize(
                [c.text for c in todo], [c.index for c in todo], language=language
            ):
                audios[item.index] = item
                # A Hindi sentence that was cut off is not kept: the cache does
                # not remember that it was, and a resumed render would trust it.
                if engine is self.synth or not item.truncated:
                    self._save_chunk(out_dir, item)
                done += 1
                if done % 10 == 0 or done == len(todo):
                    elapsed = time.perf_counter() - started
                    rate = done / elapsed if elapsed else 0
                    remaining = (len(todo) - done) / rate if rate else 0
                    log.info(
                        "  %d/%d chunks (%.1f/min, ~%.0f min left)",
                        done,
                        len(todo),
                        rate * 60,
                        remaining / 60,
                    )

        # The QA gate transcribes with an English Whisper model
        # (whisper_model "small.en", language="en"). On Hindi it would fail
        # every sentence and re-render each one max_retries times for nothing.
        if self.qa is None or engine is not self.synth:
            if self.qa is not None:
                log.info("QA skipped for %s: the Whisper gate is English-only", language)
            return audios, [], 0.0

        pending = [c.index for c in chunks]
        worst = 0.0
        failed: List[int] = []

        for attempt in range(self.cfg.max_retries + 1):
            failed = []
            for index in pending:
                item = audios[index]
                result = self.qa.check(
                    index, item.wav, item.sample_rate, by_index[index].text
                )
                worst = max(worst, result.wer)
                if not result.passed or item.truncated:
                    failed.append(index)

            if not failed or attempt == self.cfg.max_retries:
                break

            log.info(
                "retry %d/%d for %d chunks",
                attempt + 1,
                self.cfg.max_retries,
                len(failed),
            )
            for item in engine.iter_synthesize(
                [by_index[i].text for i in failed],
                failed,
                seed=RETRY_SEED_BASE * (attempt + 1),
                language=language,
            ):
                audios[item.index] = item
                self._save_chunk(out_dir, item)
            pending = failed

        return audios, failed, worst

    # --- per-summary -------------------------------------------------------

    def render(self, job: SummaryJob) -> RenderResult:
        started = time.perf_counter()
        language = job.language or self.cfg.language
        text = normalize(job.text, language)
        chunks = chunk_text(text, self.cfg.max_chunk_chars, self.cfg.heading_max_chars,
                            self.cfg.one_sentence_per_chunk, language=language)
        if not chunks:
            raise ValueError(f"{job.id}: no text to synthesize after normalization")

        render_id = self._render_id(text, language, chunks)
        out_dir = self.work_dir / job.id / render_id
        out_dir.mkdir(parents=True, exist_ok=True)
        audio_path = out_dir / "audio.m4a"
        timing_path = out_dir / "timing.json"

        audio_key = timing_key = None
        if self.storage:
            audio_key = render_key(self.cfg.s3_prefix, job.id, render_id, "audio.m4a")
            timing_key = render_key(self.cfg.s3_prefix, job.id, render_id, "timing.json")

        # Already rendered and uploaded: nothing to do.
        existing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
        # ...unless a sentence of it was cut off (Hindi). The backend refused
        # that audio; "already rendered", with the failure forgotten, would
        # have it published on the next Generate. Render it again instead.
        if existing.get("failed_chunks"):
            log.warning("%s: earlier render had unusable sentences %s, rendering again",
                        job.id, existing["failed_chunks"])
        elif audio_path.exists() and (not self.storage or self.storage.exists(audio_key)):
            log.info("%s already rendered (%s), skipping", job.id, render_id)
            return RenderResult(
                id=job.id,
                render_id=render_id,
                duration=existing.get("duration", 0.0),
                chunk_count=len(chunks),
                audio_path=audio_path,
                timing_path=timing_path,
                audio_key=audio_key,
                timing_key=timing_key,
                skipped=True,
                render_settings=existing.get("settings") or self._render_settings(language),
                rendered_at=existing.get("rendered_at"),
            )

        log.info("%s: %d chunks (render %s)", job.id, len(chunks), render_id)
        # Where each chapter's wall time goes. Synthesis is split into decode
        # (codes -> waveform) and the rest (generation, mostly), because the
        # two compete for different hardware depending on decoder_device.
        # "generate" also holds Whisper QA and its retries when QA is on.
        stages = {"prepare": time.perf_counter() - started}
        engine = self._engine(language)
        decode_before = engine.decode_seconds
        mark = time.perf_counter()
        audios, failed, worst_wer = self._synthesize_chunks(out_dir, chunks, language)
        synth_s = time.perf_counter() - mark
        stages["decode"] = engine.decode_seconds - decode_before
        stages["generate"] = synth_s - stages["decode"]

        mark = time.perf_counter()
        voice_record, unusable = self._check_body(out_dir, chunks, audios, language)
        header_record = self._polish_headings(out_dir, chunks, audios, language)
        if self.cfg.engine_for(language) == "voxcpm":
            # Headings included: one still cut off after its takes counts too.
            heads = set(headings.header_indices(chunks))
            unusable = sorted((set(unusable) - heads) | {i for i in heads if audios[i].truncated})
            failed = sorted(set(failed) | set(unusable))
        stages["headings"] = time.perf_counter() - mark

        mark = time.perf_counter()
        wav, sample_rate, timings = audio_mod.assemble(
            list(audios.values()), chunks, self.cfg.paced_for(language),
            tempos={int(i): r["tempo"] for i, r in header_record.items()},
        )
        stages["assemble"] = time.perf_counter() - mark
        mark = time.perf_counter()
        wav = audio_mod.master(wav, sample_rate, self.cfg)
        stages["master"] = time.perf_counter() - mark
        duration = len(wav) / sample_rate

        mark = time.perf_counter()
        audio_mod.encode(
            wav, sample_rate, audio_path, self.cfg, title=job.title, artist=job.author
        )
        settings = self._render_settings(language)
        rendered_at = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        audio_mod.write_timing_map(
            timings,
            timing_path,
            duration,
            metadata={
                "id": job.id,
                "title": job.title,
                "author": job.author,
                "render_id": render_id,
                "voice": {
                    "model": settings["model"],
                    "speaker": self.cfg.speaker,
                    "language": language,
                    "instruct": self.cfg.instruct,
                },
                "sample_rate": sample_rate,
                "settings": settings,
                "rendered_at": rendered_at,
                **({"header_lines": header_record} if header_record else {}),
                **({"voice_checks": voice_record} if voice_record else {}),
                **({"failed_chunks": unusable} if unusable else {}),
            },
        )

        stages["encode"] = time.perf_counter() - mark

        mark = time.perf_counter()
        if self.storage:
            self.storage.upload(audio_path, audio_key)
            self.storage.upload(timing_path, timing_key)
        stages["upload"] = time.perf_counter() - mark
        self._log_stages(job.id, render_id, text, len(chunks), duration, stages,
                         time.perf_counter() - started)

        if failed:
            log.error(
                "%s: %d chunks still failing QA after %d retries: %s",
                job.id,
                len(failed),
                self.cfg.max_retries,
                failed,
            )

        return RenderResult(
            id=job.id,
            render_id=render_id,
            duration=duration,
            chunk_count=len(chunks),
            audio_path=audio_path,
            timing_path=timing_path,
            audio_key=audio_key,
            timing_key=timing_key,
            failed_chunks=failed,
            max_wer=worst_wer,
            render_settings=settings,
            rendered_at=rendered_at,
        )

    def _log_stages(self, job_id, render_id, text, chunk_count, duration, stages, wall):
        """One greppable line per chapter: `stages` plus the derived rates."""
        chars = len(text)
        line = " ".join(f"{name}={secs:.1f}s" for name, secs in stages.items())
        log.info(
            "stages %s render=%s chars=%d chunks=%d audio=%.1fs wall=%.1fs "
            "chars_per_s=%.1f realtime=%.1fx batch=%d %s",
            job_id, render_id, chars, chunk_count, duration, wall,
            chars / wall if wall else 0.0, duration / wall if wall else 0.0,
            self.cfg.batch_size, line,
        )

    def run(self, jobs: List[SummaryJob]) -> List[RenderResult]:
        results: List[RenderResult] = []
        for i, job in enumerate(jobs, 1):
            log.info("[%d/%d] %s", i, len(jobs), job.id)
            try:
                results.append(self.render(job))
            except Exception:
                # One bad summary must not abandon the rest of a paid GPU session.
                log.exception("%s failed to render", job.id)
                if len(jobs) == 1:
                    raise
        return results


def audition(
    cfg: Config,
    text: str,
    speakers: List[str],
    out_dir: Path,
) -> List[dict]:
    """Render the same passage in several voices so you can pick one.

    Also reports the realtime factor per voice, which is the number that tells
    you how long a full catalog render will actually take on this machine.
    """
    import soundfile as sf

    normalized = normalize(text)
    chunks = chunk_text(normalized, cfg.max_chunk_chars, cfg.heading_max_chars, cfg.one_sentence_per_chunk)
    if not chunks:
        raise ValueError("no text to synthesize after normalization")

    out_dir.mkdir(parents=True, exist_ok=True)
    synth = Synthesizer(cfg)
    results: List[dict] = []

    # Load before timing starts. Otherwise the first voice absorbs the whole
    # model-load cost and its realtime factor is meaningless.
    load_started = time.perf_counter()
    synth.load()
    log.info("model loaded in %.1fs", time.perf_counter() - load_started)

    for speaker in speakers:
        log.info("auditioning %s (%d chunks)", speaker, len(chunks))
        started = time.perf_counter()
        audios = synth.synthesize(
            [c.text for c in chunks], [c.index for c in chunks], speaker=speaker
        )
        elapsed = time.perf_counter() - started

        wav, sample_rate, _ = audio_mod.assemble(audios, chunks, cfg)
        wav = audio_mod.master(wav, sample_rate, cfg)
        duration = len(wav) / sample_rate

        path = out_dir / f"{speaker.lower()}.wav"
        sf.write(path, wav, sample_rate)

        results.append(
            {
                "speaker": speaker,
                "path": str(path),
                "audio_seconds": round(duration, 2),
                "generation_seconds": round(elapsed, 2),
                "realtime_factor": round(duration / elapsed, 2) if elapsed else None,
            }
        )

    return results


def estimate(jobs: List[SummaryJob], cfg: Config) -> dict:
    """Dry-run: chunk everything and report the shape of the batch.

    Run this before starting a GPU so you know the chunk count and can catch
    normalization problems for free.
    """
    total_chunks = 0
    total_chars = 0
    oversized = 0
    per_job = []

    for job in jobs:
        language = job.language or cfg.language
        text = normalize(job.text, language)
        chunks = chunk_text(text, cfg.max_chunk_chars, cfg.heading_max_chars,
                            cfg.one_sentence_per_chunk, language=language)
        chars = sum(len(c.text) for c in chunks)
        total_chunks += len(chunks)
        total_chars += chars
        oversized += sum(1 for c in chunks if len(c.text) > cfg.max_chunk_chars)
        per_job.append(
            {"id": job.id, "chunks": len(chunks), "chars": chars}
        )

    # ~15 characters per second of speech at a normal narration pace.
    est_seconds = total_chars / 15.0
    return {
        "summaries": len(jobs),
        "chunks": total_chunks,
        "characters": total_chars,
        "oversized_chunks": oversized,
        "estimated_audio_hours": round(est_seconds / 3600.0, 2),
        "per_summary": per_job,
    }
