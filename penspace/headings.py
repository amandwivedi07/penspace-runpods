"""Make a VoxCPM2 heading sound like the sentences around it.

Each sentence is generated on its own, and a heading is the shortest thing a
chapter has: "परिचय।", "अंतर्दृष्टि 7 में से 1।". With so little text to go on
VoxCPM2 reads it in a voice of its own. Measured over 1,779 sentences of seven
Hindi books (Dec 2026): परिचय came out 27% slower than the body with almost no
pitch movement (19 Hz against 73), the insight line 10% slower with a break in
the middle of अंतर्दृष्टि, अंतिम विचार 9% slower and pitched higher. Listeners
heard exactly that: headings slow, and pronounced unlike the paragraphs.

Two steps, for the chapter's header lines only (its headings, and the title
and author lines that come before the first one):

1. Takes. Generate a few takes, each as the continuation of one of the
   chapter's own sentences (VoxCPM2's prompt mode), and keep the one closest
   to how the body sounds: speed, pitch, no pause in the middle. Tried on 8
   header lines of two books, the continuation takes cut the worst pitch
   mismatch from 135 Hz to 19 and left no heading slow after step 2, where
   takes generated on their own still left one 13% slow; all 8 were heard
   right by Whisper. Headings are one or two short lines a chapter: cheap.
2. Speed. Bring the chosen take to the body's speaking speed, by at most
   max_tempo either way (25% by default).

Nothing here needs a transcript or a Whisper model, so it runs on a pod.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .chunker import Chunk

# Frames quieter than this, relative to the clip's loudest, are not speech.
_SPEECH_DB = -30.0
_HOP_S = 0.01
# A silence inside a heading longer than this is a break the listener hears.
_PAUSE_S = 0.12
# How many body sentences to measure a chapter's voice on. Pitch tracking is
# the slow part; a spread of twenty is as good a picture as all of them.
_BODY_SAMPLE = 20


@dataclass
class Voice:
    """How a stretch of speech sounds, in the terms headings are judged by."""

    rate: float  # characters per second of speech (pauses excluded)
    pitch_range: float  # Hz between the 10th and 90th percentile of pitch
    longest_pause: float  # seconds of the longest silence inside the speech
    pitch: float = 0.0  # median pitch, Hz (0 = no voiced frames)


def header_indices(chunks: Sequence[Chunk]) -> List[int]:
    """The chapter's header lines: every heading, plus the title and author
    lines that come before the first heading (chapter 1's opening).

    Those opening lines are not headings to the chunker (two sentences share
    their paragraph), but they are just as short and come out just as slow.
    """
    heads = [c.index for c in chunks if c.is_heading]
    if not heads:
        return []
    first = heads[0]
    # Only a real opening: a few lines, not a chapter whose only heading
    # happens to sit at the end.
    opening = [c.index for c in chunks if c.index < first] if first <= 3 else []
    return sorted(set(opening) | set(heads))


# Devanagari marks that are not sounds of their own: danda, double danda,
# virama (joins a conjunct) and nukta (modifies the letter before it). Counted,
# they would make a conjunct-heavy word like अंतर्दृष्टि look faster than it is.
_SILENT = "\u0964\u0965\u094d\u093c"


def _letters(text: str) -> int:
    """Characters that are spoken: no spaces, punctuation or silent marks."""
    return sum(1 for ch in text
               if (ch.isalnum() or "\u0900" <= ch <= "\u097f") and ch not in _SILENT)


def measure(wav: np.ndarray, sample_rate: int, text: str) -> Optional[Voice]:
    """Speaking speed, pitch movement and the longest inner pause of one clip."""
    import librosa

    wav = np.asarray(wav, dtype=np.float32)
    trimmed, _ = librosa.effects.trim(wav, top_db=35)
    if trimmed.size < sample_rate * 0.1:
        return None
    hop = int(sample_rate * _HOP_S)
    rms = librosa.feature.rms(y=trimmed, frame_length=hop * 2, hop_length=hop)[0]
    speech = rms > rms.max() * 10 ** (_SPEECH_DB / 20)
    spoken_s = float(speech.sum()) * _HOP_S
    longest = run = 0
    for frame in speech:
        run = 0 if frame else run + 1
        longest = max(longest, run)
    letters = _letters(text)
    if not letters or spoken_s <= 0:
        return None

    pitch_range = pitch = 0.0
    y16 = librosa.resample(trimmed, orig_sr=sample_rate, target_sr=16000)
    f0, voiced, _ = librosa.pyin(y16, fmin=60, fmax=400, sr=16000, frame_length=1024)
    f0 = f0[voiced] if voiced is not None else np.array([])
    if f0.size >= 5:
        pitch_range = float(np.percentile(f0, 90) - np.percentile(f0, 10))
        pitch = float(np.median(f0))
    return Voice(rate=letters / spoken_s, pitch_range=pitch_range,
                 longest_pause=longest * _HOP_S, pitch=pitch)


def measure_each(clips: Sequence[tuple]) -> List[Optional[Voice]]:
    return [measure(*c) for c in clips]


def body_voice(clips: Sequence[tuple], measure_all=measure_each) -> Optional[Voice]:
    """The chapter's ordinary voice: medians over (wav, sample_rate, text) of
    its body sentences, sampled evenly through the chapter."""
    if not clips:
        return None
    step = max(1, len(clips) // _BODY_SAMPLE)
    voices = [v for v in measure_all(list(clips)[::step][:_BODY_SAMPLE]) if v]
    if not voices:
        return None
    return typical(voices)


def typical(voices: Sequence[Voice]) -> Voice:
    """The voice of a chapter: the median of its sentences' measurements."""
    return Voice(*(float(np.median([getattr(v, f) for v in voices]))
                   for f in ("rate", "pitch_range", "longest_pause", "pitch")))


def score(take: Optional[Voice], body: Voice, truncated: bool = False) -> float:
    """Distance of a take from the body's voice: lower is better.

    Speed, then pitch — its movement (a flat heading is the "different
    pronunciation" listeners hear) and its level (अंतिम विचार came out pitched
    well above the body) — and a break inside a short line is penalised hard:
    in a two-word heading it splits a word.
    """
    if take is None or truncated:
        return math.inf
    distance = abs(math.log(take.rate / body.rate))
    if body.pitch_range > 0:
        # Light: a one-word line cannot rise and fall like a whole sentence,
        # so some flatness is natural. Weighted to break ties, not to decide.
        distance += 0.1 * abs(math.log(max(take.pitch_range, 5.0) / body.pitch_range))
    if body.pitch > 0:
        distance += 2.0 * abs(math.log(max(take.pitch, 30.0) / body.pitch))
    distance += 4.0 * max(0.0, take.longest_pause - _PAUSE_S)
    return distance


# How far a body sentence may sit from its chapter before it is heard as a
# different voice. Measured on 1,807 body sentences of 66 Hindi chapters
# (22 Dec 2026): 98% are inside all three, and what is outside is what
# listeners pointed at ("क्रश इट!" was 11 semitones up). A shorter limit would
# re-generate ordinary expressive reading.
MAX_SEMITONES = 4.0
MAX_SPEED = 1.3
MAX_PAUSE_S = 1.0


def off_voice(voice: Optional[Voice], body: Voice, truncated: bool = False) -> str:
    """Why this sentence does not sound like its chapter; "" when it does."""
    if truncated:
        return "cut off"
    if voice is None:
        return "no speech"
    why = []
    if body.pitch > 0 and voice.pitch > 0:
        semitones = 12 * math.log2(voice.pitch / body.pitch)
        if abs(semitones) > MAX_SEMITONES:
            why.append(f"pitch {semitones:+.1f} semitones")
    if not 1 / MAX_SPEED <= voice.rate / body.rate <= MAX_SPEED:
        why.append(f"speed x{voice.rate / body.rate:.2f}")
    if voice.longest_pause > MAX_PAUSE_S:
        why.append(f"{voice.longest_pause:.1f} s silence inside")
    return ", ".join(why)


def distance(voice: Optional[Voice], body: Voice, truncated: bool = False) -> float:
    """score() for a body sentence: its own commas are allowed to pause."""
    if voice is None or truncated:
        return math.inf
    d = abs(math.log(voice.rate / body.rate))
    if body.pitch > 0:
        d += 2.0 * abs(math.log(max(voice.pitch, 30.0) / body.pitch))
    return d + 4.0 * max(0.0, voice.longest_pause - MAX_PAUSE_S)


def neighbour(index: int, good: Dict[int, str]) -> Optional[int]:
    """The sentence to re-generate [index] as the continuation of: the nearest
    good one of ordinary length, looking back first."""
    usable = [i for i, text in good.items() if 60 <= len(text) <= 160 and i != index]
    if not usable:
        return None
    return min(usable, key=lambda i: (abs(i - index) + (0.5 if i > index else 0)))


def prompt_index(chunks: Sequence[Chunk], header: set) -> Optional[int]:
    """The body sentence a header line is generated as the continuation of:
    the chapter's first of ordinary length (60–160 characters), else its
    longest. Short ones give the model too little to carry on from; long ones
    cost encoding time for nothing."""
    body = [c for c in chunks if c.index not in header]
    if not body:
        return None
    for c in body:
        if 60 <= len(c.text) <= 160:
            return c.index
    return max(body, key=lambda c: len(c.text)).index


def tempo_for(take: Voice, body: Voice, max_tempo: float) -> float:
    """How much to speed up (or slow down) a heading so it moves at the
    body's speed, by at most max_tempo either way: a slow परिचय is the usual
    case, but an author line can also come out rushed (+40% measured)."""
    if take.rate <= 0 or max_tempo <= 1.0:
        return 1.0
    return round(min(max_tempo, max(1.0 / max_tempo, body.rate / take.rate)), 3)


def pick(takes: Sequence[tuple], body: Voice, measure_all=measure_each) -> tuple:
    """(position, Voice) of the best of [(wav, sample_rate, text, truncated)]."""
    best, best_score, best_voice = 0, math.inf, None
    voices = measure_all([take[:3] for take in takes])
    for i, (take, voice) in enumerate(zip(takes, voices)):
        s = score(voice, body, take[3])
        if s < best_score:
            best, best_score, best_voice = i, s, voice
    return best, best_voice


def fingerprint(wav: np.ndarray) -> str:
    """Identity of a take, so a line re-generated later is judged again."""
    import hashlib

    return hashlib.sha1(np.ascontiguousarray(wav, dtype=np.float32).tobytes()).hexdigest()[:12]
