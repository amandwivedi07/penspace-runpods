"""Split normalized summary text into synthesizable chunks.

The model can emit at most `max_new_tokens` codec frames per call (~164s of
audio at the 2048 default), so a 10-minute summary cannot be generated in one
shot. We chunk well below that ceiling: short chunks localize QA failures and
make retries cheap, and paragraph-aware grouping lets the mastering stage place
natural pauses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

from .normalize import is_hindi

# A sentence-final period preceded by a lone capital is an initial ("J. K.
# Rowling"), not a sentence end.
_INITIAL = re.compile(r"(?:^|\s)[A-Z]\.$")
_BOUNDARY = re.compile(r"([.!?][\"')\]]*)(\s+)")
# Hindi ends a sentence with the danda (।, ॥ for verse) or ? / !. Its "." is
# not a sentence end: in the catalogue's Hindi it marks abbreviations and
# initials (डॉ., एम., जे. के.) — splitting there would pause mid-name. A
# Hindi sentence that does end in "." just shares a chunk with the next one.
_BOUNDARY_HI = re.compile(r"([।॥!?]+[\"')\]”’]*)(\s+)")
# What ends a sentence, for deciding whether a short paragraph is a heading.
_TERMINAL = (".", "!", "?", "।", "॥")
# "!" / "?" ending a piece, and the closing quotes or bracket after it if any.
_EXCLAIMS = re.compile(r"[!?]([\"')\]”’]*)$")
_OPENS_QUOTED = re.compile(r"^[\"'(\[“‘]")
# Pieces this short that end in "!" / "?" are joined to the next sentence.
SHORT_EXCLAIM_WORDS = 3
# Words no Hindi sentence starts with: what comes before one is not finished,
# whatever punctuation it ends in ("क्रश इट! में", "…सकते हैं?" के बजाय").
POSTPOSITIONS = frozenset("के का की को से में पर ने तक द्वारा नामक वाला वाले वाली".split())
# After a QUOTED question, these carry the sentence around the quote on.
_AFTER_QUOTE = POSTPOSITIONS | frozenset(
    "बल्कि और या है हैं हो था थी थे नहीं जैसे जैसा जैसी पूछना पूछने पूछकर पूछते पूछता पूछती पूछा पूछें पूछिए "
    "कहना कहने कहकर कहते कहता कहती कहा कहें सोचना सोचने सोचकर सोचते सोचें चिल्लाना चिल्लाने चिल्लाकर".split()
)

@dataclass
class Chunk:
    index: int
    text: str
    ends_paragraph: bool
    # A paragraph short enough to be a chapter title or a "<book> by <author>"
    # line rather than prose. It is followed by a longer pause, because a
    # heading read straight into the body sounds like one run-on sentence.
    is_heading: bool = False
    # The sentence goes on in the next chunk: an over-long one cut at a comma.
    # Hindi pauses there for a breath, not for a full stop.
    mid_sentence: bool = False


def split_sentences(paragraph: str, language: Optional[str] = None) -> List[str]:
    hindi = is_hindi(language)
    boundary = _BOUNDARY_HI if hindi else _BOUNDARY
    sentences: List[str] = []
    start = 0
    for m in boundary.finditer(paragraph):
        candidate = paragraph[start : m.end(1)].strip()
        if not candidate or (not hindi and _INITIAL.search(candidate)):
            continue
        sentences.append(candidate)
        start = m.end(2)
    tail = paragraph[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _goes_on(piece: str, following: str) -> bool:
    """Does the Hindi sentence in [piece], which ends in "!" or "?", carry on
    into [following]? See join_unfinished."""
    m = _EXCLAIMS.search(piece)
    if not m:
        return False
    if len(piece.split()) <= SHORT_EXCLAIM_WORDS:
        return True
    words = following.split()
    first = re.sub(r"[^\u0900-\u0963\u0970-\u097f]", "", words[0]) if words else ""
    if m.group(1):
        # A quotation with nothing before it is only part of a sentence:
        # '"आपकी मृत्यु पर कौन रोएगा?" यह नहीं पूछता कि…'
        return first in _AFTER_QUOTE or bool(_OPENS_QUOTED.match(piece))
    return first in POSTPOSITIONS


def join_unfinished(sentences: List[str]) -> List[str]:
    """Undo the cuts split_sentences makes in the middle of a Hindi sentence.

    It ends a sentence at every "!" and "?", which is right for prose and
    wrong for a title or a quoted question inside one: "…नहीं थे। क्रश इट! में
    वे समझाते हैं…" gave "क्रश इट!" on its own, and VoxCPM2, with two words and
    an exclamation mark and nothing around them, shouted them at twice the
    body's pitch, with a sentence gap cutting the sentence in two.

    A piece ending in "!" / "?" is joined to the next when it is at most
    SHORT_EXCLAIM_WORDS long (too little for the model to go on), when the
    next begins with a word no sentence begins with, or when it ends a
    quotation the sentence is still talking about. Measured on all 2,313 Hindi
    chapters (22 Dec 2026). Joining two real sentences by mistake only costs
    the gap between them: the model pauses there by itself.
    """
    out: List[str] = []
    for sentence in sentences:
        if out and _goes_on(out[-1], sentence):
            out[-1] = f"{out[-1]} {sentence}"
        else:
            out.append(sentence)
    return out


def _split_near_middle(sentence: str, max_chars: int) -> List[str]:
    """Cut an over-long Hindi sentence at the clause boundary nearest its
    middle, so neither part is a leftover of two or three words."""
    if len(sentence) <= max_chars:
        return [sentence]
    for sep in ("; ", ", ", " "):
        cuts = [m.start() + len(sep.rstrip()) for m in re.finditer(re.escape(sep), sentence)]
        cuts = [c for c in cuts if max_chars / 4 <= c <= len(sentence) - max_chars / 4]
        if cuts:
            cut = min(cuts, key=lambda c: abs(c - len(sentence) / 2))
            return (_split_near_middle(sentence[:cut].strip(), max_chars)
                    + _split_near_middle(sentence[cut:].strip(), max_chars))
    return [sentence]


def _greedy_join(parts: List[str], sep: str, max_chars: int) -> List[str]:
    """Pack `parts` into strings of at most `max_chars`, keeping separators left."""
    keep = sep.rstrip()
    out: List[str] = []
    cur = ""
    for i, part in enumerate(parts):
        part = part.strip()
        if not part:
            continue
        token = part if i == len(parts) - 1 else part + keep
        if not cur:
            cur = token
        elif len(cur) + 1 + len(token) <= max_chars:
            cur = f"{cur} {token}"
        else:
            out.append(cur)
            cur = token
    if cur:
        out.append(cur)
    return out


def _split_long_sentence(sentence: str, max_chars: int) -> List[str]:
    """Break an over-long sentence at the most natural boundary available."""
    if len(sentence) <= max_chars:
        return [sentence]
    for sep in ("; ", ", "):
        if sep in sentence:
            pieces = _greedy_join(sentence.split(sep), sep, max_chars)
            if all(len(p) <= max_chars for p in pieces):
                return pieces
    return _greedy_join(sentence.split(" "), " ", max_chars)


def chunk_text(
    text: str,
    max_chars: int = 300,
    heading_max_chars: int = 70,
    one_sentence_per_chunk: bool = True,
    language: Optional[str] = None,
) -> List[Chunk]:
    """Chunk normalized text, flagging chunks that end a paragraph.

    The pause between chunks is the only pause a listener gets, because join()
    trims the model's own trailing silence. So packing several sentences into
    one 300 character chunk means the full stops INSIDE it are narrated with
    whatever the model happened to produce, which is often nothing: a listener
    reported a paragraph of four sentences running together, and it did,
    because those 420 characters were two chunks with one gap between them.

    one_sentence_per_chunk gives every sentence its own chunk, so every full
    stop gets sentence_gap_ms. It costs more synthesis calls for the same
    audio. Set it False to go back to packing.
    """
    chunks: List[Chunk] = []
    hindi = is_hindi(language)
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    for paragraph_index, paragraph in enumerate(paragraphs):
        pieces: List[str] = []
        unfinished: set = set()  # positions in `pieces` cut mid-sentence
        cur = ""
        sentences = split_sentences(paragraph, language)
        if hindi:
            sentences = join_unfinished(sentences)
        for sentence in sentences:
            parts = (_split_near_middle if hindi else _split_long_sentence)(sentence, max_chars)
            for n, piece in enumerate(parts):
                if one_sentence_per_chunk:
                    if hindi and n < len(parts) - 1:
                        unfinished.add(len(pieces))
                    # A sentence too long for one chunk still arrives here in
                    # several pieces; each becomes its own chunk, which is the
                    # old behaviour for that case and the right one — the split
                    # was made at a clause boundary.
                    pieces.append(piece)
                elif not cur:
                    cur = piece
                elif len(cur) + 1 + len(piece) <= max_chars:
                    cur = f"{cur} {piece}"
                else:
                    pieces.append(cur)
                    cur = piece
        if cur:
            pieces.append(cur)

        for i, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    index=len(chunks),
                    text=piece,
                    ends_paragraph=(i == len(pieces) - 1),
                    mid_sentence=i in unfinished,
                    # One short piece standing alone as its whole paragraph.
                    # A long paragraph that happens to fit in one chunk is
                    # prose, not a heading, hence the length test as well.
                    is_heading=(
                        len(pieces) == 1
                        and len(piece) <= heading_max_chars
                        and (
                            # No terminal punctuation: "Introduction".
                            not piece.rstrip().endswith(_TERMINAL)
                            # Or it opens the text, which is where the
                            # "<book> by <author>" line lives. Later on, a
                            # short paragraph ending in a full stop is prose —
                            # "Small habits compound." is a sentence, not a
                            # heading, and pausing a second after it is worse
                            # than not pausing at all.
                            # In Hindi the second paragraph counts only while
                            # no heading has been read: that is chapter 1's
                            # "परिचय।". After "अंतर्दृष्टि 5 में से 2।" it is
                            # the body, however short.
                            or paragraph_index < (1 if hindi and chunks and chunks[0].is_heading else 2)
                        )
                    ),
                )
            )

    return chunks
