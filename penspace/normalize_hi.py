"""Hindi text normalization: numbers and abbreviations spoken in Hindi.

num2words has no Hindi, and normalize.py's English rules ("Dr." -> "Doctor",
1984 -> "nineteen eighty-four", "&" -> "and") would put English words into a
Hindi narration. This module is what normalize() runs for Hindi instead.

What the Hindi text actually contains (measured on 10,270 Hindi passages from
the catalogue, 23 Nov 2026): Western digits almost always (2,879 vs 6
Devanagari), centuries as "20 वीं", birth-death years "(1864-1912)", "99%",
"$20K", versions "3.0", Indian digit grouping "10,00,000". And "." is almost
never a sentence end — sentences end in "।" — it marks abbreviations and
initials (डॉ. 253 times, एम., जे., इंक.).

Numbers use the Indian system (हज़ार, लाख, करोड़, अरब). Years 1100-1999 are
read the way Hindi speakers read them ("उन्नीस सौ चौरासी"); 2000 onwards as
plain numbers ("दो हज़ार चौबीस").
"""

from __future__ import annotations

import re

# 0-99 are irregular in Hindi; there is no rule that builds them.
_UNITS = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ "
    "दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस "
    "बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस "
    "तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस "
    "चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास "
    "पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ "
    "साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर "
    "सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी "
    "अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी "
    "नब्बे इक्यानबे बानबे तिरानबे चौरानबे पंचानबे छियानबे सत्तानबे अट्ठानबे निन्यानबे"
).split()
assert len(_UNITS) == 100

# Largest first. Above an arab (10^9) the count of arabs is itself spelled.
_SCALES = ((10**9, "अरब"), (10**7, "करोड़"), (10**5, "लाख"), (1000, "हज़ार"), (100, "सौ"))

YEAR_MIN, YEAR_MAX = 1100, 2099

# Expanded so a reader hears the word; the dot then no longer matters either.
ABBREVIATIONS = [
    (r"डॉ\.", "डॉक्टर"),
    (r"प्रो\.", "प्रोफ़ेसर"),
    (r"इंक\.", "इंक"),
]

# Initials, spelled as Hindi letter names: "जे. के. रोलिंग", "एंड्रू एस. ग्रोव".
# The dot is dropped, or it is read as a stop in the middle of the name.
_LETTER_NAMES = (
    "डब्ल्यू|एक्स|क्यू|ज़ेड|जेड|वाई|एफ|एच|एल|एम|एन|एस|आई|आर|यू|वी|बी|सी|डी|जी|जे|के|पी|टी|ए|ई|ओ"
)
_INITIAL_DOT = re.compile(rf"(?<![\u0900-\u097fA-Za-z])({_LETTER_NAMES})\.(?=[\s,])")

# Symbols the catalogue uses as words. "*" only ever hides a letter ("श*ट").
_SYMBOLS = (("×", " गुणा "), ("=", " बराबर "), (">", " ग्रेटर दैन "), ("β", "बीटा"), ("*", ""), ("/", " "))

# English titles written in Hindi letters keep their number as a digit. The rest
# of the title is spoken in English, so the number is too: "द फोर-आवर बॉडी",
# not "द चार-आवर बॉडी". Whole title phrases only: a "5" in the text stays पाँच.
_TITLE_NUMBERS = tuple((re.compile(rf"(?<![\d.,]){pattern}(?![\u0900-\u0963\u0966-\u097f])"), spoken) for pattern, spoken in (
    (r"4[-\s]आवर(?=\s(?:बॉडी|शेफ|वर्कवीक|वर्क\sवीक))", "फोर-आवर"),
    (r"5\sएएम(?=\sक्लब)", "फाइव एएम"),
    (r"5\sलेवल्स(?=\sऑफ)", "फाइव लेवल्स"),
    (r"15\sकमिटमेंट्स(?=\sऑफ)", "फिफ्टीन कमिटमेंट्स"),
    (r"\$100\sस्टार्टअप", "हंड्रेड डॉलर स्टार्टअप"),
    (r"10%\sहैपियर", "टेन परसेंट हैपियर"),
))

# Sentence enders inside Hindi text: the danda and double danda.
DANDA = "।"


def cardinal(n: int) -> str:
    """Spell a non-negative integer in Hindi (Indian grouping)."""
    if n < 0:
        return "ऋण " + cardinal(-n)
    if n < 100:
        return _UNITS[n]
    words = []
    for value, name in _SCALES:
        if n >= value:
            count, n = divmod(n, value)
            words.append(f"{cardinal(count)} {name}")
    if n:
        words.append(_UNITS[n])
    return " ".join(words)


def year(n: int) -> str:
    """1984 -> "उन्नीस सौ चौरासी", 1900 -> "उन्नीस सौ", 2024 -> "दो हज़ार चौबीस"."""
    if 1100 <= n <= 1999:
        hundreds, rest = divmod(n, 100)
        return f"{_UNITS[hundreds]} सौ" + (f" {_UNITS[rest]}" if rest else "")
    return cardinal(n)


def number(text: str) -> str:
    """Spell a numeric string: separators dropped, decimals read digit by digit."""
    text = text.replace(",", "")
    whole, _, fraction = text.partition(".")
    spoken = cardinal(int(whole or "0"))
    if fraction:
        spoken += " दशमलव " + " ".join(_UNITS[int(d)] for d in fraction)
    return spoken


# A number not glued to Latin letters ("B2B", "MP3" stay as they are) and not
# part of a larger number. \d matches Devanagari digits too, and int() reads them.
# A comma belongs to the number only when a digit follows it ("10,00,000"), so
# "1984, जब" keeps its comma — and its pause — after the number.
_NUM = r"\d+(?:,\d+)*(?:\.\d+)?"
_FREE = rf"(?<![A-Za-z\d.,])({_NUM})(?![A-Za-z\d])"
_SCALE_SUFFIX = {"k": "हज़ार", "m": "मिलियन", "b": "बिलियन"}


# A scale word written after the amount: the currency is said after it
# ("₹500 करोड़" -> "पाँच सौ करोड़ रुपये", not "पाँच सौ रुपये करोड़").
_ENGLISH_SCALE = {"million": "मिलियन", "billion": "बिलियन", "trillion": "ट्रिलियन"}
_SCALE_WORDS = r"हज़ार|हजार|लाख|करोड़|करोड़|अरब|खरब|मिलियन|बिलियन|ट्रिलियन|million|billion|trillion"


def _sub_currency(text: str) -> str:
    def repl(m):
        amount, suffix, word = m.group(2), (m.group(3) or "").lower(), m.group(4)
        unit = "डॉलर" if m.group(1) == "$" else "रुपये"
        scale = f" {_SCALE_SUFFIX[suffix]}" if suffix else ""
        scale += f" {_ENGLISH_SCALE.get(word.lower(), word)}" if word else ""
        return f"{number(amount)}{scale} {unit}"

    # "$20K", "$ 1000", "₹500", "Rs. 500", "₹500 करोड़", "$5 billion"
    return re.sub(
        rf"(\$|₹|Rs\.?)\s*({_NUM})([KkMmBb](?![A-Za-z]))?(?:\s+({_SCALE_WORDS})(?=[\s,।॥?!.)\"'”’]|$))?",
        repl,
        text,
    )


def _sub_percent(text: str) -> str:
    return re.sub(rf"({_NUM})\s*%", lambda m: f"{number(m.group(1))} प्रतिशत", text)


def _sub_multipliers(text: str) -> str:
    text = re.sub(rf"(?<![A-Za-z\d])({_NUM})\s*[xX×](?![A-Za-z])", lambda m: f"{number(m.group(1))} गुना", text)
    return re.sub(r"(?<![A-Za-z\d])(\d+(?:,\d+)*)\+", lambda m: f"{number(m.group(1))} से अधिक", text)


def _sub_year_ranges(text: str) -> str:
    def repl(m):
        a, b = int(m.group(1)), int(m.group(2))
        if YEAR_MIN <= a <= YEAR_MAX and YEAR_MIN <= b <= YEAR_MAX:
            return f"{year(a)} से {year(b)} तक"
        return m.group(0)

    return re.sub(r"(?<![\d.,])(\d{4})\s*[-–]\s*(\d{4})(?![\d])", repl, text)


# 1-4 and 6 have their own ordinals; the rest add -वाँ/-वें/-वीं to the
# cardinal. Keyed by the suffix's form: masculine, oblique/plural, feminine.
_IRREGULAR_ORDINALS = {
    1: ("पहला", "पहले", "पहली"),
    2: ("दूसरा", "दूसरे", "दूसरी"),
    3: ("तीसरा", "तीसरे", "तीसरी"),
    4: ("चौथा", "चौथे", "चौथी"),
    6: ("छठा", "छठे", "छठी"),
}
_ORDINAL_FORM = {"वाँ": 0, "वां": 0, "वें": 1, "वे": 1, "वीं": 2, "वी": 2}


def _ordinal(n: int, suffix: str) -> str:
    if n in _IRREGULAR_ORDINALS:
        return _IRREGULAR_ORDINALS[n][_ORDINAL_FORM[suffix]]
    return cardinal(n) + suffix


def _sub_ordinals(text: str) -> str:
    # "20 वीं सदी", "21वीं" -> "बीसवीं", "इक्कीसवीं"; "4 वें" -> "चौथे".
    # Spaced, only the nasalised suffixes count: "5 वे लोग" is "5 they".
    # Attached ("20वी"), the unmarked spellings count too.
    end = r"(?=[\s,।॥?!)\"'”’]|$)"
    text = re.sub(
        rf"(?<![A-Za-z\d.,])(\d+)\s(वीं|वें|वाँ|वां){end}",
        lambda m: _ordinal(int(m.group(1)), m.group(2)),
        text,
    )
    return re.sub(
        rf"(?<![A-Za-z\d.,])(\d+)(वीं|वें|वाँ|वां|वी|वे){end}",
        lambda m: _ordinal(int(m.group(1)), m.group(2)),
        text,
    )


def _sub_years(text: str) -> str:
    def repl(m):
        n = int(m.group(1))
        return year(n) if YEAR_MIN <= n <= YEAR_MAX else m.group(0)

    # Not when the four digits are part of a larger number ("1,984", "1984.5").
    return re.sub(r"(?<![A-Za-z\d.,])(\d{4})(?![A-Za-z\d]|[.,]\d)", repl, text)


def _sub_cardinals(text: str) -> str:
    return re.sub(_FREE, lambda m: number(m.group(1)), text)


def normalize_numbers(text: str) -> str:
    """Order matters: more specific patterns consume their digits first."""
    for pattern, spoken in _TITLE_NUMBERS:
        text = pattern.sub(spoken, text)
    text = _sub_currency(text)
    text = _sub_percent(text)
    text = _sub_multipliers(text)
    text = _sub_year_ranges(text)
    text = _sub_ordinals(text)
    text = _sub_years(text)
    text = _sub_cardinals(text)
    return text


def expand_abbreviations(text: str) -> str:
    for pattern, replacement in ABBREVIATIONS:
        text = re.sub(pattern, replacement, text)
    return text


def drop_initial_dots(text: str) -> str:
    return _INITIAL_DOT.sub(r"\1", text)


def speak_symbols(text: str) -> str:
    """After the numbers, which use some of these themselves ("10×")."""
    for symbol, spoken in _SYMBOLS:
        text = text.replace(symbol, spoken)
    return text


def plain_title_marks(text: str) -> str:
    """A title's own "!" or "?" is part of a name, not a shout or a question:
    "क्रश इट!।" -> "क्रश इट।", "व्हाट हैपन्ड टू यू? में" -> "व्हाट हैपन्ड टू यू में".

    Only where the grammar proves it: before the danda the script adds, or
    before a word no sentence starts with. Inside quotes it is left alone.
    """
    from .chunker import POSTPOSITIONS

    # "पर" also starts sentences ("But…"), so a question before it keeps its mark.
    text = re.sub(r"[!?]+(?=।)", "", text)
    after = "|".join(sorted(POSTPOSITIONS - {"पर"}))
    return re.sub(rf"[!?]+(?=[ \t]+(?:{after})(?![\u0900-\u097f]))", "", text)
