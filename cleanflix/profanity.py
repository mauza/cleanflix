"""Categorized profanity lexicon, word matching, and subtitle scrubbing."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass

from cleanflix.models import ProfanityCategory

# Default tiered lexicon. Phrases are matched before single tokens.
# Keep entries lowercase; matching is case-insensitive with word boundaries.
DEFAULT_LEXICON: dict[ProfanityCategory, tuple[str, ...]] = {
    ProfanityCategory.F_WORD: (
        "fuck",
        "fucks",
        "fucked",
        "fucker",
        "fuckers",
        "fucking",
        "fuckin",
        "motherfucker",
        "motherfuckers",
        "motherfucking",
        "motherfuckin",
        "clusterfuck",
        "mindfuck",
        "dumbfuck",
        "wtf",
    ),
    ProfanityCategory.S_WORD: (
        "shit",
        "shits",
        "shitty",
        "shitting",
        "shitted",
        "shitter",
        "bullshit",
        "horseshit",
        "apeshit",
        "dipshit",
        "batshit",
        "shithead",
        "shitshow",
        "shitload",
    ),
    ProfanityCategory.SLUR: (
        "nigger",
        "niggers",
        "nigga",
        "niggas",
        "faggot",
        "faggots",
        "fag",
        "fags",
        "retard",
        "retarded",
        "retards",
        "cunt",
        "cunts",
        "spic",
        "chink",
        "kike",
    ),
    ProfanityCategory.BLASPHEMY: (
        "goddamn",
        "goddammit",
        "goddamnit",
        "god damn",
        "god dammit",
        "goddamned",
        "goddam",
        "jesus",
        "christ",
        "jesus christ",
        "christ almighty",
        "for christ's sake",
        "for christs sake",
        "for god's sake",
        "oh my god",
        "oh god",
    ),
    ProfanityCategory.SEXUAL_LANGUAGE: (
        "cock",
        "cocks",
        "cocksucker",
        "cocksuckers",
        "cocksucking",
        "dick",
        "dicks",
        "dickhead",
        "dickheads",
        "pussy",
        "pussies",
        "tits",
        "titties",
        "boobs",
        "blowjob",
        "blow job",
        "handjob",
        "hand job",
        "whore",
        "whores",
        "slut",
        "sluts",
        "boner",
        "dildo",
        "dildos",
        "wanker",
        "wankers",
        "bellend",
        "bell end",
        "orgasm",
        "cum",
        "cumming",
        "jizz",
        "twat",
    ),
    ProfanityCategory.MILD: (
        "ass",
        "asses",
        "asshole",
        "assholes",
        "arse",
        "arsehole",
        "arseholes",
        "smartass",
        "dumbass",
        "jackass",
        "badass",
        "bitch",
        "bitches",
        "bitching",
        "bitchy",
        "son of a bitch",
        "bastard",
        "bastards",
        "damn",
        "damned",
        "dammit",
        "damnit",
        "hell",
        "piss",
        "pissed",
        "pissing",
        "crap",
        "crappy",
        "prick",
        "pricks",
        "douche",
        "douchebag",
        "douchebags",
        "skank",
    ),
}

# Words that commonly trigger false positives or require context check via LLM
CONTEXT_SENSITIVE_TERMS = {
    "ass",
    "hell",
    "damn",
    "cock",
    "dick",
    "pussy",
    "oh god",
    "oh my god",
    "jesus christ",
    "for god's sake",
    "bitch",
    "jesus",
    "christ",
}

# Any token containing these stems is that category ("fuckface", "unfuckingbelievable", "shitstorm")
STEM_TERMS: dict[str, ProfanityCategory] = {
    "fuck": ProfanityCategory.F_WORD,
    "shit": ProfanityCategory.S_WORD,
}
STEM_EXCEPTIONS = {"shiitake", "shitake"}
# Romanized Japanese verb endings inside a word ("wakarimashita", "hajimemashite"); a bare "shite" still matches
_ROMAJI_SHIT_RE = re.compile(r"[a-z]shit[ae]")


def _is_stem_exception(tok: str) -> bool:
    return tok in STEM_EXCEPTIONS or bool(_ROMAJI_SHIT_RE.search(tok))


_SEVERITY_ORDER = [
    ProfanityCategory.CUSTOM,
    ProfanityCategory.SLUR,
    ProfanityCategory.F_WORD,
    ProfanityCategory.S_WORD,
    ProfanityCategory.SEXUAL_LANGUAGE,
    ProfanityCategory.BLASPHEMY,
    ProfanityCategory.MILD,
]

_TOKEN_CLEAN_RE = re.compile(r"[^a-z0-9']+")
# Hyphens, dashes, slashes and ellipses join words in transcripts ("fucked-up", "shit—run", "fuck...no")
_TOKEN_SPLIT_RE = re.compile(r"[-\u2010-\u2015/\u2026]|\.{2,}")


@dataclass(frozen=True)
class LexiconMatch:
    start_idx: int  # Inclusive token index
    end_idx: int  # Exclusive token index
    matched_term: str
    category: ProfanityCategory
    needs_context_check: bool


def normalize_token(word: str) -> str:
    # Curly apostrophes must not vanish ("he\u2019ll" is not "hell")
    word = word.lower().replace("\u2019", "'").replace("\u2018", "'")
    return _TOKEN_CLEAN_RE.sub("", word).strip("'")


class ProfanityMatcher:
    """Matches single tokens and multi-word phrases against categorized profanity lists."""

    def __init__(
        self,
        custom_block_words: list[str] | None = None,
        custom_allow_words: list[str] | None = None,
    ) -> None:
        allow = {w.strip().lower() for w in (custom_allow_words or []) if w.strip()}
        self.allow = {normalize_token(w) for w in allow}
        self.single_terms: dict[str, ProfanityCategory] = {}
        self.phrase_terms: dict[tuple[str, ...], ProfanityCategory] = {}

        for cat, terms in DEFAULT_LEXICON.items():
            for term in terms:
                t = term.lower().strip()
                if t in allow:
                    continue
                parts = tuple(normalize_token(p) for p in t.split() if normalize_token(p))
                if len(parts) == 1:
                    self.single_terms[parts[0]] = cat
                elif len(parts) > 1:
                    self.phrase_terms[parts] = cat

        for term in custom_block_words or []:
            t = term.lower().strip()
            if not t or t in allow:
                continue
            parts = tuple(normalize_token(p) for p in t.split() if normalize_token(p))
            if len(parts) == 1:
                self.single_terms[parts[0]] = ProfanityCategory.CUSTOM
            elif len(parts) > 1:
                self.phrase_terms[parts] = ProfanityCategory.CUSTOM

        self.max_phrase_len = max((len(p) for p in self.phrase_terms), default=1)

    def match_tokens(self, words: list[str]) -> list[LexiconMatch]:
        norm = [normalize_token(w) for w in words]
        matches: list[LexiconMatch] = []
        i = 0
        n = len(norm)
        while i < n:
            matched = False
            # Try longest multi-word phrase first
            for length in range(min(self.max_phrase_len, n - i), 1, -1):
                span = tuple(norm[i : i + length])
                cat = self.phrase_terms.get(span)
                if cat is not None:
                    term = " ".join(span)
                    matches.append(
                        LexiconMatch(
                            start_idx=i,
                            end_idx=i + length,
                            matched_term=term,
                            category=cat,
                            needs_context_check=term in CONTEXT_SENSITIVE_TERMS,
                        )
                    )
                    i += length
                    matched = True
                    break
            if matched:
                continue

            hit = self._match_word(words[i])
            if hit is not None:
                term, cat = hit
                matches.append(
                    LexiconMatch(
                        start_idx=i,
                        end_idx=i + 1,
                        matched_term=term,
                        category=cat,
                        needs_context_check=term in CONTEXT_SENSITIVE_TERMS,
                    )
                )
            i += 1
        return matches

    def _lookup(self, tok: str) -> tuple[str, ProfanityCategory] | None:
        if not tok or tok in self.allow:
            return None
        for cand in (tok, tok.removesuffix("'s")):
            cat = self.single_terms.get(cand)
            if cat is not None:
                return cand, cat
        if not _is_stem_exception(tok):
            for stem, cat in STEM_TERMS.items():
                if stem in tok and stem not in self.allow:
                    return tok, cat
        return None

    def _match_word(self, word: str) -> tuple[str, ProfanityCategory] | None:
        """Match one transcript word, including possessives, stems and hyphen/dash-joined compounds.

        Joined words are split before matching ("He's...hit" is not "he'shit"); the most severe part wins so a
        category the profile keeps cannot hide one it mutes ("Shit\u2014fuck").
        """
        norm_parts = [n for n in (normalize_token(p) for p in _TOKEN_SPLIT_RE.split(word)) if n]
        # Joined spellings of lexicon words first: "god-damn" is "goddamn", "blow-job" is "blow job"
        joined = "".join(norm_parts)
        if joined not in self.allow and joined in self.single_terms:
            return joined, self.single_terms[joined]
        if len(norm_parts) > 1 and tuple(norm_parts) in self.phrase_terms:
            return " ".join(norm_parts), self.phrase_terms[tuple(norm_parts)]
        hits = [h for h in (self._lookup(n) for n in norm_parts or [normalize_token(word)]) if h is not None]
        if not hits:
            return None
        term, cat = min(hits, key=lambda h: _SEVERITY_ORDER.index(h[1]))
        # A stem compound keeps its joined spelling ("shit-box" is "shitbox", not a second "shit")
        return (joined if len(norm_parts) > 1 and cat in STEM_TERMS.values() else term), cat

    def scrub_text(
        self,
        text: str,
        active_categories: set[ProfanityCategory],
        also: Collection[str] = (),
        never: Collection[str] = (),
    ) -> str:
        """Replace matched profanity in subtitle text with masked characters (e.g. f***).

        also/never: normalized words or phrases to mask or leave in this text whatever their category.
        """
        if not text:
            return text

        def phrase(parts: Iterable[str]) -> str:
            return r"[\s,.!?;:\-]+".join(re.escape(p).replace("'", "['\u2019]") for p in parts)

        terms: list[str] = [phrase(term.split()) for term in also]
        for term, cat in self.single_terms.items():
            if cat in active_categories:
                terms.append(phrase([term]))
        for parts, cat in self.phrase_terms.items():
            if cat in active_categories:
                terms.append(phrase(parts))
        for stem, cat in STEM_TERMS.items():
            if cat in active_categories and stem not in self.allow:
                terms.append(rf"\w*{stem}\w*")

        if not terms:
            return text

        # Match longest first so multi-word phrases win over inner tokens
        terms.sort(key=len, reverse=True)
        pattern = re.compile(r"\b(" + "|".join(terms) + r")\b", re.IGNORECASE)

        also, never = ({term.replace(" ", "") for term in given} for given in (also, never))

        def _mask(m: re.Match[str]) -> str:
            raw = m.group(0)
            tok = normalize_token(raw)
            if tok not in also and (tok in never or tok in self.allow or _is_stem_exception(tok)):
                return raw
            if len(raw) <= 2:
                return "*" * len(raw)
            return raw[0] + ("*" * (len(raw) - 1))

        return pattern.sub(_mask, text)
