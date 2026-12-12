"""Two-layer guardrail that keeps sensitive personal data out of the chatbot.

Layer 1: regular expressions (+ Luhn checksum for card numbers) - fast and predictable.
Layer 2: Microsoft Presidio with a pre-trained spaCy NLP model (`en_core_web_sm`).

Only truly sensitive data is handled: card numbers, phone numbers, e-mail
addresses and social security numbers. Names, the parking address or dates
are needed for normal conversation and reservations, so they are not masked.
"""
import functools
import logging
import re

logger = logging.getLogger("guardrails")

SENSITIVE_ENTITIES = ["CREDIT_CARD", "PHONE_NUMBER", "EMAIL_ADDRESS", "US_SSN"]

PATTERNS = {
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]?){12,18}\d\b"),
    "US_SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "PHONE_NUMBER": re.compile(r"(?<![\d-])(?:\+?\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?![\d-])"),
    "EMAIL_ADDRESS": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
}

NLP_CONFIGURATION = {
    "nlp_engine_name": "spacy",
    "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
}


def _luhn_ok(digits: str) -> bool:
    """Luhn checksum used by all payment card numbers."""
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


@functools.lru_cache(maxsize=1)
def _build_analyzer():
    """Loading the spaCy model takes seconds, so the analyzer is built once per process."""
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    nlp_engine = NlpEngineProvider(nlp_configuration=NLP_CONFIGURATION).create_engine()
    return AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])


def _card_grouping(groups: list[int]) -> bool:
    """Cards are written unbroken, in groups of four (last group 1-4 digits) or as 4-6-4/4-6-5.
    Anything else - e.g. dates 4-2-2 4-2-2 - is not a card number."""
    if len(groups) == 1:
        return True
    if groups in ([4, 6, 4], [4, 6, 5]):
        return True
    return all(g == 4 for g in groups[:-1]) and 1 <= groups[-1] <= 4


def _is_card(candidate: str) -> bool:
    digits = re.sub(r"\D", "", candidate)
    groups = [len(g) for g in re.split(r"[ -]+", candidate.strip()) if g]
    return 13 <= len(digits) <= 19 and _card_grouping(groups) and _luhn_ok(digits)


class PIIGuardrail:
    def __init__(self, use_presidio: bool = True):
        self.analyzer = None
        if use_presidio:
            try:
                self.analyzer = _build_analyzer()
            except Exception as exc:  # model missing, install problem, ...
                logger.warning("Presidio unavailable (%s); using regex-only guardrail.", exc)

    def _regex_findings(self, text: str) -> list[tuple[int, int, str]]:
        findings = []
        for entity, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                if entity == "CREDIT_CARD" and not _is_card(match.group()):
                    continue
                findings.append((match.start(), match.end(), entity))
        return findings

    def _presidio_findings(self, text: str) -> list[tuple[int, int, str]]:
        if self.analyzer is None:
            return []
        try:
            results = self.analyzer.analyze(text=text, language="en", entities=SENSITIVE_ENTITIES)
        except Exception as exc:
            logger.warning("Presidio analyze failed (%s); regex result only.", exc)
            return []
        findings = []
        for result in results:
            fragment = text[result.start : result.end]
            if result.entity_type == "CREDIT_CARD" and not _is_card(fragment):
                continue
            findings.append((result.start, result.end, result.entity_type))
        return findings

    def _findings(self, text: str) -> list[tuple[int, int, str]]:
        return self._regex_findings(text) + self._presidio_findings(text)

    def contains_sensitive_data(self, text: str) -> bool:
        """True if the text contains a card number, phone number, e-mail address or SSN."""
        return bool(self._findings(text))

    def analyze_and_mask(self, text: str) -> str:
        """Replace sensitive values with `<ENTITY_TYPE>`; everything else stays unchanged."""
        spans = sorted(self._findings(text), key=lambda s: (s[0], -(s[1] - s[0])))
        merged: list[tuple[int, int, str]] = []
        for start, end, entity in spans:
            if merged and start < merged[-1][1]:
                if end > merged[-1][1]:
                    merged[-1] = (merged[-1][0], end, merged[-1][2])
                continue
            merged.append((start, end, entity))
        for start, end, entity in reversed(merged):
            text = text[:start] + f"<{entity}>" + text[end:]
        return text
