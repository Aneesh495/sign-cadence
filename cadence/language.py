"""Small, inspectable grammar for generated probes and reviewed local vocabulary."""

from dataclasses import dataclass
import re
from .errors import require
from .captions import clean

LOCALES = ("en-US", "es-ES", "fr-FR")
PRONOUNS = {
    "LEFT": ("They", "Esa persona", "Cette personne"),
    "RIGHT": ("They", "Esa persona", "Cette personne"),
    "HERE": ("I", "Yo", "Je"),
}
PHRASES = {
    False: ("need help", "necesito ayuda", "ai besoin d’aide"),
    True: ("do not need help", "no necesito ayuda", "n’ai pas besoin d’aide"),
}
OTHER = {
    False: ("need help", "necesita ayuda", "a besoin d’aide"),
    True: ("do not need help", "no necesita ayuda", "n’a pas besoin d’aide"),
}
SYMBOLS = {
    "&": ("and", "y", "et"),
    "@": ("at", "arroba", "arobase"),
    "%": ("percent", "por ciento", "pour cent"),
    "+": ("plus", "más", "plus"),
}


@dataclass(frozen=True)
class Meaning:
    text: str
    referent: str | None = None
    negative: bool = False
    spelling: str = ""
    complete: bool = False


def translate(symbols, locale):
    """Only a complete subject, optional negation and predicate have a full reading."""
    require(locale in LOCALES, "locale", "Unsupported locale.")
    index = LOCALES.index(locale)
    if not symbols:
        return Meaning("")
    if all(len(s) == 1 and "A" <= s <= "Z" for s in symbols):
        word = "".join(symbols)
        return Meaning(word, spelling=word, complete=True)
    subject = symbols[0]
    if subject not in PRONOUNS:
        return Meaning("")
    person = PRONOUNS[subject][index]
    negative = len(symbols) > 1 and symbols[1] == "NOT"
    expected = [subject] + (["NOT"] if negative else []) + ["HELP"]
    if list(symbols) != expected:
        return Meaning(person + " …", subject, negative)
    predicate = (PHRASES if subject == "HERE" else OTHER)[negative][index]
    space = "" if locale == "fr-FR" and subject == "HERE" and not negative else " "
    if not space:
        person = "J’"
    return Meaning(person + space + predicate + ".", subject, negative, complete=True)


def expand(text, locale):
    require(locale in LOCALES, "locale", "Unsupported locale.")
    index = LOCALES.index(locale)
    spoken = clean(text)
    for symbol, words in SYMBOLS.items():
        spoken = spoken.replace(symbol, " " + words[index] + " ")
    return re.sub(r"\s+", " ", spoken).strip()
