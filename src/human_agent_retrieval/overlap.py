"""Word overlap between a question and the search written for it."""

import re
import unicodedata

# Function and question words. A search that only drops these is still a copy of the question.
STOPWORDS = frozenset(
    """a al algo ante aquel aquella aquellos aquellas aun aunque bajo cada como con contra cual cuales
    cuando cuanta cuantas cuanto cuantos cuya cuyo cuyas cuyos de del desde donde dos durante e el
    ella ellas ellos en entre era eran es esa esas ese eso esos esta estaba estaban estan estas este
    esto estos fue fueron ha haber habia habian han hasta hay la las le les lo los mas me mi muy ni no
    nos o otra otras otro otros para pero por porque que quien quienes se segun ser si sido sin sobre
    son su sus tambien tan tanto te tiene tienen toda todas todo todos tras tu u un una unas uno unos
    y ya yo""".split()
)


def normalize(text: str) -> str:
    """Lowercase, strip accents and punctuation, and collapse whitespace."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.findall(r"\w+", without_accents))


def content_words(text: str) -> frozenset[str]:
    """Distinct words of the text that are not function or question words."""
    return frozenset(normalize(text).split()) - STOPWORDS


def jaccard_overlap(question: str, search: str, prefix: int | None = None) -> float:
    """Shared content words over all content words: 1 is a copy, 0 shares nothing.

    With `prefix`, words are compared by their first letters, so that inflections such as
    "griego" and "griegos" count as the same word.
    """
    left = frozenset(word[:prefix] for word in content_words(question))
    right = frozenset(word[:prefix] for word in content_words(search))
    if not left and not right:
        return 1.0 if normalize(question) == normalize(search) else 0.0
    return len(left & right) / len(left | right)
