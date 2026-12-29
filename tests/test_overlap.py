import pytest

from human_agent_retrieval.overlap import content_words, jaccard_overlap


def test_copy_ignores_case_accents_and_punctuation() -> None:
    assert jaccard_overlap("¿Dónde nació Simón Bolívar?", "donde nacio simon bolivar") == 1.0


def test_dropping_only_question_words_is_still_a_copy() -> None:
    assert jaccard_overlap("¿Cuál es la capital de Perú?", "capital Perú") == 1.0


def test_prefix_ignores_inflection() -> None:
    assert jaccard_overlap("alfabeto griegos", "alfabeto griego") == pytest.approx(1 / 3)
    assert jaccard_overlap("alfabeto griegos", "alfabeto griego", prefix=5) == 1.0


def test_unrelated_texts_share_nothing() -> None:
    assert jaccard_overlap("capital de Perú", "río Amazonas") == 0.0


def test_partial_overlap_counts_words_added_and_removed() -> None:
    # Shared: capital, peru. All: capital, peru, historia, lima.
    assert jaccard_overlap("capital Perú historia", "capital Perú Lima") == pytest.approx(0.5)


def test_texts_without_content_words_match_only_if_equal() -> None:
    assert jaccard_overlap("¿Qué es?", "que es") == 1.0
    assert jaccard_overlap("¿Qué es?", "quién") == 0.0


def test_enye_is_folded_consistently() -> None:
    assert content_words("España") == content_words("ESPAÑA")
