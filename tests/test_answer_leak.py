from human_agent_retrieval.answer_leak import LeakCount, answer_names, count_leaks, mentions


def test_answer_names_reads_labels_dates_and_mention() -> None:
    entity = {"mention": "Leo Messi", "answer": [{"label": {"es": "Lionel Messi", "de": "Messi"}}]}
    assert answer_names(entity) == ["Leo Messi", "Lionel Messi"]
    assert answer_names({"mention": None, "answer": ["1969"]}) == ["1969"]


def test_mentions_matches_whole_words_only() -> None:
    assert mentions("gol de MESSI en 2022", ["Messi"])
    assert not mentions("romano", ["Roma"])


def test_count_leaks_skips_questions_that_contain_the_answer() -> None:
    records = [
        {"id": "a", "question": "¿Quién ganó?", "searches": ["ganador", "Messi ganador"]},
        {"id": "b", "question": "¿Messi o Pelé?", "searches": ["Messi"]},
        {"id": "c", "question": "¿Quién ganó?", "searches": ["Messi"]},
        {"id": "d", "question": "¿Quién ganó?", "searches": []},
    ]
    names = {identifier: ["Messi"] for identifier in "abcd"}
    assert count_leaks(records, names) == LeakCount(3, 1, 2)
