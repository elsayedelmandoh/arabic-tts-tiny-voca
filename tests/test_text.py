"""The text side of the engine: splitting a paragraph into sentences and
chunking a piece the model cannot take in one call.

Pure text, no model files and no ONNX session.
"""
from __future__ import annotations

from tiny_voca_tts.engine import finished, sentences, shorter


def test_sentences_splits_an_arabic_paragraph():
    assert sentences("مرحبا بكم في النشرة. يشهد الطقس اليوم ارتفاعا. مع رياح خفيفة.") == [
        "مرحبا بكم في النشرة.",
        "يشهد الطقس اليوم ارتفاعا.",
        "مع رياح خفيفة.",
    ]


def test_sentences_splits_on_the_arabic_question_mark():
    assert sentences("إزيك يا صاحبي؟ أنا رايح الشغل.") == ["إزيك يا صاحبي؟", "أنا رايح الشغل."]


def test_sentences_keeps_a_title_abbreviation_inside_the_sentence():
    assert sentences("Dr. Smith arrived. He sat down.") == ["Dr. Smith arrived.", "He sat down."]


def test_sentences_keeps_single_letter_initials_together():
    assert sentences("J. K. Rowling wrote it. It sold well.") == [
        "J. K. Rowling wrote it.",
        "It sold well.",
    ]


def test_sentences_collapses_whitespace_and_newlines():
    assert sentences("first   line\n\nsecond line.") == ["first line second line."]


def test_sentences_drops_pieces_with_nothing_to_say():
    assert sentences("!!! ...") == []


def test_sentences_of_empty_text_is_empty():
    assert sentences("") == []
    assert sentences("   \n ") == []


def test_finished_adds_a_full_stop_when_the_text_has_none():
    assert finished("مرحبا بكم") == "مرحبا بكم."
    assert finished("hello") == "hello."


def test_finished_leaves_marked_text_alone():
    for text in ("مرحبا بكم.", "سؤال؟", "hello!", "كلام…"):
        assert finished(text) == text


def test_finished_keeps_trailing_whitespace_off_the_added_stop():
    assert finished("مرحبا بكم  ") == "مرحبا بكم."


def test_shorter_splits_on_clause_punctuation():
    assert shorter("أولا، ثانيا") == ["أولا،", "ثانيا"]


def test_shorter_splits_in_half_when_there_is_no_clause_mark():
    assert shorter("one two three four") == ["one two", "three four"]
    assert shorter("one two three") == ["one two", "three"]


def test_shorter_gives_up_on_a_single_word():
    assert shorter("واحد") == []
