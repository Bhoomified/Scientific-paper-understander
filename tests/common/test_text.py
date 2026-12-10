from papertrace.common.text import (
    content_words,
    find_numbers,
    normalize_text,
    normalize_title,
    split_sentences,
    tokenize,
)


def test_normalize_and_titles():
    assert normalize_text("deep  learn-\ning\tmodels") == "deep learning models"
    assert normalize_title("BERT: Pre-training of Deep  Bidirectional Transformers!") == \
        "bert pre training of deep bidirectional transformers"


def test_tokenize_and_numbers():
    assert tokenize("Accuracy rose to 93.5% on CIFAR-10.") == \
        ["accuracy", "rose", "to", "93.5%", "on", "cifar", "-", "10", "."]
    assert find_numbers("We use 3 layers and 0.1 dropout, reaching 85%.") == ["3", "0.1", "85%"]
    assert "the" not in content_words("The model is good")


def test_split_sentences_abbreviations():
    text = "We follow Smith et al. in this work. Results are in Fig. 3. The model wins, e.g. on SQuAD."
    assert split_sentences(text) == [
        "We follow Smith et al. in this work.",
        "Results are in Fig. 3.",
        "The model wins, e.g. on SQuAD.",
    ]
    assert split_sentences("") == []
