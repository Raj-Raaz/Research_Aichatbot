import pytest

from src.citations import extract_citations


@pytest.fixture
def sample_hits():
    return [
        {
            "paper": "bert.pdf",
            "page": 2,
            "text": "BERT uses bidirectional attention.",
            "blocks": [],
        },
        {
            "paper": "transformer.pdf",
            "page": 4,
            "text": "The Transformer uses self-attention.",
            "blocks": [],
        },
    ]


def test_valid_citation(sample_hits):
    result = extract_citations("Answer [1].", sample_hits)

    assert len(result) == 1
    assert result[0]["number"] == 1
    assert result[0]["paper"] == "bert.pdf"
    assert result[0]["page"] == 2


@pytest.mark.parametrize(
    "answer_text, expected_count",
    [
        ("Answer [1].", 1),
        ("Answer without citation.", 0),
        ("Invalid citation [9].", 0),
        ("Multiple citations [1][2].", 2),
        ("Duplicate citations [1][1].", 1),
        ("Mixed citations [1][9].", 1),
        ("Combined citations [1, 2].", 2),
    ],
)
def test_citation_extraction(sample_hits, answer_text, expected_count):
    result = extract_citations(answer_text, sample_hits)

    assert len(result) == expected_count
