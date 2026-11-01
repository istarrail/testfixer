import pytest

from parser import normalize_numbers, parse_integer, record_status, require_name, sort_scores


@pytest.mark.parametrize("value", [None, ""])
def test_empty_input_is_zero(value):
    assert parse_integer(value) == 0


def test_numeric_strings_are_converted_before_sorting():
    assert normalize_numbers(["10", "2", 1]) == [1, 2, 10]


def test_scores_sort_descending():
    assert sort_scores([3, 10, 1]) == [10, 3, 1]


def test_missing_name_raises_value_error():
    with pytest.raises(ValueError, match="name"):
        require_name({})


def test_missing_status_defaults_to_pending():
    assert record_status({}) == "pending"
