"""Run the examples in the documentation of the public functions."""

import doctest

import snkit.network


def test_examples_in_docstrings():
    results = doctest.testmod(snkit.network)
    assert results.attempted > 0
    assert results.failed == 0
