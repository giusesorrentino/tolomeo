from tolomeo._lib.seeds import _resolve_seed


def test_resolve_seed():
    assert _resolve_seed(0) == 0  # not taken for a missing one
    first, second = _resolve_seed(None), _resolve_seed(None)
    assert isinstance(first, int)
    assert first != second
