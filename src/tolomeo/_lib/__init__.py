"""
Private helpers used by more than one subpackage of tolomeo, with no better place.

The modules here import nothing from the rest of tolomeo, so every module can import
them without circular imports.

* ``messages``: the warnings for the user and the progress on one line.
* ``optional``: a clear error when matplotlib is missing.
* ``parallel``: the number of threads of a ``workers`` argument.
* ``seeds``: the seed of the random numbers, drawn when it is None.
* ``units``: quantities given with or without a unit, and the conversions of the maps.
"""
