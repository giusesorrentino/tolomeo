import contextlib
import io
import logging
import subprocess
import sys

import pytest

import tolomeo


@pytest.fixture(autouse=True)
def restore_log_level():
    logger = logging.getLogger("tolomeo")
    level = logger.level
    yield
    logger.setLevel(level)


# -----------------------------------------------------------------------------
# logger of the package
# -----------------------------------------------------------------------------


def test_logger_defaults():
    logger = logging.getLogger("tolomeo")

    assert logger.level == logging.INFO
    assert not logger.propagate


def test_debug_and_info():
    logger = logging.getLogger("tolomeo")

    tolomeo.debug()
    assert logger.level == logging.DEBUG

    tolomeo.info()
    assert logger.level == logging.INFO


def test_messages_go_to_the_current_stdout(capsys):
    # Check that a module logger writes the bare message on stdout, as print does.
    logging.getLogger("tolomeo.mapmaking").info("hello")

    out, err = capsys.readouterr()
    assert out == "hello\n"
    assert err == ""


def test_messages_follow_a_redirection():
    buffer = io.StringIO()

    with contextlib.redirect_stdout(buffer):
        logging.getLogger("tolomeo.io").info("redirected")

    assert buffer.getvalue() == "redirected\n"


def test_debug_messages_hidden_by_default(capsys):
    logging.getLogger("tolomeo.processing").debug("details")

    out, _ = capsys.readouterr()
    assert out == ""


# -----------------------------------------------------------------------------
# plotting, imported at its first use
# -----------------------------------------------------------------------------


def _run(code):
    """Run ``code`` in a new interpreter: here tolomeo is already imported."""
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )


def test_import_does_not_import_matplotlib():
    done = _run(
        "import sys, tolomeo\n"
        "assert 'matplotlib' not in sys.modules\n"
        "assert 'plotting' in dir(tolomeo)\n"
        "tolomeo.plotting.plot_map\n"
        "assert 'matplotlib' in sys.modules\n"
    )

    assert done.returncode == 0, done.stderr


def test_without_matplotlib_only_plotting_fails():
    # None in sys.modules is a module that cannot be imported. Everything but plotting
    # works, the command line too, and the error says what to install.
    done = _run(
        "import sys\n"
        "sys.modules['matplotlib'] = None\n"
        "import tolomeo, tolomeo._cli\n"
        "tolomeo.mapmaking.gls_map\n"
        "tolomeo.plotting\n"
    )

    assert done.returncode == 1
    last_line = done.stderr.strip().splitlines()[-1]
    assert last_line.startswith("ModuleNotFoundError: The plots of tolomeo need")
    assert "`plot` extra" in last_line


def test_unknown_attribute_raises():
    with pytest.raises(AttributeError, match="no attribute 'plots'"):
        tolomeo.plots  # noqa: B018
