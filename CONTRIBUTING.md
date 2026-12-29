# Contributing to Tolomeo

A map is useful only if it is right, so in `tolomeo` correctness comes first, then clarity, then speed. A change that makes the code faster is welcome, but never at the cost of a wrong or less accurate map, and a speed-up that makes the code much harder to read needs a good reason.

## Development setup

First, fork this repository, then clone your fork and enter the project directory:

```bash
git clone https://github.com/YOUR_USERNAME/tolomeo.git
cd tolomeo
```

Add the original repository as the `upstream` remote, to keep your fork up to date:

```bash
git remote add upstream https://github.com/giusesorrentino/tolomeo.git
```

Before starting new work, pull the latest changes:

```bash
git pull upstream main
```

Then follow the section [For development](README.md#for-development) of the README, which installs `uv`, the virtual environment and all the dependencies. The `dev` group, installed by `uv sync`, is the only one.

### Git hooks

After installing the dependencies, set up the git hooks:

```bash
$ uv run pre-commit install
pre-commit installed at .git/hooks/pre-commit
```

They run at every `git commit`. If a hook fails, the commit is blocked: some hooks fix the files by themselves, and then it is enough to `git add` them and commit again.

## How to contribute

> [!IMPORTANT]
> Before working on a new feature or a major change, please open an issue to discuss it, so that no effort is wasted. Use one of the issue templates: the title already starts with the right prefix.

Create a new branch for your changes, called `type/short-description`, where `type` is one of the types of the [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/). For example, a branch that fixes the pixel of the samples on the border of the map could be `fix/border-pixels`. Unrelated changes go in separate branches.

Open the pull request against `main` and fill in its template, including the part on the use of AI tools. The `maintenance/*` branches are for the maintainers, who bring there the fixes that an older release needs.

### Commit conventions

All the commits, and the titles of the pull requests, follow the Conventional Commits:

```text
<type>[optional scope][!]: <description>
```

- The types in use are `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `style`, `build` and `chore`.
- The scope is the subpackage, when the change is limited to one: `fix(io): ...`, `feat(mapmaking): ...`.
- A `!` before the colon marks a change that breaks the public API, the keys of the YAML files or the format of the FITS files: for example `refactor!: move SkyDip from io to calibration`. The release notes are written from these commits, so please do not forget it.

## Code style

`ruff` checks and formats the code. The hooks run it at every commit; to run it by hand:

```bash
spin lint path/to/file --fix
```

Without a path it works on the whole package. It always formats the files, with or without `--fix`.

Some conventions that `ruff` cannot check:

- The TOD has shape `(n_samples, n_det)` and a map `(ny, nx)`. In flags and masks, `True` means a good sample.
- Angles are in radians inside the package. A parameter with a physical unit states it in its docstring.
- Every module of a public subpackage starts with an underscore; the public names are the ones in the `__all__` of the subpackage.
- Docstrings follow the [NumPy style](https://numpydoc.readthedocs.io/en/latest/format.html) and give the type, the shape and the unit of every array. Formulas and methods taken from the literature cite their source.
- Code, comments and docstrings are in American English.

## Testing

Run the test suite before opening a pull request:

```bash
spin test
```

or only a file or a directory:

```bash
spin test tests/unit/mapmaking/test_maps.py
```

All the tests must pass. A warning that a test does not expect counts as a failure. The tests that save a figure need LaTeX, and are skipped without it.

- A new function needs its tests, and a fix needs a test that fails without it.
- Prefer a known answer: a closed form, a signal that is injected and must come back, or a slow and simple version of the same calculation. State the tolerance, and why.
- Do not add real MISTRAL data: the tests work on the small synthetic scans of `tests/common.py`.

If you change the dependencies, the packaging or what is imported at start-up, run also

```bash
spin smoke
```

which builds the package and tests it in a clean environment, with and without `matplotlib`.

## License

`tolomeo` is distributed under the [MPL-2.0](LICENSE), and so are the contributions to it. If you adapt code from another project, check that its license allows it, and write the source and the author at the top of the file. This holds for ROMA too: it is released under the GPL, and the parts already derived from it are here with the permission of its author.
