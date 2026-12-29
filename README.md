# Tolomeo

[![Linux Tests](https://github.com/giusesorrentino/tolomeo/actions/workflows/linux.yaml/badge.svg?branch=main)](https://github.com/giusesorrentino/tolomeo/actions/workflows/linux.yaml)
[![codecov](https://codecov.io/gh/giusesorrentino/tolomeo/graph/badge.svg)](https://codecov.io/gh/giusesorrentino/tolomeo)
![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)
[![License: MPL 2.0](https://img.shields.io/badge/license-MPL--2.0-blue)](LICENSE)

`tolomeo` is derived from ROMA ([de Gasperis et al., 2005](https://doi.org/10.1051/0004-6361:20042512)), released under GPL-3.0-or-later; the derived parts are distributed here under MPL-2.0 with the author's permission.

## Installation

### With pip

To use `tolomeo` without changing its code, install it directly from GitHub, with Python 3.13 or later:

```bash
pip install git+https://github.com/giusesorrentino/tolomeo.git
```

This is enough to make maps. The plots (`tolomeo.plotting`, and `output.plot` in the YAML file of `tolomeo map`) need `matplotlib` too, which comes with the `plot` extra:

```bash
pip install "tolomeo[plot] @ git+https://github.com/giusesorrentino/tolomeo.git"
```

### For development

`tolomeo` manages its dependencies with [`uv`](https://docs.astral.sh/uv/). If you do not have it yet, follow the [installation guide](https://docs.astral.sh/uv/getting-started/installation/) by Astral.

Clone the repository and enter the project directory:

```bash
git clone https://github.com/giusesorrentino/tolomeo.git
cd tolomeo
```

Create a virtual environment:

```bash
uv venv
```

and activate it on macOS and Linux:

```bash
source .venv/bin/activate
```

or on Windows:

```powershell
.venv\Scripts\activate
```

The prompt of the terminal now starts with the name of the environment:

```bash
(tolomeo) $
```

> [!NOTE]
> Activate the environment again in every new terminal session.

With the environment active, install `tolomeo` with its core and development dependencies (`matplotlib` is one of them):

```bash
uv sync
```
