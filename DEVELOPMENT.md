# Development guide

## Environment setup (uv)

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

The `dev` extra installs `pytest`, `coverage`, `mypy`, `ruff`, `Cython`, and
`setuptools`.

Python 3.11 to 3.14 is supported, and CI (`.github/workflows/build.yaml`) runs
every step below on each of these versions on Linux.

## Building the Cython extensions

The hot paths are implemented as Cython kernels
(`src/optical_networking_gym/optical/kernels/*.pyx` and
`src/optical_networking_gym/runtime/_request_analysis_kernels.pyx`). Build them
in place with:

```bash
DEBUG=1 python setup.py build_ext --inplace
```

The generated `.c` files and compiled `.so` files are gitignored. `cythonize`
(Cython is part of `build-system.requires`) writes a `.c` file only when there
is none, or when the `.pyx` or a file it depends on is newer; otherwise the
build compiles the `.c` left by the previous one. Generated C depends on the
numpy it was generated against (currently Python 3.11 resolves numpy 2.4 and
the newer versions numpy 2.5), and C generated with numpy 2.5 does not compile
against numpy 2.4. Delete the `.c` files after switching the environment to
another Python or numpy.

### Pure-Python kernel fallback

Each `.pyx` kernel in `optical/kernels/` has a `.py` twin with the same API.
When the compiled extension is not present, Python imports the `.py` module
instead, so the package works (more slowly) without a compiler. The
request-analysis kernel (`runtime/_request_analysis_kernels.pyx`) is guarded by
a `try`/`except ImportError` in `runtime/request_analysis.py`, which falls back
to equivalent pure-Python implementations in the same module. Because CI always
builds the extensions, the `.py` twins are excluded from coverage measurement
(see `[tool.coverage.run] omit` in `pyproject.toml`).

## Tests, lint, type check

```bash
python -m pytest -q            # test suite
ruff check .                   # lint (config in pyproject.toml)
mypy src                       # type check (config in pyproject.toml)
coverage run -m pytest && coverage report -m   # tests with coverage (fail_under=78)
```

One-shot build + test:

```bash
DEBUG=1 python setup.py build_ext --inplace && coverage run -m pytest && coverage report
```

## Building the sdist and the wheel

```bash
uv build --python 3.13
```

This writes the sdist to `dist/` and then builds the wheel from that sdist, not
from the checkout, which is also what installing the sdist does. So it fails if
the sdist lacks something the build needs. Without `--python`, `uv build` takes
the interpreter of the project's `.venv`.

- The sdist holds the package sources, `setup.py`, `pyproject.toml`,
  `MANIFEST.in`, the README and the licence files. `MANIFEST.in` adds the
  Cython sources by pattern (`*.pyx`, and `*.pxd`/`*.pxi` once there are any;
  until then setuptools warns that these two match nothing), so a new kernel
  needs no entry there. It also keeps the generated `.c` files out, for the
  reason given above: every build from the sdist runs `cythonize` against its
  own numpy. The tests and the examples are not in the sdist.
- The wheel holds the Python modules, the compiled extensions and the topology
  files. `[tool.setuptools.exclude-package-data]` in `pyproject.toml` keeps
  the Cython sources out of it.

The last CI step does this build and checks the result. To check by hand,
install the wheel into a new environment of the same Python version (`uv venv`
does not look at `.venv` and may pick another one unless told) and import a
kernel from outside the checkout, where the source tree cannot be picked up
instead:

```bash
tar -tzf dist/*.tar.gz | grep -E '\.(pyx|c)$'   # the .pyx files, no .c
uv venv --python 3.13 /tmp/wheel-env
uv pip install --python /tmp/wheel-env dist/*.whl
cd /tmp && wheel-env/bin/python -I -c \
  "from optical_networking_gym.optical.kernels import qot_kernel; print(qot_kernel.__file__)"
```

The path printed must be a compiled extension (`.so`) inside `/tmp/wheel-env`,
not `qot_kernel.py`.

## Editor

We recommend VSCode with the `ktnrg45.vscode-cython` extension for `.pyx`
highlighting and completion.

## References

- https://github.com/gursky1/cygym/blob/master/cygym/acrobot.pyx
