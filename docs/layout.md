# Layout

This page describes what each file and folder of the repository is for. The repository has two programs, which do not
share code. The prover (`rankbound/`) computes a rank bound and writes a witness for it. The checker (`rankbound/check/`)
verifies a witness on its own, using only PARI/GP and Python. The tests, the documentation and the build files make up
the rest.

## How a bound is computed

`rankbound bound` and the Python API take each curve through the same steps of `runner.py`.

1. `curve.py` checks the input, computes the reduced minimal model and the torsion, and factors the discriminant
   (or takes the given bad primes). Given points, it proves the rank lower bound $r$.
2. The curve is routed by its 2-torsion. With rational 2-torsion, `descent.py` bounds the rank by descent via
   2-isogeny. Otherwise, `selmer.py` bounds the 2-Selmer rank over the cubic field from `field.py`. Its relations come
   from `sieve.py` and the siever `sieve.c`, under the GRH, or with `--uncond` from a search up to Minkowski's bound.
   The linear algebra goes to `linalg.py`. On either route, the Cassels–Tate pairing of `ctp.py` can lower the bound.
3. `witness.py` writes the witness into the curve's work folder, which records each step, so that a stopped run
   resumes where it stopped.
4. The checker runs as a separate process on a private copy of the witness's bytes. Its verdict counts only for those
   bytes and for the bound the route claims.
5. The result, with the bound, the hypothesis, the witness and the verdict, is printed, or returned by the API.

The checker reads only the witness and the curve. Hence, a witness written by any program can be checked the same way.

## The prover

| File | Purpose |
|---|---|
| `rankbound/__init__.py` | The Python API, `rankbound(ainvs, ...)`, and its result. |
| `rankbound/__main__.py` | The entry point of the `rankbound` command, which sends `check` to the checker and every other command to `cli.py`. |
| `rankbound/cli.py` | The command line, with its options, the lines it prints and its exit status. |
| `rankbound/runner.py` | The single path from a curve to a checked bound, shared by the API and the command line. |
| `rankbound/core.py` | The data passed between modules, such as errors, requests, proof data and results. |
| `rankbound/messages.py` | The text of every line shown to the user. |
| `rankbound/machine.py` | The cores, memory and end time of the machine or Slurm job. |
| `rankbound/runtime.py` | The budget, the work folder and its files, subprocesses and progress reports. |
| `rankbound/curve.py` | Input checks, factoring of the discriminant, lookups in `witnesses.tsv`, and the lower bound from points. |
| `rankbound/arith.py` | Integer and polynomial arithmetic. |
| `rankbound/field.py` | The cubic field of a curve without rational 2-torsion. |
| `rankbound/linalg.py` | Linear algebra over $`\mathbb{F}_2`$, through `f2elim` and `f2kernel`. |
| `rankbound/witness.py` | The witness formats and the writing of witness files. |
| `rankbound/sieve.py` | The search for relations for the 2-Selmer bound, which drives the siever. |
| `rankbound/ctp.py` | The Cassels–Tate pairing on the 2-Selmer group. |
| `rankbound/descent.py` | The unconditional bound by descent via 2-isogeny, for curves with rational 2-torsion, and its witness. |
| `rankbound/selmer.py` | The 2-Selmer bound for curves without rational 2-torsion, and its witness. |
| `rankbound/bundle.py` | Reading and writing the database's bundles of witnesses, and `rankbound unpack`. |
| `rankbound/fetch.py` | `rankbound fetch`, which downloads one witness from the database's record on Zenodo. |
| `rankbound/sieve.c` | The siever, which finds the relations. |
| `rankbound/f2elim.c` | Elimination over $`\mathbb{F}_2`$ for the class group bound, with a record that the checker replays. |
| `rankbound/f2kernel.c` | Kernel vectors over $`\mathbb{F}_2`$ for the 2-descent, by block Lanczos. |
| `rankbound/native.mk` | The C programs and their compiler flags, shared by the `Makefile` and `setup.py`. |

## The checker

The checker in `rankbound/check/` does not import from the prover, which `tests/test_check_imports.py` enforces. It
treats every witness as untrusted input and recomputes what the witness claims. A verdict therefore depends only on
the four files below, PARI/GP, Python, the C compiler and the C library. Every verdict records the checker's hash,
which covers exactly these four files, and the compiled program `check` runs only if the sha256 of its source, which
the build embeds in it, is that of this `check.c`.

| File | Purpose |
|---|---|
| `rankbound/check/__init__.py` | The `rankbound check` command, the verdict, the checks of a witness's form, and the checks of 2-isogeny witnesses. |
| `rankbound/check/selmer.py` | The checks of witnesses for curves without rational 2-torsion. |
| `rankbound/check/check.gp` | The checks written in PARI/GP. |
| `rankbound/check/check.c` | The check of the relations and of ranks over $`\mathbb{F}_2`$, in exact integer arithmetic. |

## Documentation and other files

| File | Purpose |
|---|---|
| `README.md` | An overview, installation and a quickstart. |
| `docs/usage.md` | The commands and the Python API. |
| `docs/algorithms.md` | The mathematics behind each bound, with references. |
| `docs/verification.md` | The checker's verdicts, its limits and what it trusts. |
| `docs/witness-spec.md` | The specification of the witness formats. |
| `docs/database.md` | The database of witnesses for the ICARM curves, and its record on Zenodo. |
| `docs/layout.md` | This page. |
| `witnesses.tsv` | The table of the database's curves, which `rankbound lookup` reads. |
| `pyproject.toml`, `setup.py` | The package definition. `setup.py` compiles the C programs during `pip install`. |
| `Makefile` | The build and test targets, listed below. |
| `CITATION.cff` | How to cite `rankbound`. |
| `LICENSE` | The GNU General Public License, version 2 or later. |
| `.github/workflows/test.yml` | Continuous integration on Linux and macOS, and on Linux with Python 3.9. |

## Tests

| File | Purpose |
|---|---|
| `tests/test_check*.py` | Tests of the checker, covering its form checks, its mathematics, its C program, its limits, attacks on it and its independence from the prover. |
| `tests/test_*.py` | Tests of the prover, one module or concern per file, and of the release's behavior. |
| `tests/test_readme.py` | A test that the examples in the README and `docs/usage.md` print what they show. |
| `tests/test_public.py` | A test that the repository does not contain internal notes or private paths. |
| `tests/helpers.py` | Code shared by the tests. |
| `tests/shards.py` | The parallel runner of the test modules, used by `make test`. |
| `tests/regression.py` | A regression run that bounds the curves of `tests/data/quick.tsv` and compares them with the expected bounds. |
| `tests/selmer_mk.gp` | The data of a witness built independently of the prover, used to test the checker. |
| `tests/data/` | Witnesses, curve lists, reference values, reference code in PARI/GP, and a stand-in for GMP-ECM. |

## Makefile targets

| Target | Action |
|---|---|
| `make build` | Compiles the C programs. |
| `make build-strict` | Compiles them with warnings treated as errors. |
| `make test` | Runs all tests in parallel (`JOBS` processes, 3 by default). Requires PARI/GP. |
| `make test-fast` | Runs all tests with fewer random cases. |
| `make test-asan` | Runs the tests that use a C program, with the programs built under AddressSanitizer and UBSan. |
| `make build-asan`, `make asan-tests` | Builds the sanitizer build alone, and lists the test modules that `make test-asan` runs. |
| `make lint` | Runs `ruff` with the rules in `pyproject.toml`. |
| `make typecheck` | Runs `mypy` on the public interfaces. |
| `make trusted` | Prints the number of lines in the checker's sources. |
| `make clean` | Removes the compiled programs. |

A development checkout may contain further folders, such as `bench/`, which are not part of the release.
