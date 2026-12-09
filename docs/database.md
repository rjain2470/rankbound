# Database

The database covers the 8,815 curves submitted to ICARM's
[Elliptic Curve Rank Leaderboard](https://elliptic-rank.icarm.cloud/) as of 2026-12-08 00:00 UTC, each with the rank $r$
listed there at that time. Every witness was computed and checked with `rankbound`.

For the 4,537 curves with rational 2-torsion, the witness proves an unconditional upper bound by descent via 2-isogeny. Since 
every one of these equals their lower bound, the rank of each of these curves is proved exactly. For the 4,278 curves without
rational 2-torsion, the witness proves a bound assuming the GRH. This bound is sharp for 4,273 of them, and exceeds the lower bound only for #442, with a lower rank bound of $19$ and an upper bound of $20$.

The remaining four curves do not have a witness. The discriminant of #289 has a cofactor of 432 digits that we could not
factor, so its bad primes are not known. The curves #374 and #443 give too few relations, even at the largest setting
of the sieve. Finally, the cubic field of #568 is defined by a polynomial with a coefficient of 1,441 bits, which is
more than the sieve can take.

## Running times

The witnesses were checked on the nodes of a computing cluster, with 1 core for a witness under 2 MB, 4 cores under
20 MB, 16 cores under 50 MB and a whole node of 126 cores for larger ones. Checking all 8,811 witnesses took 10.9 hours
of wall time. By the witness and its bound $S$, a check took the following wall time.

| witness, bound $S$ | witnesses | median | 90th percentile | largest |
|---|---|---|---|---|
| 2-isogeny, all ranks | 4,537 | 0.2 s | 0.2 s | 0.4 s |
| Selmer, 0–19 | 3,176 | 0.2 s | 0.5 s | 1.6 s |
| Selmer, 20–27 | 788 | 1.3 s | 2.7 s | 30 min |
| Selmer, 28 | 93 | 6.5 s | 32 s | 10 min |
| Selmer, 29 | 69 | 7 s | 28 s | 91 s |
| Selmer, 30 | 79 | 16 s | 34 s | 332 s |
| Selmer, 31 | 60 | 32 s | 14 min | 55 min |
| Selmer, 32 | 9 | 18 min | 52 min | 71 min |

Of the curves submitted from 2026-11-26 on, 638 were proved on the same cluster with `rankbound` 3.1 and 3.2, each from
scratch with the cores shown. Two of them, #8647 and #8658, reached their time limit and were resumed on a whole node,
so their wall time adds up their runs. Sieving, the search for relations, is the bulk of the work for a Selmer witness
of large rank.

| witness, bound $S$ | curves | cores | sieving, median | sieving, largest | wall time, median | wall time, largest |
|---|---|---|---|---|---|---|
| 2-isogeny, all ranks | 116 | 1 | under 0.01 core-hours | under 0.01 core-hours | 1 s | 7 s |
| Selmer, 0–19 | 309 | 1–4 | under 0.01 core-hours | under 0.01 core-hours | 4 s | 43 s |
| Selmer, 20–27 | 131 | 4–42 | under 0.01 core-hours | 0.11 core-hours | 8 s | 301 s |
| Selmer, 28 | 4 | 16 | under 0.01 core-hours | 0.03 core-hours | 39 s | 45 s |
| Selmer, 29 | 13 | 16 | 0.04 core-hours | 0.28 core-hours | 52 s | 167 s |
| Selmer, 30 | 27 | 36 | 0.15 core-hours | 1.45 core-hours | 79 s | 55 min |
| Selmer, 31 | 32 | 36–126 | 0.57 core-hours | 17.97 core-hours | 146 s | 10.4 h |
| Selmer, 32 | 6 | 60–126 | 2.28 core-hours | 20.68 core-hours | 12 min | 5.0 h |

## The record

The witnesses are stored on [Zenodo](https://doi.org/10.5281/zenodo.23479585). Since most of them are small, they are
grouped by rank into the following files.

| file | contents |
|---|---|
| `icarmN.json.gz` | the witness of curve #N, for each of the 69 curves of rank at least 31 |
| `icarm_rank28.json.gz`, `icarm_rank29.json.gz`, `icarm_rank30.json.gz` | the witnesses of rank 28, 29 and 30 |
| `icarm_rank00-27.json.gz` | the witnesses of rank at most 27 |
| `icarm.tsv` | the table below |
| `README.md` | a description of the record |
| `SHA256SUMS` | the checksums of the other files |

The file `icarm.tsv` has one row per curve with the following columns.

| column | value |
|---|---|
| `name`, `icarm_id` | `icarmN` and $N$, the curve's id on the leaderboard |
| `file` | the file holding the witness |
| `offset`, `length` | the byte range of the curve's witness in `file`, gzipped |
| `rank lower bound`, `rank upper bound` | Lower and upper bounds $r$ and $S$ |
| `rank = r?` | `yes` when $S = r$, so that the rank is proved |
| `GRH` | `yes` when the bound assumes the GRH, `no` when it is unconditional |
| `cubic field` | `totally real` or `complex`, for the cubic field of a curve without rational 2-torsion. A curve with rational 2-torsion has `-`, as its 2-division polynomial has a rational root. When it is `totally real`, the Riemann hypothesis for Dedekind zeta functions of totally real fields suffices for the bound |
| `torsion` | $`E(\mathbb{Q})_{\mathrm{tors}}`$ as given by PARI's `elltors`, e.g. `[]`, `[5]`, `[2, 2]` |
| `minimal model` | the reduced minimal model, `a1,a2,a3,a4,a6` |
| `sha256` | the sha256 of the uncompressed witness |
| `verified` | when and how the witness was checked: the date, PARI/GP's version and the checker's hash |
| `root number` | the root number $w$ of $E$, `+1` or `-1`, as computed by the checker (empty without a witness) |

The repository's `witnesses.tsv` has the same format, without `offset` and `length`, except that there `file` names the witness as written by `rankbound unpack`. The format of each witness is described in the [witness specification](witness-spec.md).

To check a witness, first extract it from its file. For example, `rankbound unpack icarm_rank28.json.gz --ids 3862`
writes the witness of rank-28 curve #3862 to `./witnesses/icarm3862.witness.json.gz` and checks it against its
sha256. Then, `rankbound check` takes the witnesses and prints a verdict for each. With `--json`, it prints one JSON
verdict per witness, with exit status 0 if every witness passes.

## Downloading a witness

One witness can be downloaded without the rest of its file. For curve #N,

```
rankbound fetch N
```

downloads the witness from the latest version of the record, writes it to `./witnesses/` as `rankbound unpack` would,
checks its sha256 against the index of its file and the table, and, for a record of the same version, also against `witnesses.tsv` in a clone of the
repository, and prints the `rankbound check` command that checks it. The option `--record` selects another version of the record, by its id or DOI, and `--dir` another folder.

The same can be done by hand. Each file of witnesses is a sequence of gzip members. The first member is an index of
the file's curves, and each of the others is one witness, gzipped on its own. Hence, the bytes `offset` to
`offset + length - 1` of `file`, from the curve's row of `icarm.tsv`, form a complete gzipped witness. With `RECORD`
the id of a version of the record, and `FILE`, `START` and `END` the file and the first and last byte of the range,

```
curl -L -r START-END -o icarmN.witness.json.gz https://zenodo.org/api/records/RECORD/files/FILE/content
gunzip -c icarmN.witness.json.gz | sha256sum
```

downloads the witness, and the second command prints its sha256, which should equal `sha256` in the table. The range
is gzipped for every curve, also for those whose witness `rankbound unpack` writes uncompressed, and `rankbound check`
reads both forms.
