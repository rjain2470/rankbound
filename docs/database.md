# Database

The database covers the 8,512 curves submitted to ICARM's
[Elliptic Curve Rank Leaderboard](https://elliptic-rank.icarm.cloud/) as of 2026-12-01 00:00 UTC, each with the rank $r$
listed there at that time. Every witness was computed and checked with `rankbound`.

For the 4,512 curves with rational 2-torsion, the witness proves an unconditional upper bound by descent via 2-isogeny. Since 
every one of these equals their lower bound, the rank of each of these curves is proved exactly. For the 4,000 curves without
rational 2-torsion, the witness proves a bound assuming the GRH. This bound is sharp for 3,994 of them, and exceeds the lower bound only for #442, with a lower rank bound of $19$ and an upper bound of $20$.

The remaining five curves do not have a witness. The discriminants of #289 and #8503 have cofactors of 432 and 136 digits
that we could not factor, so their bad primes are not known. The curves #374 and #443 give too few relations, even at the largest setting
of the sieve. Finally, the cubic field of #568 is defined by a polynomial with a coefficient of 1,441 bits, which is
more than the sieve can take.

## The record

The witnesses are stored on [Zenodo](https://doi.org/10.5281/zenodo.23479585). Since most of them are small, they are
grouped by rank into the following files.

| file | contents |
|---|---|
| `icarmN.json.gz` | the witness of curve #N, for each of the 52 curves of rank at least 31 |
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
checks its sha256 against the index of its file and the table, and prints the `rankbound check` command that checks
it. The option `--record` selects another version of the record, by its id or DOI, and `--dir` another folder.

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
