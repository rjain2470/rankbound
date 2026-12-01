# Verification

Each bound that `rankbound` proves is written into a *witness*. Each witness can be verified using `rankbound check`, which is independent of `rankbound`.

## Witnesses

A witness is a file of the form `<curve>.witness.json` or `<curve>.witness.json.gz`. Its `format` key holds an identifier that specifies the method used to obtain the bound.

For a curve with 2-torsion, the *2-isogeny witness* gives, for each 2-isogeny, bases of both Selmer groups, the points from which the Cassels pairings are computed,
an optional Cassels–Tate section, and the bound from that isogeny. The checker then recomputes both Selmer groups from their local images, recomputes the ranks
of the pairings, and takes the least bound, lowered by one when its parity disagrees with the root number.

For curves without 2-torsion, each *Selmer witness* is computed assuming the GRH and contains the following:

- the cubic field $K$, given by an index form $F$, and the bound of \[BDF08\];
- the primes $S$, and the odd bad primes left out of $S$ with their Tamagawa numbers;
- the relations, each a string such as `"a,b:hexprimes"`, which denotes $a - b\alpha$ for a root $\alpha$ of $F(x, 1)$,
  followed by the primes of $F(a, b)$;
- the steps of the Gaussian elimination over $`\mathbb{F}_2`$ that combine the relations;
- elements of $`K^*/K^{*2}`$ built from the relations, the characters that prove them independent, and local points;
- optionally, a Cassels–Tate section;
- the bounds it claims.

If a curve without 2-torsion has a sufficiently small cubic field, its rank bound can be computed unconditionally. In
this case, its witness contains the same data, except Minkowski's bound replaces the bound of \[BDF08\].

Every key and the checks applied to it are specified in the [witness specification](witness-spec.md).

| witness | curves |
|---|---|
| [2-isogeny witness](witness-spec.md#5-the-2-isogeny-witness) | $`E(\mathbb{Q})[2] \ne 0`$ |
| [Selmer witness](witness-spec.md#6-the-selmer-witness) | $`E(\mathbb{Q})[2] = 0`$ |
| [Selmer witness with unpacked lists](witness-spec.md#appendix-a-the-selmer-witness-with-unpacked-lists) | $`E(\mathbb{Q})[2] = 0`$ |

`rankbound` writes the first two, and the third when the packed lists of the Selmer witness cannot keep their meaning.

## Checking

Each witness gets one of the following verdicts.

| verdict | meaning |
|---|---|
| `accepted` | Every check passed. |
| `rejected` | A check failed, the file is malformed, or it is for another curve than `--curve`. |
| `limit` | The witness is over one of the limits below, and is not checked. Nothing is decided. |
| `error` | The checker could not run, for example, without PARI/GP 2.17 or later, or with `check` not built from `check.c` as it is. |

A witness is over a limit, and is not checked, when

- it is larger than `--max-mb`, or its JSON is, or, without `--max-mb`, its JSON is larger than 4,000 MB;
- its JSON is beyond 100 MB and more than 50 times the size of its gzip file;
- its check takes longer than `--max-seconds`, or, without it, a PARI/GP process or `check rel` runs for more than 24
  hours (`check rank` then runs without a time limit);
- it has a number of more than 4,000 digits, or a relation of more than 4,000 characters;
- in a Selmer witness with the bound of \[BDF08\], $B$ is above Bach's bound $`12 \log^2 \lvert d_K \rvert`$;
- in a Selmer witness with Minkowski's bound, $`B > 2(4/\pi)(2/9)\sqrt{\lvert d_K \rvert} + 100`$;
- in a Selmer witness, $`c_3`$ has more digits than the larger of 60 and a quarter of the digits of $`d_K`$ plus 10, as
  it is factored;
- a prime of `rank_lower_bound.primes`, or of `characters.primes`, is $2^{64}$ or more;
- a relation is beyond the C program `check`, because it has a number of more than 4,096 32-bit limbs or too many primes;
- the linear algebra over $`\mathbb{F}_2`$ fits neither in 85% of the free memory nor, in blocks, in 90% of the free
  disk of its temporary folder (`CHECK_RANK_MEM_MB`, `CHECK_RANK_TMPDIR` and `CHECK_RANK_TMP_MB` set these);
- PARI/GP runs out of memory, at 8 GB per process;
- its limits cannot be computed from its numbers.

The checks on $B$ and $`c_3`$ come before any work that they bound. A prime of $2^{64}$ or more in a relation is not a
limit, as that relation goes to PARI/GP instead of `check`. The exact meaning of each verdict, and the order of the
checks, are in the [witness specification](witness-spec.md#7-verdicts).

### The trusted base

The checker is the folder `rankbound/check/`, of four files: `__init__.py` and `selmer.py` in Python, `check.gp` in
PARI/GP, and `check.c` in C. It does not share code with the prover, and its hash, printed with every verdict, covers
exactly these four files. `make trusted` prints their lengths. The independence is of code, not of authors or of
algorithms. The prover's 2-isogeny descent, local solubility and Cassels–Tate pairing are ports of the checker's GP
functions, and its Tate's algorithm and root number are ports of PARI/GP's.

A verdict relies on the following.

- PARI/GP 2.17 or later, whose version is printed with every verdict, and in particular:
  - for the field: `nfinit`, `nfcertify` (that the order is maximal), `nfisisom`, `nfroots`, `idealprimedec`,
    `idealval`, `idealhnf`, `idealpow`, `idealstar`, `ideallog`, `nfmodprinit`, `nfmodpr`, `nfeltval`, `nfeltnorm`,
    `nfeltmul`, `nfeltpow` and `nfalgtobasis`;
  - for the curve: `ellinit`, `ellminimalmodel`, `elltors`, `ellrootno` (on which every parity step rests),
    `elllocalred` (Tamagawa numbers and reduction types), `ellcard`, `ellisoncurve` and `ellmul`;
  - for primes: `isprime` (APRCL), `ispseudoprime`, `factor`, `forprime`, `nextprime`, `addprimes` and
    `removeprimes`;
  - for polynomials: `polisirreducible`, `poldisc`, `polresultant`, `polrootsmod`, `polrootspadic`, `polrootsreal`
    and `polsturm`;
  - `kronecker`, `hilbert`, `valuation`, `matrank`, `matker`, the $p$-adic `sqrt`, and PARI's exact arithmetic.

  The results of `nfinit`, `factor` and `polrootsreal` are confirmed by other functions in this list. The checker never
  calls `bnfinit`, `bnfcertify`, `bnfsunit`, `ellrank` or `ellsaturation`.
- The program `check`, compiled from `check.c`, which checks each relation $a - b\alpha$ and $(p)$ in exact integer
  arithmetic and computes the ranks over $`\mathbb{F}_2`$. It proves its primes, all below $2^{64}$, by Miller–Rabin to
  the 12 bases 2, 3, …, 37, which is a proof below $`3.18 \cdot 10^{23}`$ (Sorenson–Webster, 2017).
- Python 3.9 or later, with its standard library.
