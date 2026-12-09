# Witness format specification

| | |
|---|---|
| Specification version | 1 |
| Witness kinds | the 2-isogeny witness and the Selmer witness, with their identifiers in [Section 9](#9-versioning) |
| Reference checker | `rankbound/check/`, checker hash `b8d6db86468ca9d4`, with PARI/GP 2.17 or later; the database's verdicts used PARI/GP 2.17.2 |

## Abstract

A `rankbound` witness is a JSON document that proves an upper bound on the rank of $`E(\mathbb{Q})`$ for one elliptic
curve $E$ over $\mathbb{Q}$, and optionally a lower bound. This document specifies the encoding of witnesses, the
meaning of each of their members, the checks that a checker applies to them, the verdicts it returns and the resource
limits of the reference checker. It is written for authors of independent checkers and of other programs that write
or read witnesses.

## Contents

1. [Introduction](#1-introduction)
2. [Conventions](#2-conventions)
3. [Encoding](#3-encoding)
4. [Members common to both kinds](#4-members-common-to-both-kinds)
5. [The 2-isogeny witness](#5-the-2-isogeny-witness)
6. [The Selmer witness](#6-the-selmer-witness)
7. [Verdicts](#7-verdicts)
8. [Resource limits](#8-resource-limits)
9. [Versioning](#9-versioning)
10. [Security considerations](#10-security-considerations)
11. [Examples](#11-examples)
12. [References](#12-references)

[Appendix A. The Selmer witness with unpacked lists](#appendix-a-the-selmer-witness-with-unpacked-lists)

## 1. Introduction

### 1.1 Scope

`rankbound` writes two kinds of witness. Each kind applies to the curves named below and proves its bound by the method
named there.

| witness | curves | method | hypothesis |
|---|---|---|---|
| 2-isogeny witness | $`E(\mathbb{Q})[2] \ne 0`$ | descent via each 2-isogeny, lowered by the isogeny pairings and the Cassels–Tate pairing | unconditional |
| Selmer witness | $`E(\mathbb{Q})[2] = 0`$ | the bound on the 2-Selmer group in the cubic field of $E$ | the GRH, or unconditional with Minkowski's bound |

The prover writes a variant, the Selmer witness with unpacked lists, when the packed lists of the Selmer witness
cannot keep their meaning. [Appendix A](#appendix-a-the-selmer-witness-with-unpacked-lists) specifies it by its
differences from the Selmer witness.

### 1.2 Related documents

This specification defines each member of a witness, the checks applied to it and the bound that follows. It states
the mathematical facts that the checks rely on without proof. Their justification is in
[algorithms.md](algorithms.md), to which each section links. The checker as a command, with its options and output,
is described in [verification.md](verification.md).

### 1.3 Overview of verification

This section is informative. A checker reads the file and checks the form of every member. It then recomputes the
minimal model, the torsion subgroup and the root number of the curve and compares them with the values the witness
records, and it computes the local images and classes, which a witness does not store. Every number in the witness's
claims must equal the value the checker computes. Finally, the checker builds the statement of the theorem proved from
the values it has verified, and compares it with the witness's `statement`. An accepted witness therefore proves the
upper bound of the statement it carries, under the hypothesis that the statement names, provided that the trusted base
([Section 10.2](#102-trusted-base)) is correct. It proves the lower bound $r$ only when it gives the points
([Section 4.3](#43-the-rank-lower-bound)).

## 2. Conventions

### 2.1 Requirements language

The key words MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT, SHOULD, SHOULD NOT, RECOMMENDED, NOT RECOMMENDED, MAY and
OPTIONAL in this document are to be interpreted as described in BCP 14 \[[RFC 2119](#rfc2119)\]
\[[RFC 8174](#rfc8174)\] when, and only when, they appear in all capitals, as shown here.

### 2.2 Conformance

A *writer* is a program that produces witnesses, and a *checker* is a program that gives a verdict on them. The
*reference checker* is the checker identified at the head of this document. A witness is *valid* if it meets every
requirement of this document for its identifier. The validation procedure of each kind of witness lists these
requirements in the order in which the reference checker applies them.

- A writer MUST produce only valid witnesses.
- A checker MUST NOT return `accepted` for a witness that is not valid, or for a witness that it did not check
  completely.
- A checker MUST reject every identifier, key, value and relation line that this document does not define.
- A checker MAY decline to check a witness that exceeds one of its resource limits, and MUST then return `limit`, not
  `rejected` ([Section 7](#7-verdicts)). Its limits MAY differ from those of the reference checker
  ([Section 8](#8-resource-limits)).
- A checker SHOULD accept every valid witness within its limits.

### 2.3 Grammars

Grammars are written in ABNF \[[RFC 5234](#rfc5234)\], with the core rule `DIGIT`. Every quoted string in a grammar is
case-sensitive, as if written with the `%s` prefix of \[[RFC 7405](#rfc7405)\].

### 2.4 Notation

The following notation is used throughout. "Step 3" and similar references in the table refer to the steps of
[the 2-Selmer bound](algorithms.md#the-2-selmer-bound) in algorithms.md.

| symbol | meaning |
|---|---|
| $E$, $\Delta$, $w$ | the curve, its minimal discriminant and its root number |
| $`\Sigma_0`$ | the set consisting of 2 and the primes of bad reduction (`curve.bad_primes`) |
| $T$ | the cubic $`T(x) = x^3 + b_2x^2 + 8b_4x + 16b_6`$ of a model of $E$, so that the model is isomorphic to $`y^2 = T(x)`$; it is taken on the minimal model unless stated otherwise ([algorithms.md](algorithms.md#curves-with-rational-2-torsion)) |
| parity floor | of an integer $B$, the largest integer $S \le B$ with $`(-1)^S = w`$ ([algorithms.md](algorithms.md#the-2-parity-theorem)) |
| $`\mathbb{Q}(\Sigma, 2)`$ | the subgroup of $`\mathbb{Q}^*/\mathbb{Q}^{*2}`$ of classes with even valuation outside $\Sigma$, with basis $-1$ and the primes of $\Sigma$ |
| $K$, $\theta$ | the cubic field $`\mathbb{Q}[x]/(T)`$ when $T$ is irreducible, and the image of $x$ in it ([algorithms.md](algorithms.md#the-2-selmer-bound)) |
| $`(r_1, r_2)`$ | the signature of $K$ |
| $F$, $\alpha$ | the index form $`F(x, y) = c_3x^3 + c_2x^2y + c_1xy^2 + c_0y^3`$, primitive with $`\mathrm{disc}~F = d_K`$, and a root $\alpha$ of $F(x, 1)$, so that $`K = \mathbb{Q}(\alpha)`$ and the ring of $F$ is $`\mathcal{O}_K`$ |
| $`\mathfrak{J}`$ | the ideal with $`\mathfrak{J}^{-1} = \mathcal{O}_K + \alpha\mathcal{O}_K`$; it is supported on the primes of degree 1 at the point $(1 : 0)$ above the primes of $`c_3`$, and $`(a - b\alpha)\mathfrak{J}`$ is integral of norm $`\lvert F(a, b) \rvert`$ for coprime $a$ and $b$ |
| $B$, $`n_s`$ | the bound on the norms of generators of the class group, and the number of prime ideals of $K$ of degree 1 and norm less than $B$ (step 3) |
| small, large | a prime ideal of $K$ is small if it has degree 1 and norm less than $B$, and large otherwise |
| $S$, $`S_K`$ | the set of primes in `s_primes` ($`S \subseteq \Sigma_0`$), and the set of prime ideals of $K$ above them (step 1) |
| relation, vector | an element $\gamma$ of $`K^*`$ given by a relation line, and the set of prime ideals $\mathfrak{P}$ at which $`v_{\mathfrak{P}}(\gamma)`$ is odd |
| $`\dim V_0`$, $G$, $k$, $U$ | the dimensions given by the eliminations: $`G = n_s - \dim V_0`$ bounds $`\dim \mathrm{Cl}(K)[2]`$, $k$ bounds $`\dim \mathrm{Cl}_S(K)[2]`$, and $`U = r_1 + r_2 + \#S_K + k`$ bounds $\dim K(S, 2)$ (steps 2 and 3) |
| elements, $V$, $v$ | the products $`x_i`$ of relations that lie in $K(S, 2)$, their span, and the number of elements (step 4) |
| $`\mathrm{im}_p`$, $`d_p`$ | for $`p \in S \cup \{\infty\}`$, the image of $`E(\mathbb{Q}_p)`$ under $P \mapsto x(P) - \theta$, and its dimension (step 5) |
| $u$, $n$ | the Brumer–Kramer terms (step 7) |

The rank bound that a witness proves is called the *bound proved*. In the Selmer witness it is the claim `S` or
`S_ctp`, which is unrelated to the set $S$.

## 3. Encoding

### 3.1 JSON text

A witness is one JSON text \[[RFC 8259](#rfc8259)\], encoded in UTF-8 without a byte order mark, whose value is an
object. In addition, the following constraints, taken from I-JSON \[[RFC 7493](#rfc7493)\] and from this document, hold.
A witness that violates one of them is invalid.

- An object does not have two members with the same name.
- The tokens `NaN`, `Infinity` and `-Infinity` do not occur.
- Every value of type int, int+, sign or small ([Section 3.2](#32-value-types)) that is a JSON number is an integer,
  written without a fraction or an exponent. Thus `1.0` and `1e0` are not integers, and neither are `true` and `false`.
- Every object has exactly the members that this document lists for it, except that a member marked optional MAY be
  absent. The members MAY appear in any order, with any whitespace between tokens.

A reader MUST parse JSON integers exactly. A parser that rounds integers beyond $2^{53}$ does not conform. A reader MAY
reject nesting deeper than its parser allows. A valid witness does not nest arrays and objects more than eight levels
deep. A JSON integer of more than 4,000 digits exceeds a limit.

### 3.2 Value types

Every value has one of the following types. A string of type num, num+, rat or small of more than 4,000 characters
exceeds a limit.

| type | value |
|---|---|
| int | a JSON integer $\ge 0$ |
| int+ | a JSON integer $\ge 1$ |
| sign | the JSON integer `1` or `-1` |
| num | a string holding an integer in canonical decimal form, matching `0\|-?[1-9][0-9]*`, such as `"0"` or `"-12"`; `"012"`, `"+1"` and `"-0"` do not match |
| num+ | a string holding a positive integer in canonical decimal form, matching `[1-9][0-9]*` |
| rat | a string `"p"` or `"p/q"` matching `0\|-?[1-9][0-9]*(/[1-9][0-9]*)?`, with value $p/q$, not necessarily in lowest terms; zero is written `"0"` |
| small | an int, or a string that is `"0"` or of type num+ |
| str | any string |
| name | a string of 1 to 64 characters, each a letter, a digit, `_`, `.` or `-` |
| date | a string matching `[0-9]{4}-[0-9]{2}-[0-9]{2}`; the reference checker does not check it further |

A *point* is a list `[x, y]` of two rats, and a *pair* is a list of two smalls. "List of $m$ T" means a JSON array of
exactly $m$ values of type T, and "list of T" means an array of any length, possibly empty.

Hexadecimal numbers occur only in relation lines ([Section 6.3](#63-relation-lines)). They are written in lowercase
and without leading zeros.

### 3.3 Compression

A file whose first two bytes are `1f 8b` is a gzip stream \[[RFC 1952](#rfc1952)\], and its decompressed bytes are the
JSON text. Compression is detected from these two bytes, not from the file name. A gzip stream that does not
decompress makes the witness invalid. The JSON text of a gzip file exceeds a limit when it is larger than 100 MB and
more than 50 times the size of the file ([Section 8](#8-resource-limits)).

### 3.4 File names

A writer SHOULD name a witness `NAME.witness.json`, or `NAME.witness.json.gz` when it is compressed, where `NAME` is
the value of the member `name`. A checker given a folder checks the files of these two forms in it, or, if the folder
does not contain any, the files of these forms in its subfolders one level down. A file named explicitly is checked
whatever its name.

### 3.5 Hashes

Hashes are SHA-256 \[[FIPS 180-4](#fips180)\], written as 64 lowercase hexadecimal digits.

- The *hash of a witness* is the hash of its uncompressed JSON bytes, as the database tables record it. The bytes of a
  gzip file are not canonical, so a witness MUST NOT be identified by the hash of its compressed bytes. The reference
  checker prints both hashes, as `sha256` (of the file as read) and `sha256_uncompressed`.
- The *checker hash* is the first 16 hexadecimal digits of the SHA-256 of the text consisting of one line `FILE HASH`,
  followed by a newline, for each of `__init__.py`, `selmer.py`, `check.gp` and `check.c` in that order, where `HASH`
  is the SHA-256 of that file of `rankbound/check/`.

## 4. Members common to both kinds

### 4.1 Top-level members

Both kinds of witness have the following members.

| key | type | required | constraints |
|---|---|---|---|
| `name` | name | yes | reported in the verdict, and not otherwise checked |
| `curve` | object | yes | [Section 4.2](#42-the-curve) |
| `statement` | str | yes | equal to the statement that the checker builds ([Section 4.4](#44-the-statement)) |
| `torsion` | list of int+ | yes | the invariants of $`E(\mathbb{Q})_{\mathrm{tors}}`$ as PARI's `elltors` gives them, that is `[]`, `[n]` or `[n, m]` with $m \mid n$; each kind restricts it further |
| `rank_lower_bound` | object | no | [Section 4.3](#43-the-rank-lower-bound) |
| `created` | date | yes | the day on which the witness was written |
| `format` | str | yes | the identifier of the witness ([Section 9](#9-versioning)) |

The hypothesis of a witness is recorded in the member `GRH` of the 2-isogeny witness and in the member `hypothesis` of
the Selmer witness. Its value determines the opening of the statement, and it is checked against the method of the
witness ([Section 5](#5-the-2-isogeny-witness), [Section 6](#6-the-selmer-witness)).

### 4.2 The curve

| key | type | constraints |
|---|---|---|
| `curve.ainvs` | list of 5 nums | $`[a_1, a_2, a_3, a_4, a_6]`$, a nonsingular model of $E$, on which the points of `rank_lower_bound` lie; `rankbound` writes the minimal model |
| `curve.minimal_model` | list of 5 nums | the reduced minimal model of `ainvs`, with $`a_1, a_3 \in \{0, 1\}`$ and $`a_2 \in \{-1, 0, 1\}`$, as PARI's `ellminimalmodel` gives it |
| `curve.bad_primes` | list of num+ | the distinct primes dividing $\Delta$, in any order |

A model is nonsingular when $`c_4^3 \ne c_6^2`$. The curve of a valid witness satisfies the following conditions,
which the reference checker verifies in this order.

1. Both models are nonsingular.
2. Each entry of `bad_primes` divides the discriminant of `ainvs`. The reference checker stops the check at the first
   entry that does not.
3. Each entry of `bad_primes` is prime. The reference checker proves this by APRCL.
4. `minimal_model` is the reduced minimal model of `ainvs`.
5. $`\lvert \Delta \rvert = \prod p^{v_p(\Delta)}`$, the product taken over the entries of `bad_primes`, each of which
   divides $\Delta$.

Together, these conditions make `bad_primes` exactly the set of primes dividing $\Delta$.

### 4.3 The rank lower bound

The optional member `rank_lower_bound` takes one of two forms. In the *proved form*, it has exactly the keys `r`,
`points` and `primes`. In the *cited form*, it has exactly the keys `r` and `source`.

| key | type | constraints |
|---|---|---|
| `r` | int | the lower bound $r$ |
| `points` | list of $r$ points | rational points on the model `ainvs` |
| `primes` | list of int+ | distinct odd primes of good reduction for `ainvs`, each less than $2^{64}$; a larger prime exceeds a limit |
| `source` | str | one line of 1 to 200 printable characters, not all of them spaces, naming the source of $r$ |

In the proved form, the points prove that $\mathrm{rank}~E(\mathbb{Q}) \ge r$. Let $`T_a`$ be the cubic $T$ of the
model `ainvs`, which is irreducible exactly when $T$ is. The proved form is valid when every point lies on `ainvs`,
every entry of `primes` is a prime that is at least 3 and prime to the discriminant of `ainvs`, and the first of the
following cases that applies holds.

1. If $r = 1$ and `primes` is empty, then $nP \ne O$ for $1 \le n \le 12$, so that $P$ has infinite order by Mazur's
   theorem.
2. If $`T_a`$ is irreducible, then $`\#E(\mathbb{F}_p) \equiv 2 \pmod 4`$ at each $p$ of `primes`, and the following
   matrix over $`\mathbb{F}_2`$ has rank $r$, or $r = 0$. It has one row for each prime and one column for each point.
   The entry is 0 when $p$ divides a denominator of the point's coordinates or $`(\#E(\mathbb{F}_p)/2)P = O`$ in
   $`E(\mathbb{F}_p)`$, and 1 otherwise. Each row is a homomorphism $`E(\mathbb{Q}) \to \mathbb{F}_2`$ that vanishes on
   $2E(\mathbb{Q})$, and $`E(\mathbb{Q})[2] = 0`$, so the points are independent.
3. Otherwise, the following matrix over $`\mathbb{F}_2`$ has rank $t + r$, or $r = 0$, where $t$ is the number of
   torsion generators that PARI's `elltors` gives on `ainvs`. It has one row for each of these generators and then one
   for each point, and one column for each pair of a prime $p$ of `primes` and a root $\varepsilon \in [0, p)$ of
   $`T_a`$ mod $p$. With $X = 4x(P)$, the entry is 0 if $p$ divides the denominator of $X$. Otherwise, it is 1 exactly
   when the Legendre symbol of $X - \varepsilon$ mod $p$ is $-1$, or, when that symbol is 0, when the Legendre symbol
   of $`T_a'(\varepsilon)`$ is $-1$. These are the Kummer maps of the 2-isogenies mod $p$.

In the cited form, $r$ is the claim of its source, and the witness does not prove it. In both forms, a witness whose
bound proved is less than $r$ is invalid.

### 4.4 The statement

A checker builds the statement from the values it has verified, and `statement` MUST equal it exactly. The statement
is given by the following grammar, in which `bound` is the bound proved, `r` is the lower bound, both written in
canonical decimal form, and `source` is the value of `rank_lower_bound.source`.

```abnf
statement = opening " rank E(Q) <= " bound "." [ending]
opening   = "Unconditionally," / "Assuming the GRH, we have that" / "We have that"
ending    = " As E(Q) has " r " independent rational point" ["s"] [cited]
            ", we therefore have rank E(Q) = " r "."
cited     = " (" source "; not proved in this witness)"
```

The choices in the grammar are fixed as follows.

- The opening is `Unconditionally,` in the 2-isogeny witness. In the Selmer witness, it is
  `Assuming the GRH, we have that` when `hypothesis` is `"GRH"`, and `We have that` when it is `"none"`.
- The ending is present exactly when `rank_lower_bound` is present and the bound proved equals $r$ with $r > 0$. Its
  plural `s` is present exactly when $r > 1$.
- The part `cited` is present exactly when `rank_lower_bound` has the cited form. The equality in the ending then
  rests on the source, as the witness proves only the upper bound.

For example, `Unconditionally, rank E(Q) <= 0.` and `Assuming the GRH, we have that rank E(Q) <= 30. As E(Q) has 30
independent rational points (ICARM; not proved in this witness), we therefore have rank E(Q) = 30.` are statements.

### 4.5 The Cassels–Tate section

Both kinds of witness MAY lower their bound by the rank of the Cassels–Tate pairing on some elements of a 2-Selmer
group, given as binary quartics \[[Fis22](#fis22), Thm. 3.1, Remark 3.3\]
([algorithms.md](algorithms.md#the-2-selmer-bound), step 9). A *Cassels–Tate section* for a curve $C$ is an object
with the keys below. A witness that does not use a section gives `null` in its place.

The *places* of a section are `R` followed by the primes of $`\Sigma_0 \cup \{3, 5, 7\}`$ in increasing order, where
$`\Sigma_0`$ is that of $E$. Let $m$ be the number of places, and let $`I = c_4`$ and $`J = 2c_6`$ be the invariants of
the minimal model of $C$.

| key | type | constraints |
|---|---|---|
| `quartics` | list of lists of 5 nums | the quartics $`g_1, \ldots, g_n`$, where $`[a, b, c, d, e]`$ denotes $`ax^4 + bx^3z + cx^2z^2 + dxz^3 + ez^4`$ |
| `local` | list of $n$ lists of $m$ points | for each $`g_i`$, a local point at each place |
| `pairs` | list of $`n(n - 1)/2`$ objects | one object for each $1 \le i < j \le n$, ordered by $i$ and then by $j$ |
| `pairs[].i`, `pairs[].j` | int+ | $i$ and $j$ |
| `pairs[].sum` | list of 5 rats | a quartic $`g_{ij}`$ |
| `pairs[].m` | list of 3 rats | $`[m_0, m_1, m_2]`$, defining $`\mu = m_0 + m_1\varphi + m_2\varphi^2`$ |
| `pairs[].sum_local` | list of $m$ points | a local point of $`g_{ij}`$ at each place |
| `pairs[].primes` | list of num+ | additional primes, strictly increasing |
| `pairs[].points` | list of $m + p$ points | local points of $`g_i`$ at the places and then at the $p$ additional primes |
| `rank` | int | the rank over $`\mathbb{F}_2`$ of the matrix of the pairing |

A *local point* $`[x, z]`$ of a quartic $g$ at a place $v$ is a point at which $g(x, z)$ is a nonzero square in
$`\mathbb{Q}_v`$, and positive at `R`. For a quartic $g = [a, b, c, d, e]$, let

```math
I(g) = 12ae - 3bd + c^2, \qquad J(g) = 72ace - 27ad^2 - 27b^2e + 9bcd - 2c^3,
```

let $`L = \mathbb{Q}[\varphi]/(\varphi^3 - 3I\varphi + J)`$ and $`z(g) = (4a\varphi + 3b^2 - 8ac)/3 \in L`$, let
$`h = [3b^2 - 8ac,\ 4(bc - 6ad),\ 2(2c^2 - 24ae - 3bd),\ 4(cd - 6be),\ 3d^2 - 8ce]`$, and let $`G_k = (4\varphi g_k + h_k)/3`$
for $k = 1, \ldots, 5$, so that

```math
H_g(x, z) = G_1x^2 + \tfrac{1}{2}G_2\,xz + \left(\tfrac{1}{6}G_3 + \tfrac{2}{9}(I - \varphi^2)\right)z^2 .
```

A section *passes* for $C$ when all of the following hold.

1. Each $`g_i`$ is integral with $`I(g_i) = I`$ and $`J(g_i) = J`$, and `local` gives a local point of it at each place.
2. For each pair, $`g_{ij}`$ has the invariants $I$ and $J$, although it need not be integral. Moreover, `sum_local`
   gives a local point of it at each place, $`\mu^2 = z(g_i)z(g_j)z(g_{ij})`$ in $L$, $\mu$ is invertible in $L$, and
   $`a_j = g_j(1, 0) \ne 0`$.
3. Let $`\gamma_1`$ be the binary quadratic form whose coefficients are those of $`\varphi^2`$ in
   $`z(g_j)z(g_{ij})\mu^{-1}H_{g_i}`$, and let $Q$ be $`\Sigma_0 \cup \{3, 5, 7\}`$ together with the additional
   primes. Each additional prime is a prime that is not a place, the content of $`\gamma_1`$ is nonzero, and every
   prime factor of $`a_j`$ and of the numerator and the denominator of that content lies in $Q$.
4. Each point of `points` is a local point of $`g_i`$ at its place, at which $`\gamma_1(x, z) \ne 0`$.
5. The pairing of $`g_i`$ and $`g_j`$ is the number, mod 2, of places and additional primes $v$ at which the Hilbert
   symbol $`(a_j, \gamma_1(x_v, z_v))_v`$ is $-1$. The symmetric matrix with these entries and a zero diagonal has
   rank `rank`.

The matrix is alternating, so the rank $\rho$ of a section is even.

## 5. The 2-isogeny witness

The 2-isogeny witness proves an unconditional bound for a curve with
$`E(\mathbb{Q})[2] \ne 0`$ by descent via each 2-isogeny, lowered by the isogeny pairings and by Cassels–Tate sections
([algorithms.md](algorithms.md#curves-with-rational-2-torsion)).

### 5.1 Definitions

The rational roots of $T$ are integers. For each such root $e$, let $`T(x + e) = x(x^2 + ax + b)`$, let $`a' = -2a`$
and $`b' = a^2 - 4b`$, and let $`\mathrm{Sel}(a, b)`$ be the Selmer group of the isogeny with kernel $(0, 0)$ on
$`y^2 = x(x^2 + a'x + b')`$.

### 5.2 Members

| key | type | required | constraints |
|---|---|---|---|
| common members | | | [Section 4](#4-members-common-to-both-kinds); `torsion` has at most two invariants |
| `GRH` | str | yes | `"no"` |
| `descent` | list of objects | yes | 1 or 3 entries, one for each rational root $e$ of $T$, by increasing $e$ |
| `descent[].e`, `.a`, `.b` | num | yes | $e$, $a$ and $b$ |
| `descent[].selmer` | list of nums | yes | a basis of $`\mathrm{Sel}(a, b) \subseteq \mathbb{Q}(\Sigma_0, 2)`$, each entry a nonzero integer whose prime factors lie in $`\Sigma_0`$; at most 2 more entries than `bad_primes` |
| `descent[].selmer_isogenous` | list of nums | yes | the same for $`\mathrm{Sel}(a', b')`$ |
| `descent[].s`, `.s_isogenous` | int | yes | the dimensions $s$ and $s'$ |
| `descent[].pairing` | object | yes | [Section 5.3](#53-the-pairing-object) |
| `descent[].cassels_tate` | section or `null` | yes | a Cassels–Tate section for the minimal model of $`E': y^2 = x(x^2 + a'x + b')`$ |
| `descent[].B` | int | yes | $`B_e`$, the bound given by this isogeny |
| `cassels_tate` | section or `null` | yes | a Cassels–Tate section for $E$ |
| `local.w` | sign | yes | the root number $w$ |
| `claims.B`, `claims.S` | int | yes | $B$, the least $`B_e`$, and its parity floor, the bound proved |

### 5.3 The pairing object

| key | type | constraints |
|---|---|---|
| `places` | list of str | `"R"` followed by the primes of $`\Sigma_0 \cup \{3, 5, 7\}`$ in increasing order, in decimal; $m$ entries |
| `conic` | list of lists of 3 nums | for the $i$-th element $\xi$ of `selmer`, a point $`[X_0, Y_0, W_0] \ne 0`$ with $`W_0^2 = \xi X_0^2 + aX_0Y_0 + (b/\xi)Y_0^2`$ |
| `local` | list of lists of $m$ lists of 2 nums | for the $i$-th element $\xi$ and each place $v$, integers $[s, t]$ such that $`q = \xi s^4 + as^2t^2 + (b/\xi)t^4`$ is a nonzero square in $`\mathbb{Q}_v`$, positive at `R` |
| `rank` | int | $`\rho_1`$, the rank of the pairing $`\Theta_1`$ of \[[Fis17](#fis17), Thm. 2.1\] on $`\mathrm{Sel}(a, b)`$ |
| `conic_isogenous`, `local_isogenous`, `rank_isogenous` | as above | the same for `selmer_isogenous`, with $a'$ and $b'$ in place of $a$ and $b$, and $`\rho_1'`$ |

### 5.4 The isogeny pairing

For the $i$-th element $\xi$ with conic point $`P_0`$, let
$`\ell = (2\xi X_0 + aY_0,\ aX_0 + 2(b/\xi)Y_0,\ -2W_0)`$, scaled to a primitive integer vector, so that
$`L(X, Y, W) = \ell_1X + \ell_2Y + \ell_3W`$ is the tangent line to the conic at $`P_0`$. At a place $v$ with local
point $[s, t]$, let $r$ be a square root of $q$, positive at `R`, and let $`c_v \in \mathbb{Q}_v^*/\mathbb{Q}_v^{*2}`$
be the class of $`L(s^2, t^2, r)`$.

- At `R`, the local point fails when $`L(s^2, t^2, r) = 0`$.
- At a prime $p$, $`c_v`$ is instead the class of $`L(s^2, t^2, -r)`$ when $`L(s^2, t^2, r) = 0`$, and the local point
  fails when both values are 0. The reference checker computes $r$ to 100 $p$-adic digits beyond $`v_p(q)`$, and it
  also fails the point when fewer than 1 digit (3 digits at $p = 2$) is known beyond the valuation.

The matrix of $`\Theta_1`$ has as entry $(i, j)$ the number, mod 2, of places $v$ with $`(c_v, \xi_j)_v = -1`$, where
$`c_v`$ are the classes of the $i$-th element. This matrix MUST be alternating, and its rank is $`\rho_1`$.

### 5.5 Validation

The reference checker applies the following steps in order. Each step names, in parentheses, the check that it
reports. A step that fails gives the verdict `rejected`, except where the step specifies `limit`.

1. Read the file and parse it ([Section 3](#3-encoding)). A file over a size or expansion limit gives `limit`, and any
   other failure fails `format`.
2. The value is an object whose `format` is an identifier that the checker reads (`format`).
3. Every member has the type and satisfies the constraints of form of the tables of [Section 4](#4-members-common-to-both-kinds)
   and of this section (`format`). These are the key sets, the types, the nonsingularity of both models, the two forms
   of `rank_lower_bound` with $r$ points, `source`, at most two torsion invariants, 1 or 3 entries in `descent`, each
   `places` as specified, each Selmer basis at most two entries longer than `bad_primes`, a conic point and a local
   list for each Selmer element with a local point for each place, and the counts and orders of each Cassels–Tate
   section. A number of more than 4,000 digits gives `limit`.
4. Each prime of `rank_lower_bound.primes` is less than $2^{64}$ (`limit`).
5. With the option `--curve`, `ainvs` is isomorphic over $\mathbb{Q}$ to the curve given (`curve`).
6. The curve satisfies the conditions of [Section 4.2](#42-the-curve) (`disc_factored`, `bad_primes_prime`,
   `minimal_model`), and `torsion` equals `elltors` of the minimal model (`torsion`).
7. $T$ has a rational root, and the values of `descent[].e` are its rational roots in increasing order
   (`two_torsion`). If this step fails, the checks of step 9 are not made, and they fail.
8. If `cassels_tate` is a section, it passes for $E$, and its rank is $\rho$ (`cassels_tate`).
9. For each entry $i$ of `descent`, numbered from 1, the following hold.
   1. $a$ and $b$ are those of $e$. The checker computes $`\mathrm{Sel}(a, b)`$ and $`\mathrm{Sel}(a', b')`$ from the
      local images $`W_v`$ at $`v \in \Sigma_0 \cup \{\infty\}`$, each verified to be a group. Each given basis has
      the computed dimension, consists of nonzero integers whose prime factors lie in $`\Sigma_0`$, is independent in
      $`\mathbb{Q}(\Sigma_0, 2)`$ and spans the computed group, and `s` and `s_isogenous` are the dimensions
      (`descent_i`).
   2. At each place, $`W_v`$ and $`W'_v`$ are orthogonal complements under the Hilbert symbol, and
      $`b \in \mathrm{Sel}(a, b)`$ and $`b' \in \mathrm{Sel}(a', b')`$ (`local_duality_i`).
   3. Every prime factor of $b$ and of $`a^2 - 4b`$ lies in $`\Sigma_0`$, and the ranks of the pairings computed from
      the given bases, conic points and local points ([Section 5.4](#54-the-isogeny-pairing)) are `rank` and
      `rank_isogenous` (`pairing_i`).
   4. If `cassels_tate` is a section, it passes for the minimal model of $E'$, and its rank is $`\rho'`$
      (`cassels_tate_i`).
   5. $`B_e`$ is as given (`bound_i`), where

      ```math
      B_e = \min(s + s' - 2 - \rho_1 - \rho_1',\ s + s' - 2 - \rho_1 - \rho,\ s + s' - 2 - \rho_1' - \rho'),
      ```

      and a term containing $\rho$ or $`\rho'`$ is omitted when the corresponding section is `null`.
10. If `rank_lower_bound` has the proved form, the conditions of [Section 4.3](#43-the-rank-lower-bound) hold
    (`rank_lower_bound`).
11. `local.w` is the root number given by `ellrootno` (`root_number`).
12. `claims.B` is $`B = \min_e B_e`$, and `claims.S` is its parity floor, which is at least 0 (`claims`).
13. `GRH` is `"no"` (`GRH`).
14. `statement` is the statement of [Section 4.4](#44-the-statement) with the bound proved (`statement`).
15. If `rank_lower_bound` is present, the bound proved is at least $r$ (`bound_ge_r`).

### 5.6 Result

The bound proved is `claims.S`, and it holds unconditionally.

## 6. The Selmer witness

The Selmer witness proves a bound for a curve with $`E(\mathbb{Q})[2] = 0`$ by bounding
$`\dim \mathrm{Sel}_2(E)`$ inside $K(S, 2)$. The class group is controlled under the GRH by the bound of
\[[BDF08](#bdf08)\], or unconditionally by Minkowski's bound ([algorithms.md](algorithms.md#the-2-selmer-bound)).

### 6.1 Members

| key | type | required | constraints |
|---|---|---|---|
| common members | | | [Section 4](#4-members-common-to-both-kinds); `torsion` is `[]` or `[n]` with $n$ odd |
| `hypothesis` | str | yes | `"GRH"` when `field.bound.type` is `"BDF"`, and `"none"` when it is `"minkowski"` |
| `field.poly` | list of 4 nums | yes | $`[c_0, c_1, c_2, c_3]`$, the coefficients of $F$ |
| `field.dK` | num | yes | $`d_K`$, with $`\lvert d_K \rvert \ge 23`$ |
| `field.bound.type` | str | yes | `"BDF"` or `"minkowski"` |
| `field.bound.B` | int+ | yes | $B$, with $B > 1$ |
| `field.bound.ns` | int | yes | $`n_s`$ |
| `weierstrass` | list of 4 nums | yes | the coefficients of $T$ from low to high degree, `[16b6, 8b4, b2, "1"]`; the order `["1", b2, 8b4, 16b6]` is also read. A list is read from high to low degree exactly when its first entry is `"1"` and its last is not. This is unambiguous, since the entry that is $`16b_6`$ in one order is the leading coefficient 1 in the other, and $`16b_6`$ is a multiple of 16 |
| `theta` | list of 3 rats | yes | $`[q_0, q_1, q_2]`$, with $`\theta = q_0 + q_1\alpha + q_2\alpha^2`$ |
| `s_primes` | list of smalls | yes | the primes of $S$, each once |
| `s_dropped` | list of pairs | no | $`[p, c_p]`$ for each bad prime left out of $S$ |
| `s_columns` | list of pairs | yes | labels $[p, r]$ of prime ideals of degree 1 above $S$ ([Section 6.4](#64-labels)) |
| `local.inf` | list of rats | yes | rationals $x$ with $T(x) > 0$ |
| `local.p` | object | yes | members named by primes in num+ form, each of the form `{"points": [rat, ...], "prec": int+}`; `prec` is not used |
| `local.u`, `local.n` | int | no | $u$ and $n$ |
| `characters.real` | list of ints | yes | strictly increasing indices in 0, 1, 2 of real roots of $F(x, 1)$, the roots taken in increasing order |
| `characters.primes` | list of pairs | yes | pairs $[q, c]$ with $0 \le c < q$, each naming the prime of degree 1 $`(q, \alpha - c)`$ |
| `relations` | list of str | yes | the relations $`\gamma_0, \gamma_1, \ldots`$ ([Section 6.3](#63-relation-lines)) |
| `ops` | list of ints | yes | the operations of the first elimination, packed ([Section 6.2](#62-packed-lists)) |
| `pivots` | list of ints | yes | the rows of the first elimination, delta-coded |
| `ops_s` | list of ints | no | the operations of the second elimination, packed; allowed only with `pivots_s` |
| `pivots_s` | list of ints | no | the rows of the second elimination beyond those of `pivots`, delta-coded |
| `elements` | list of lists of ints | yes | for each element, the indices of the relations whose product it is, delta-coded and nonempty |
| `cassels_tate` | section or `null` | no | a Cassels–Tate section for $E$ |
| `claims` | object | yes | [Section 6.7](#67-claims) |

### 6.2 Packed lists

An *operation* is a pair $[d, s]$ of row indices. The member `ops` holds the operations
$`[d_0, s_0], [d_1, s_1], \ldots`$ flattened as $`d_0, s_0, d_1, s_1, \ldots`$, so it MUST have an even number of
values. A *delta-coded* list holds its first entry followed by the difference of each entry from the one before it. The
differences MUST be at least 1, so a delta-coded list encodes a strictly increasing list. The following Python reads
the packed lists of a witness `w`.

```python
def run(ds):
    out, t = [], 0
    for d in ds:
        t += d
        out.append(t)
    return out
ops = [w['ops'][i:i + 2] for i in range(0, len(w['ops']), 2)]
pivots = run(w['pivots'])
if 'pivots_s' in w:
    ops_s = [w['ops_s'][i:i + 2] for i in range(0, len(w['ops_s']), 2)] if 'ops_s' in w else ops
    pivots_s = pivots + run(w['pivots_s'])
elements = [run(e) for e in w['elements']]
```

The member `ops_s` MUST NOT be present without `pivots_s`. When `pivots_s` is present without `ops_s`, the second
elimination uses the operations of `ops`.

### 6.3 Relation lines

A relation line is a string of one of three kinds.

```abnf
relation  = ab-rel / free-rel / gen-rel
ab-rel    = int "," int ":" [hexlist]               ; a - b alpha
free-rel  = "f:" posint                             ; the integer p
gen-rel   = "e:" int "," int "," int "," posint ":" [hexlist]
                                                    ; (c0 + c1 alpha + c2 alpha^2) / d
hexlist   = hexprime *("," hexprime)
hexprime  = (%x31-39 / %x61-66) *(DIGIT / %x61-66)  ; lowercase, without a leading zero
int       = "0" / ["-"] posint
posint    = %x31-39 *DIGIT
```

The decimal integers are $a$ and $b$ (`ab-rel`), $p$ (`free-rel`), and $`c_0, c_1, c_2, d`$ (`gen-rel`). The
hexadecimal integers are $`h_1, h_2, \ldots`$. A line of more than 4,000 characters, or one with an $`h_i`$ of more
than 13,287 bits (4,000 decimal digits), exceeds a limit. Each relation MUST satisfy the conditions of its kind.

| kind | element $\gamma$ | conditions |
|---|---|---|
| `a,b:h1,...` | $a - b\alpha$ | $F(a, b) \ne 0$; $`\lvert F(a, b) \rvert = h_1h_2\cdots`$, with repetitions; each $`h_i`$ is prime, and prime to $a$ or to $b$ |
| `f:p` | $p$ | $p$ is prime |
| `e:c0,c1,c2,d:h1,...` | $`(c_0 + c_1\alpha + c_2\alpha^2)/d`$ | $\gamma \ne 0$; each $`h_i`$ is prime; every prime factor of the numerator or of the denominator of $`N(\gamma)`$ is an $`h_i`$, a factor of $`c_3`$ or a factor of $d$ |

Since $`F(a, b) = c_3N(a - b\alpha)`$, the primes of an `a,b` line include those of $`c_3`$, with their multiplicity
in $F(a, b)$. An `a,b` or `f` line with a prime of $2^{64}$ or more is valid when it satisfies the conditions of the
`e:` line of the same element, and the reference checker checks such a line in that way. Every relation is checked,
whether or not an element uses it.

The *vector* of $\gamma$ is the set of prime ideals $\mathfrak{P}$ of $K$ with $`v_{\mathfrak{P}}(\gamma)`$ odd. Since
the ring of $F$ is $`\mathcal{O}_K`$, the prime ideals above $p$ correspond, by the Dedekind–Kummer theorem, to the
irreducible factors of $F$ mod $p$, and the primes of degree 1 correspond to the points of
$`\mathbb{P}^1(\mathbb{F}_p)`$.

- For `a,b`, $`\gcd(a, b) = 1`$. The valuation $`v_{\mathfrak{P}}(a - b\alpha)`$ is $`v_p(F(a, b))`$ at the prime of
  degree 1 at the point $(a : b)$ mod $p$, less $`v_p(c_3)`$ at the prime of degree 1 at $(1 : 0)$ when
  $`p \mid c_3`$, and 0 at every other prime.
- For `f`, the vector is the set of primes $\mathfrak{P} \mid p$ whose exponent in $(p)$, which is the multiplicity of
  their factor of $F$ mod $p$, is odd.
- For `e:`, the valuations are computed in $K$. They can be nonzero only at the primes dividing $`N(\gamma)`$, $`c_3`$
  or $d$.

### 6.4 Labels

A *label* $[p, r]$, with $p$ prime and $0 \le r \le p$, names a prime ideal of degree 1 above $p$.

- For $r < p$, it is REQUIRED that $F(r, 1) \equiv 0 \pmod p$, and the label names the prime $\mathfrak{P}$ of degree 1
  with $`v_{\mathfrak{P}}((r - \alpha)\mathfrak{J}) > 0`$, the prime at the point $(r : 1)$.
- For $r = p$, it is REQUIRED that $`p \mid c_3`$, and the label names the prime of degree 1 with
  $`v_{\mathfrak{P}}(\mathfrak{J}) > 0`$, the prime at the point $(1 : 0)$.

Exactly one prime of degree 1 MUST match a label.

### 6.5 The eliminations

An operation $[d, s]$ replaces row $d$ by the sum over $`\mathbb{F}_2`$ of rows $d$ and $s$, and when $d = s$, it sets
row $d$ to 0. The operations are applied in order, and rows are numbered from 0. Each row is a vector, that is, a set
of prime ideals.

- *The first elimination.* The rows are the vectors of the relations, in order. Every index in `ops` and `pivots` MUST
  be less than the number of relations. Let $M$ be the matrix of the rows listed in `pivots`, after the operations of
  `ops`, and let $`M_L`$ be its columns at the large primes. Then $`\dim V_0 = \mathrm{rank}~M - \mathrm{rank}~M_L`$ and
  $`G = n_s - \dim V_0`$.
- *The second elimination.* The rows are the vectors of the relations as given, before the operations of `ops`,
  followed by one row for each label of `s_columns`, in order, containing that prime alone. Every index in `ops_s` and
  `pivots_s` MUST be less than the number of relations plus the number of labels. With $`M'`$ the matrix of the rows
  listed in `pivots_s` after the operations of `ops_s`, $`\dim V_0' = \mathrm{rank}~M' - \mathrm{rank}~M'_L`$ and
  $`k = n_s - \dim V_0'`$. Without `pivots_s`, $k = G$.

A row index MAY occur more than once in `pivots` or `pivots_s`, since the ranks do not depend on repetitions.

### 6.6 Elements and local classes

Element $i$ is $`x_i = \prod_{j \in J_i} \gamma_j`$, where $`J_i`$ is the $i$-th list of `elements`. Its vector, the
sum of the vectors of its relations, MUST contain only primes above $S$. The number of elements is $v$.

The checker computes every class below itself, and a witness does not store any. The class of an element is the sum of
the classes of its relations. Every class map is linear, so any bases of the spaces below give the same ranks.

- *Real places.* The real embeddings send $\alpha$ to the real roots of $F(x, 1)$, in increasing order. The class of
  $\gamma$ at $\infty$ is its vector of signs at all of them. The class of a rational $x$ of `local.inf` is that of
  $x - \theta$, with $\theta$ evaluated by `theta` at each root.
- *Finite places.* For $p \in S$, the class of $\gamma$ at $p$ is its image in
  $`\prod_{\mathfrak{P} \mid p} K_{\mathfrak{P}}^*/K_{\mathfrak{P}}^{*2}`$, and the class of a rational $x$ of
  `local.p[p]` is the image of $x - \theta$.
- *The norm.* The class of $\gamma$ in $`\mathbb{Q}(S, 2)`$ consists of the sign of $`N(\gamma)`$ and its valuations
  mod 2 at the primes of $S$, where $`N(a - b\alpha) = F(a, b)/c_3`$ and $`N(p) = p^3`$.
- *Characters.* A real character $k$ of `characters.real` is the sign of $\gamma$ at the $k$-th real embedding. A
  character $[q, c]$ of `characters.primes` is the Legendre symbol mod $q$ of the image of $\gamma$ under
  $\alpha \mapsto c$, that is, of $a - bc$, of $p$, or of $`(c_0 + c_1c + c_2c^2)d`$.

The characters MUST satisfy the following.

- Each $q$ of `characters.primes` is prime, lies outside $S$, is prime to $`c_3`$, and satisfies
  $F(c, 1) \equiv 0 \pmod q$.
- $q$ divides neither the numerator nor the denominator of the norm of any relation that an element uses, nor the $d$
  of any `e:` relation that an element uses, and the Legendre symbol is nonzero.
- Each index of `characters.real` is less than $`r_1`$.

A prime $q$ of $2^{64}$ or more exceeds a limit.

For $p \in S$, let $`n_p`$ be the number of roots of $T$ in $`\mathbb{Q}_p`$, which is 0, 1 or 3. It is counted both as
the number of primes of $K$ above $p$ with $e = f = 1$ and as the number of $p$-adic roots of $T$, and the two counts
MUST agree. Let $`d_p = \log_2(n_p + 1) + [p = 2]`$. Let $`n_\infty`$ be the number of real roots of $T$, which MUST
equal the number of real roots of $F(x, 1)$, and let $`d_\infty = \log_2(n_\infty + 1) - 1`$.

The local points MUST satisfy the following.

- For every point $x$ of `local.p[p]`, $T(x)$ is a nonzero square in $`\mathbb{Q}_p`$, and for every point $x$ of
  `local.inf`, $T(x) > 0$.
- When $v > 0$, the members of `local.p` are exactly the primes of $S$. When $v = 0$, they MAY be any primes of $S$.
- When $v > 0$, the classes of the points at each place $`p \in S \cup \{\infty\}`$ span a space $`\mathrm{im}_p`$ of
  dimension exactly $`d_p`$.

The dimensions used by the claims are then determined as follows.

- The matrix of the characters of the elements MUST have rank $v$, and $v \le U$ MUST hold.
- $`\dim(\mathrm{Sel}_2 \cap V)`$ is $v$ less the rank of the map that sends $`x_i`$ to its classes modulo
  $`\mathrm{im}_p`$ for $`p \in S \cup \{\infty\}`$, together with its norm class.
- $`\dim(V \cap \ker N)`$ is $v$ less the rank of the norm classes alone.

### 6.7 Claims

The member `claims` has the following keys, and each MUST equal the value that the checker computes.

| key | type | value |
|---|---|---|
| `G` | int | $`n_s - \dim V_0`$ |
| `dimV` | int | $`\dim V_0`$ |
| `k` | int | $`n_s - \dim V_0'`$, or $G$ without a second elimination |
| `U` | int | $`r_1 + r_2 + \#S_K + k`$ |
| `v` | int | the number of elements |
| `dim_sel_cap_V` | int | $`\dim(\mathrm{Sel}_2 \cap V)`$, or 0 without elements |
| `dim_V_cap_ker_N` | int | $`\dim(V \cap \ker N)`$, or 0 without elements |
| `S_norm` | int | defined below |
| `S_bk` | int | the parity floor of $G + u + n$ |
| `S` | int | $`\min(S_{\mathrm{norm}}, S_{\mathrm{bk}})`$ |
| `w` | sign | the root number, as `ellrootno` gives it |
| `u`, `n` | int, optional | $u = 2$ if $\Delta > 0$, and $u = 1$ otherwise; $n$ is the number of bad primes of multiplicative reduction with $`v_p(\Delta)`$ even, plus, for each bad prime of additive reduction, the number of primes of $K$ above it less 1 |
| `S_ctp` | int, optional | present exactly when `cassels_tate` is a section; the value of `S` less the rank of the section, which MUST be at least 0 |

Let $`\sigma = U - 1 - \#S - \dim(V \cap \ker N)`$, where $`\#S`$ is the length of `s_primes`
([algorithms.md](algorithms.md#the-2-selmer-bound), step 6). A witness with $\sigma < 0$ is invalid.

- If $\sigma = 0$, then $`S_{\mathrm{norm}} = \dim(\mathrm{Sel}_2 \cap V)`$, which MUST have the parity of $w$.
- If $\sigma > 0$, then $`S_{\mathrm{norm}}`$ is the parity floor of $`\dim(\mathrm{Sel}_2 \cap V) + \sigma`$.

Each of `local.u`, `local.n`, `claims.u` and `claims.n` that is present MUST equal $u$ or $n$ accordingly.

### 6.8 Validation

The reference checker applies the following steps in order. Each step names, in parentheses, the check that it
reports. A step that fails gives the verdict `rejected`, except where the step specifies `limit`. A failure that
PARI/GP raises as an error, such as a label that does not name a prime, or an invalid character, is reported as the check
`rejected` with its message. After a failure in steps 7 to 23, the checker continues to the end of step 23 and then
stops. After a failure in step 9, 13 or 14, it stops at once.

1. Read and parse the file, and identify it, as in steps 1 and 2 of [Section 5.5](#55-validation).
2. Read the packed lists ([Section 6.2](#62-packed-lists)). `ops` and `ops_s` have even length, every difference after
   the first entry of a delta-coded list is at least 1, and `ops_s` is present only with `pivots_s` (`format`).
3. Every member has the type given in [Section 6.1](#61-members), with the exact key sets (`format`). A number of more
   than 4,000 digits gives `limit`.
4. The constraints of form hold (`format`). These are $`\lvert d_K \rvert \ge 23`$; the nonsingularity of both
   models; the two forms of `rank_lower_bound`; `torsion` being `[]` or `[n]` with $n$ odd; the presence of `S_ctp`
   exactly with a Cassels–Tate section; the two allowed values of `hypothesis` and of `field.bound.type`; nonempty
   elements; `characters.real` strictly increasing with entries at most 2; $c < q$ in `characters.primes` and
   $r \le p$ in `s_columns`; the counts and orders of the Cassels–Tate section; and the grammar of each relation line.
   A line of more than 4,000 characters, or with a prime of more than 13,287 bits, gives `limit`.
5. The limits of [Section 8](#8-resource-limits) on $B$, on $`c_3`$, on `rank_lower_bound.primes` and on
   `characters.primes` are met (`limit`).
6. With the option `--curve`, `ainvs` is isomorphic over $\mathbb{Q}$ to the curve given (`curve`).
7. `s_primes` has distinct entries. Without `s_dropped`, it is $`\Sigma_0`$. With `s_dropped`, the entries of
   `s_primes` and the primes of `s_dropped` are distinct, the two lists are disjoint, `s_primes` contains 2, and
   together they make up $`\Sigma_0`$ (`s_primes`).
8. Each label of `s_columns` lies above a prime of $S$ (`s_columns`), and the members of `local.p` are as
   [Section 6.6](#66-elements-and-local-classes) requires (`local_primes`).
9. Every index in `elements` is less than the number of relations (`elements_in_range`).
10. The curve satisfies the conditions of [Section 4.2](#42-the-curve) (`disc_factored`, `bad_primes_prime`,
    `minimal_model`).
11. Each $`[p, c_p]`$ of `s_dropped` has $p$ odd and bad, and $`c_p`$ odd and equal to the Tamagawa number at $p$ of
    the minimal model (`s_dropped`).
12. $T$ is irreducible (`E2_trivial`), and `weierstrass` is $T$ (`weierstrass`).
13. The maximal order of $`\mathbb{Q}[x]/(T)`$ is certified by `nfcertify`, and its discriminant is `dK`
    (`maximal_order`).
14. $F(x, 1)$ has degree 3, $`\mathrm{disc}~F = d_K`$, and $F$ is primitive (`index_form`). Then $F(x, 1)$ is
    irreducible, $`\lvert c_3 \rvert`$ is factored into proven primes, and the maximal order of
    $`\mathbb{Q}[x]/(F(x, 1))`$ is certified.
15. The fields $`\mathbb{Q}[x]/(F(x, 1))`$ and $`\mathbb{Q}[x]/(T)`$ are isomorphic (`same_field`), and
    $T(\theta) = 0$ in $K$ exactly (`theta`).
16. `claims.w` is the root number (`root_number`).
17. For `"BDF"`, $B > 1$ and the inequality (10) of \[[BDF08](#bdf08), Cor. 2.2\] holds with its parameter $T = B$,
    proved in exact rational interval arithmetic ([algorithms.md](algorithms.md#the-grh)). For `"minkowski"`, $B > 1$
    and $`B^2 > (4/\pi)^{2r_2}(4/81)\lvert d_K \rvert`$. The reference checker proves the latter with $4/C$ in place of
    $4/\pi$, where $C$ is $\pi$ truncated to 40 decimal places (`bound`).
18. `ns` is $`n_s`$ (`ns`).
19. `torsion` equals `elltors` of `ainvs` (`torsion`).
20. If `rank_lower_bound` has the proved form, the conditions of [Section 4.3](#43-the-rank-lower-bound) hold
    (`rank_lower_bound`).
21. Each label of `s_columns` names exactly one prime ([Section 6.4](#64-labels)).
22. For each $p \in S$, the two counts of $`n_p`$ agree (`roots_p`), and the points of `local.p[p]` are as required
    (`points_p`). The count of real roots agrees (`roots_inf`), and the points of `local.inf` are as required
    (`points_inf`). The characters are as required, and each relation used by an element is nonzero and meets the
    conditions on the characters.
23. If `cassels_tate` is a section, it passes for $E$ ([Section 4.5](#45-the-casselstate-section)) (`cassels_tate`).
24. Every relation line meets the conditions of its kind, and its vector is computed (`relations_checked`).
25. The vector of each element contains only primes above $S$ (`elements_in_KS2`).
26. The row indices of `ops`, `pivots`, `ops_s` and `pivots_s` are in range (`ops_in_range`).
27. The checker computes $`\dim V_0`$, $`\dim V_0'`$, $G$, $k$ and $U$. The character matrix has rank $v$
    (`characters`), and $v \le U$ (`v_le_U`).
28. When $v > 0$, the classes of the points at each place $p$ span a space of dimension $`d_p`$ (`image_p`,
    `image_inf`).
29. $\sigma \ge 0$ (`norm_kernel`), and when $\sigma = 0$, $`\dim(\mathrm{Sel}_2 \cap V)`$ has the parity of $w$
    (`parity`).
30. Each of `u` and `n` that is given equals $u$ or $n$ (`claim_u`, `claim_n`).
31. Every claim of [Section 6.7](#67-claims) equals the value computed (`claims`).
32. `hypothesis` matches `field.bound.type` (`hypothesis`).
33. With a Cassels–Tate section of rank $\rho$, $`S - \rho \ge 0`$, and `claims.S_ctp` is $S - \rho$ (`S_ctp`).
34. `statement` is the statement of [Section 4.4](#44-the-statement) with the bound proved (`statement`).
35. If `rank_lower_bound` is present, the bound proved is at least $r$ (`bound_ge_r`).

### 6.9 Result

The bound proved is `claims.S_ctp` when the witness has a Cassels–Tate section, and `claims.S` otherwise. When
`hypothesis` is `"GRH"`, the bound proved holds under the GRH for the Dedekind zeta functions of the unramified
quadratic extensions of $K$ ([algorithms.md](algorithms.md#the-grh)). When it is `"none"`, it holds unconditionally.

## 7. Verdicts

A checker gives each witness one of four verdicts.

| verdict | meaning | consequence |
|---|---|---|
| `accepted` | Every check that applies to the witness passed. | $`\mathrm{rank}~E(\mathbb{Q})`$ is at most the bound proved, under the hypothesis that the statement names, provided that the trusted base ([Section 10.2](#102-trusted-base)) is correct. When `r_proved` is true in the verdict, that is, when `rank_lower_bound` has the proved form or $r = 0$, $`\mathrm{rank}~E(\mathbb{Q}) \ge r`$ as well, and the rank is $r$ when the bound proved is $r$. A cited $r$ is the claim of its source, which the verdict does not prove. |
| `rejected` | A check failed, the file is not a witness with a known identifier, or the witness is for a curve other than the one given with `--curve`. | The witness does not prove its statement. The verdict does not imply anything about the curve. |
| `limit` | The witness exceeds a resource limit and was not checked. | The verdict does not decide anything. |
| `error` | The checker could not run, for example without PARI/GP 2.17 or later, or with a program `check` that does not print the sha256 of `check.c`. | The verdict does not decide anything. |

The reference checker fails closed. It accepts a witness only when every check passed and the checks `claims` and
`statement` were among them. A check that it expected and that PARI/GP did not report counts as failed. Anything it
does not understand, from an unknown identifier to an unknown key or a malformed number, is rejected, and an
unexpected failure of its own programs gives `error`, never `accepted`.

The command `rankbound check` exits with status 0 when every witness is accepted. Otherwise, it exits with status 1
if a witness was rejected, else with status 4 if a witness gave `error`, and else with status 3. Status 2 indicates a
usage error, such as a file that cannot be opened. With `--json`, the command prints one JSON object per witness,
containing the verdict, the reason, both hashes, the checker hash, the version of PARI/GP, the bound proved and every
check made. Its key `deploy` is the first word of a file `VERSION` at the top of the tree that holds the checker, two
folders above `rankbound/check/`, and `-` when that file is absent or empty. It names a deployed copy of the checker,
and it does not affect the verdict.

## 8. Resource limits

The reference checker has the following limits. Limits without an option are fixed. A witness that exceeds a limit
receives the verdict `limit`.

| limit | default | option |
|---|---|---|
| size of the file | unlimited | `--max-mb M`, at most $M \cdot 10^6$ bytes |
| size of the JSON text | 4,000 MB | `--max-mb M` |
| expansion of a gzip file | JSON text larger than 100 MB and more than 50 times the size of the file | |
| time | each PARI/GP process and `check rel` at most 24 hours; `check rank` unlimited | `--max-seconds S`, for the whole check |
| number | 4,000 digits, as a JSON integer or as a string | |
| relation line | 4,000 characters, and primes of at most 13,287 bits | |
| $B$ with `"BDF"` | $`B \le 12 \log^2 \lvert d_K \rvert`$ (Bach's bound) | |
| $B$ with `"minkowski"` | $`B \le 2(4/\pi)(2/9)\sqrt{\lvert d_K \rvert} + 100`$ | |
| $`c_3`$, which is factored | at most $\max(60, \lfloor D/4 \rfloor + 10)$ digits, where $D$ is the number of digits of $`d_K`$ | |
| `rank_lower_bound.primes`, `characters.primes` | below $2^{64}$ | |
| `check rel` | numbers of at most 4,096 32-bit limbs, and at most 65,536 primes and 4,096 prime ideals per relation | |
| linear algebra over $`\mathbb{F}_2`$ | 85% of the free memory (on Linux, the least of `MemAvailable` and the free memory of each memory cgroup; elsewhere, half the physical memory), and, when done in blocks, 90% of the free disk space of its temporary folder | `CHECK_RANK_MEM_MB`, `CHECK_RANK_TMP_MB`, `CHECK_RANK_TMPDIR` |
| memory of PARI/GP | 8 GB per process, and 4 GB for the processes that check relations | |
| computability of the limits | a witness whose limits cannot be computed from its numbers exceeds a limit | |

The limits on $B$ and $`c_3`$ are tested before any work that they bound, and the size limits are tested before the
file is parsed. A prime of $2^{64}$ or more in a relation does not exceed a limit, since that relation is checked in
PARI/GP ([Section 6.3](#63-relation-lines)).

## 9. Versioning

The member `format` holds the *identifier* of the witness, of the form `rankbound-METHOD-witness-N`. `METHOD` is
`2descent` for the 2-isogeny witness and `selmer` for the Selmer witness. `N` is a positive decimal integer, the
version of the layout, which is incremented with each change of the layout of its method. The identifiers are part of
every published witness, and they never change. This specification covers the following identifiers.

| identifier | specification |
|---|---|
| `rankbound-2descent-witness-1` | [Section 5](#5-the-2-isogeny-witness) |
| `rankbound-selmer-witness-6` | [Section 6](#6-the-selmer-witness) |
| `rankbound-selmer-witness-4` | [Appendix A](#appendix-a-the-selmer-witness-with-unpacked-lists) |

A reader MUST reject a witness whose identifier it does not know, and MUST NOT read a witness of one identifier by the
rules of another. A new version is introduced as follows.

1. Any change to the keys of a layout, to the encoding of a value, or to the meaning of a value or a claim requires a
   new identifier, whose `N` is one more than the latest of its method. Adding an optional key is such a change, since
   readers reject unknown keys.
2. The new version is specified in this document before any writer produces it, and the checker that reads it is
   released with it, under a new checker hash.
3. The checker reads every identifier of the table above with its meaning unchanged, so that a witness of the
   database keeps its verdict.
4. A writer SHOULD produce the latest version of its method.

## 10. Security considerations

### 10.1 Untrusted input

A witness is untrusted input, and the reference checker bounds what a witness can cause.

- *Code injection.* The checker writes GP programs from the values of a witness. Every value that reaches GP is a JSON
  integer, a string that matches the grammar of num, num+, rat or small, or a relation line rebuilt from the integers
  that its grammar matched. Strings of type str and name, such as `statement`, `source` and `name`, are compared in
  Python and never reach GP. A witness therefore cannot run GP code.
- *Parsing.* Duplicate keys and the values `NaN` and `Infinity` are rejected. Integers of more than 4,000 digits are
  refused before conversion, whose cost is quadratic in their length. Excessively deep nesting is rejected.
- *Compression bombs.* Decompression stops at the limit on the size of the JSON text and at the limit on expansion
  ([Section 8](#8-resource-limits)).
- *Unbounded work.* The bound $B$ determines the primes to enumerate, and the coefficient $`c_3`$ is factored, so both
  are limited before any work. A wrong $`d_K`$ or $F$ stops the check at step 13 or 14 of
  [Section 6.8](#68-validation), before the work that these values would bound. The option `--max-seconds` bounds the
  whole check, and the linear algebra is sized against the available memory and disk before it starts.
- *Primality.* The C program proves the primality of the primes below $2^{64}$ in relations, and larger primes are
  proved by the APRCL test of PARI/GP. In a Cassels–Tate section, the additional primes pass a BPSW test before the
  points are checked, and APRCL after.
- *The C program.* `check` reads only canonical decimal integers and fixed binary layouts, checks every index and
  length it reads, and exits with a distinct status on malformed input, on a failed check and on a limit. Its temporary
  file is unlinked at creation, and each record read back is checked against its bounds.

### 10.2 Trusted base

An `accepted` verdict relies on the following components, and does not rely on the prover. The checker is the folder
`rankbound/check/`, and its hash covers its four files exactly. The command `rankbound check` enters through
`rankbound/__init__.py` and `rankbound/__main__.py`, outside the hash. The first loads the prover's modules only when
one of its names is used, and the second runs the checker for `check` before it imports the prover's command line, so
that a check does not run prover code.

- PARI/GP 2.17 or later, in particular the following functions.
  - For the field: `nfinit`, `nfcertify`, `nfisisom`, `nfroots`, `idealprimedec`, `idealval`, `idealhnf`, `idealpow`,
    `idealstar`, `ideallog`, `nfmodprinit`, `nfmodpr`, `nfeltval`, `nfeltnorm`, `nfeltmul`, `nfeltpow` and
    `nfalgtobasis`.
  - For the curve: `ellinit`, `ellminimalmodel`, `elltors`, `ellrootno`, `elllocalred`, `ellcard`, `ellisoncurve` and
    `ellmul`.
  - For primes: `isprime` (APRCL), `ispseudoprime`, `factor`, `forprime`, `nextprime`, `addprimes` and `removeprimes`.
  - For polynomials: `polisirreducible`, `poldisc`, `polresultant`, `polrootsmod`, `polrootspadic`, `polrootsreal` and
    `polsturm`.
  - In general: `kronecker`, `hilbert`, `valuation`, `matrank`, `matker`, the $p$-adic `sqrt`, and exact rational
    arithmetic.

  The results of `nfinit`, `factor` and `polrootsreal` are confirmed by other functions of this list. The checker does
  not call `bnfinit`, `bnfcertify`, `bnfsunit`, `ellrank` or `ellsaturation`.
- The C program `check`, compiled from `check.c`, which checks the relations of kinds `a,b` and `f` in exact integer
  arithmetic and computes the ranks over $`\mathbb{F}_2`$. It proves the primality of its primes, all below $2^{64}$,
  by the Miller–Rabin test to the 12 bases 2, 3, …, 37, which is a proof below $`3.18 \cdot 10^{23}`$
  \[[SW17](#sw17)\].
- The C compiler that built `check`, and the C library, in particular `getline` and `qsort`. The program prints the
  sha256 of the source it was compiled from, which the build embeds, and the checker gives `error` when this differs
  from that of `check.c`. This detects a stale program, but it does not prove that the program was compiled from
  `check.c`.
- Python 3.9 or later, with its standard library, in particular `json`, which parses the witness.

## 11. Examples

This section is informative. The two witnesses below are complete, and each was accepted by `rankbound check` with the
checker `b8d6db86468ca9d4` and PARI/GP 2.17.4, as copied from this page.

### 11.1 A 2-isogeny witness

The first example is the witness of $`E: y^2 = x^3 - x`$ (32a2), built from `tests/data/corpus.json`. Here
$`T = x^3 - 16x`$ has the roots $-4$, 0 and 4, and each isogeny gives $`B_e = 0`$, so the rank is 0.

```json
{
 "name": "0_0_0_-1_0",
 "curve": {"ainvs": ["0", "0", "0", "-1", "0"], "minimal_model": ["0", "0", "0", "-1", "0"], "bad_primes": ["2"]},
 "statement": "Unconditionally, rank E(Q) <= 0.",
 "torsion": [2, 2],
 "GRH": "no",
 "descent": [
  {"e": "-4", "a": "-12", "b": "32", "selmer": ["2"], "selmer_isogenous": ["-1"], "s": 1, "s_isogenous": 1,
   "pairing": {"places": ["R", "2", "3", "5", "7"],
               "conic": [["4", "1", "0"]],
               "local": [[["0", "1"], ["0", "1"], ["0", "1"], ["0", "1"], ["0", "1"]]], "rank": 0,
               "conic_isogenous": [["-4", "-1", "8"]],
               "local_isogenous": [[["1", "1"], ["2", "1"], ["1", "1"], ["0", "1"], ["2", "1"]]], "rank_isogenous": 0},
   "cassels_tate": null, "B": 0},
  {"e": "0", "a": "0", "b": "-16", "selmer": ["-1"], "selmer_isogenous": ["2"], "s": 1, "s_isogenous": 1,
   "pairing": {"places": ["R", "2", "3", "5", "7"],
               "conic": [["0", "-1", "4"]],
               "local": [[["0", "1"], ["0", "1"], ["0", "1"], ["625", "1"], ["2401", "1"]]], "rank": 0,
               "conic_isogenous": [["4", "-1", "8"]],
               "local_isogenous": [[["0", "1"], ["2", "1"], ["1", "1"], ["1", "1"], ["0", "1"]]], "rank_isogenous": 0},
   "cassels_tate": null, "B": 0},
  {"e": "4", "a": "12", "b": "32", "selmer": ["-1", "2"], "selmer_isogenous": [], "s": 2, "s_isogenous": 0,
   "pairing": {"places": ["R", "2", "3", "5", "7"],
               "conic": [["-6", "-1", "2"], ["-2", "1", "0"]],
               "local": [[["5", "2"], ["82", "1"], ["0", "1"], ["1", "1"], ["3", "1"]],
                         [["0", "1"], ["0", "1"], ["0", "1"], ["0", "1"], ["0", "1"]]], "rank": 0,
               "conic_isogenous": [], "local_isogenous": [], "rank_isogenous": 0},
   "cassels_tate": null, "B": 0}
 ],
 "cassels_tate": null,
 "local": {"w": 1},
 "claims": {"B": 0, "S": 0},
 "created": "2026-11-16",
 "format": "rankbound-2descent-witness-1"
}
```

### 11.2 A Selmer witness

The second example is the witness of $`E: y^2 + y = x^3 - x`$ (37a1). It is `tests/data/37a1.witness.json`, a
Selmer witness with unpacked lists, rewritten as a Selmer witness, with the claims `dim_V_cap_ker_N` and `S_norm`
added and the lists packed by the prover's writer. The field has $`d_K = 148`$, $B = 9$
and $`n_s = 2`$. The eliminations give $`\dim V_0 = 2`$, so $G = k = 0$ and $U = 3 + 0 + 1 + 0 = 4$. The four elements
give $`\dim(\mathrm{Sel}_2 \cap V) = 1`$ and $`\dim(V \cap \ker N) = 2`$, so $\sigma = 4 - 1 - 1 - 2 = 0$ and
$`S_{\mathrm{norm}} = 1`$, which has the parity of $w = -1$. With $u = 2$ and $n = 0$, $`S_{\mathrm{bk}}`$ is the parity
floor of 2, which is 1. The point $(0, 0)$ proves that the rank is 1.

```json
{
 "name": "0_0_1_-1_0",
 "curve": {"ainvs": ["0", "0", "1", "-1", "0"], "minimal_model": ["0", "0", "1", "-1", "0"], "bad_primes": ["37"]},
 "statement": "Assuming the GRH, we have that rank E(Q) <= 1. As E(Q) has 1 independent rational point, we therefore have rank E(Q) = 1.",
 "torsion": [],
 "hypothesis": "GRH",
 "rank_lower_bound": {"r": 1, "points": [["0", "0"]], "primes": [17]},
 "field": {"poly": ["-1", "-3", "1", "1"], "dK": "148", "bound": {"type": "BDF", "B": 9, "ns": 2}},
 "weierstrass": ["16", "-16", "0", "1"],
 "theta": ["-4", "2", "2"],
 "s_primes": ["2"],
 "s_columns": [[2, 1]],
 "s_dropped": [[37, 1]],
 "local": {"u": 2, "n": 0, "inf": ["-135039/80614"], "p": {"2": {"points": ["0"], "prec": 7}}},
 "characters": {"real": [0, 1, 2], "primes": [[277, 196]]},
 "claims": {"G": 0, "dimV": 2, "k": 0, "U": 4, "v": 4, "dim_sel_cap_V": 1, "dim_V_cap_ker_N": 2, "S_norm": 1,
            "S_bk": 1, "S": 1, "w": -1},
 "created": "2026-11-16",
 "relations": ["f:3", "f:5", "f:7", "f:2", "-1,1:2", "0,1:", "1,1:2", "-2,1:", "2,1:5", "-1,2:5", "1,2:11",
               "-3,1:2,5", "3,1:2,d", "-3,2:13", "3,2:", "-2,3:1f", "-1,3:2", "1,3:2,5,5", "-4,1:25", "-4,3:5,d",
               "4,3:17", "-1,4:d", "3,4:5,1d", "-5,2:17", "-5,3:2,1d", "5,3:2,13", "-2,5:25", "-1,5:2,17",
               "7,1:2,5,25", "-7,3:2,11", "-7,4:5,5,5", "7,5:2,1f", "7,6:5,43", "-6,7:5,5,17", "-3,7:2,43",
               "-2,7:1d", "-1,7:2,5,13", "-8,1:5,5,11", "9,2:5,5,1f", "-9,4:25", "9,7:2,5,25"],
 "ops": [],
 "pivots": [3, 5, 2, 2, 1, 2, 3, 2, 2, 4, 6],
 "pivots_s": [],
 "elements": [[3], [4], [5], [3, 5, 3]],
 "cassels_tate": null,
 "format": "rankbound-selmer-witness-6"
}
```

Here `pivots` encodes the rows 3, 8, 10, 12, 13, 15, 18, 20, 22, 26 and 32, and the fourth element is
$`\gamma_3\gamma_8\gamma_{11} = 2 \cdot (2 - \alpha)(-3 - \alpha)`$. The empty `pivots_s` gives a second elimination
with the rows of the first, so $k = G$. The witnesses `tests/data/n113.witness.json` and
`tests/data/571a1.witness.json` contain Cassels–Tate sections.

## 12. References

### 12.1 Normative references

- <a id="bdf08"></a>\[BDF08\] K. Belabas, F. Diaz y Diaz, E. Friedman, *Small generators of the ideal class group*,
  Math. Comp. 77 (2008), 1185–1197.
- <a id="fips180"></a>\[FIPS 180-4\] NIST, *Secure Hash Standard (SHS)*, FIPS PUB 180-4, 2015.
- <a id="rfc1952"></a>\[RFC 1952\] P. Deutsch, *GZIP file format specification version 4.3*, 1996.
- <a id="rfc2119"></a>\[RFC 2119\] S. Bradner, *Key words for use in RFCs to Indicate Requirement Levels*, BCP 14,
  1997.
- <a id="rfc5234"></a>\[RFC 5234\] D. Crocker, P. Overell, *Augmented BNF for Syntax Specifications: ABNF*, STD 68,
  2008.
- <a id="rfc7405"></a>\[RFC 7405\] P. Kyzivat, *Case-Sensitive String Support in ABNF*, 2014.
- <a id="rfc7493"></a>\[RFC 7493\] T. Bray, *The I-JSON Message Format*, 2015.
- <a id="rfc8174"></a>\[RFC 8174\] B. Leiba, *Ambiguity of Uppercase vs Lowercase in RFC 2119 Key Words*, BCP 14,
  2017.
- <a id="rfc8259"></a>\[RFC 8259\] T. Bray, *The JavaScript Object Notation (JSON) Data Interchange Format*, STD 90,
  2017.

### 12.2 Informative references

- <a id="fis17"></a>\[Fis17\] T. Fisher, *Higher descents on an elliptic curve with a rational 2-torsion point*,
  Math. Comp. 86 (2017), 2493–2518.
- <a id="fis22"></a>\[Fis22\] T. Fisher, *On binary quartics and the Cassels–Tate pairing*, Res. Number Theory 8
  (2022).
- <a id="sw17"></a>\[SW17\] J. Sorenson, J. Webster, *Strong pseudoprimes to twelve prime bases*, Math. Comp. 86
  (2017), 985–1003.

The mathematical references are listed in [algorithms.md](algorithms.md#references).

## Appendix A. The Selmer witness with unpacked lists

The prover writes this variant in place of the Selmer witness when the packed lists cannot keep their meaning, that
is, for an operation that is not a pair, for rows of `pivots_s` that do not contain those of `pivots`, or for an
element that repeats a relation. It differs from the Selmer witness in three ways.

1. The claims `dim_V_cap_ker_N` and `S_norm` are absent, and the check `norm_kernel` and the parity check that
   accompanies it are not made.
2. The bound is computed differently. Let $`S' = \dim(\mathrm{Sel}_2 \cap V) + U - v`$
   ([algorithms.md](algorithms.md#the-2-selmer-bound), after step 9). When $v < U$, $S'$ is lowered to its parity
   floor. When $v = U$, it is not lowered, and $`\dim(\mathrm{Sel}_2 \cap V)`$ MUST have the parity of $w$ (check
   `parity`). Then `S` is $`\min(S', S_{\mathrm{bk}})`$, which may be weaker than the bound of the Selmer witness.
3. The lists are unpacked. `ops` and `ops_s` are lists of pairs of ints, and `pivots`, `pivots_s` and each list of
   `elements` are written out in full, each element nonempty with distinct entries in any order. `ops_s` and
   `pivots_s` MUST be present together, and `pivots_s` lists all the rows of the second elimination.
