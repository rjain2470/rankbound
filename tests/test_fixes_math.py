"""Regressions for the prover's arithmetic: each test reproduces a hang, a wrong result or an escaped exception of
2f39fde in arith, field, selmer, descent, ctp, linalg or curve, and checks the repair, without PARI.  A test of a hang
runs under SIGALRM, so the suite never hangs."""
import contextlib, dataclasses, decimal, json, os, random, shutil, signal, tempfile, unittest
from decimal import Decimal, localcontext
from fractions import Fraction
from unittest import mock
from rankbound import arith as A, ctp, curve as C, descent as D, field as F, linalg, runtime, selmer
from rankbound.core import Resources


class Hang(Exception):
    pass


@contextlib.contextmanager
def deadline(seconds):
    """Raise Hang in the block after seconds."""
    def fire(*_):
        raise Hang('still running after %d s' % seconds)
    old = signal.signal(signal.SIGALRM, fire)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def diag(*d):
    return [[d[i] if i == j else 0 for j in range(3)] for i in range(3)]


class TestCompositeModuli(unittest.TestCase):
    def test_sum_of_two_squares(self):
        """x^2 + y^2 = n z^2 with n composite (an unfactored "prime" of the conic solver): 65 = 1 + 64 is solved, 77
        and 1001 have no zero; each hung in sqrt_mod's search for a non-residue."""
        for n, solvable in ((65, True), (77, False), (1001, False), (5 * 13 * 17, True)):
            G = diag(1, 1, -n)
            with deadline(20):
                x = A.solve(G)
            if solvable:
                self.assertTrue(x and any(x) and A.qv(G, x) == 0, (n, x))
            else:
                self.assertIsNone(x, n)

    def test_sqrtm_composite(self):
        """sqrtm on a composite modulus raises Composite with a proper factor, whatever x (582 of these hung, 14 let
        sqrt_mod's ValueError out); on a prime it returns a root or None."""
        with deadline(120):
            for p in range(4, 400):
                if A.is_prime(p):
                    continue
                for x in range(1, p):
                    try:
                        r = A.sqrtm(x, p)
                    except A.Composite as e:
                        self.assertTrue(1 < e.g < p and p % e.g == 0, (x, p, e.g))
                        continue
                    self.fail('sqrtm(%d, %d) = %r' % (x, p, r))
            for p in A.primes(3, 2000):
                for x in range(1, p, 7):
                    r = A.sqrtm(x, p)
                    self.assertEqual(r is not None, A.kronecker(x, p) == 1, (x, p))
                    if r is not None:
                        self.assertEqual(r * r % p, x, (x, p))

    def test_sqrt_mod_composite(self):
        """sqrt_mod on a composite with no element of order 2^s (21 = 3 7) ends with ValueError."""
        for n in (21, 33, 77, 561):
            with deadline(10):
                self.assertRaises(ValueError, A.sqrt_mod, 4, n)
        for p in (5, 13, 17, 97, 10 ** 9 + 9, 2 ** 89 - 1, 1 + 2 ** 20 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 23 * 29):
            if A.is_prime(p):
                for a in (2, 3, 5, 10, 12345):
                    a = a * a % p
                    r = A.sqrt_mod(a, p)
                    self.assertEqual(r * r % p, a, p)

    def test_retry_progress(self):
        """solve's retry on Composite stops when the coprime base does not change (here a factor g = n), and factors
        it: two calls of _solve, not nine."""
        calls, real = [], A._solve

        def fake(G, ps):
            calls.append(list(ps))
            if 35 in ps:
                raise A.Composite(35, 35)
            return 'ok'
        with mock.patch.object(A, '_solve', fake):
            self.assertEqual(A.solve(diag(1, 1, -35)), 'ok')
        self.assertEqual(calls, [[2, 3, 35], [2, 3, 5, 7]])
        self.assertIs(A._solve, real)


class TestZero(unittest.TestCase):
    def test_val(self):
        """val(0, p) and val(x, p) for p < 2 raise ValueError (they looped forever)."""
        with deadline(10):
            for x, p in ((0, 3), (Fraction(0), 5), (12, 1), (12, 0), (12, -1)):
                self.assertRaises(ValueError, A.val, x, p)
        self.assertEqual((A.val(12, 2), A.val(Fraction(9, 8), 2), A.val(-27, 3)), (2, -3, 3))

    def test_singular_conic(self):
        """solve on a singular G returns None (it looped in val(0, p))."""
        with deadline(10):
            self.assertIsNone(A.solve([[1, 0, 0], [0, -1, 0], [0, 0, 0]]))
            self.assertIsNone(A.solve(diag(0, 0, 0)))
            self.assertIsNone(A.solve([[1, 1, 0], [1, 1, 0], [0, 0, 5]]))

    def test_iroot_factor(self):
        """iroot of a negative number and factor with extra primes below 2 raise ValueError (-8 came back as its own
        cube root; extra=(1,) looped)."""
        self.assertRaises(ValueError, A.iroot, -8, 3)
        self.assertEqual((A.iroot(0, 3), A.iroot(1, 5), A.iroot(27, 3), A.iroot(28, 3)), (0, 1, 3, None))
        with deadline(10):
            for e in ((1,), (0,), (-3,)):
                self.assertRaises(ValueError, A.factor, 10, extra=e)
        self.assertEqual(A.factor(10, extra=(5,)), [(2, 1), (5, 1)])

    def test_val_int(self):
        """Field.val_int and Field.val of 0 raise ValueError, and descent's tdclass(0) too (both looped)."""
        K = F.Field([-2, 0, 0, 1])
        P = K.dec(5)[0]
        with deadline(10):
            self.assertRaises(ValueError, K.val_int, (0, 0, 0), P)
            self.assertRaises(ValueError, K.val, (0, 0, 0), P)
            self.assertRaises(ValueError, D.tdclass, 0, [2, 3])
        self.assertEqual(K.val_int((5, 0, 0), P)[0], 1)


class TestField(unittest.TestCase):
    MM, P = [0, 0, 1, -1, 0], [2, 3, 37]          # 37a1

    def test_bdf_above_tmax(self):
        """bdf raises when the bound is above Tmax: 37a1's field has T = 9, and Tmax = 4 returned 9."""
        f, _ = F.field_of(self.MM, self.P)
        dK = F.disc((f[3], f[2], f[1], f[0]))
        r1 = len(A.real_roots_floor(f, 128))
        T = F.bdf(f, dK, r1, 10 ** 6, {})
        self.assertEqual(T, 9)
        self.assertEqual(F.bdf(f, dK, r1, T, {}), T)
        for Tm in range(1, T):
            self.assertRaises(RuntimeError, F.bdf, f, dK, r1, Tm, {})

    def test_field_of_cache(self):
        """field_of's cache keys on the primes too, and a caller's change to the result does not reach it."""
        calls, real = [], F._field_of

        def counting(a, ps):
            calls.append(list(ps))
            return real(a, ps)
        with mock.patch.object(F, '_field_of', counting):
            F._FIELDS.clear()
            f, th = F.field_of(self.MM, self.P)
            f0 = list(f)
            f[0] += 1
            self.assertEqual(F.field_of(self.MM, self.P)[0], f0)
            F.field_of(self.MM, [2, 3])
            self.assertEqual(calls, [self.P, [2, 3]])
        F._FIELDS.clear()


class TestSelmer(unittest.TestCase):
    def test_prime_factors(self):
        """prime_factors of a leading coefficient with large prime factors returns at once (it trial-divided to the
        square root)."""
        q1, q2 = 10 ** 6 + 3, 2 ** 61 - 1
        with deadline(10):
            self.assertEqual(selmer.prime_factors(q1 * q2 * 12), [2, 3, q1, q2])
        self.assertEqual([selmer.prime_factors(n) for n in (1, 2, 12, 97)], [[], [2], [2, 3], [97]])

    def test_hypothesis(self):
        """A hypothesis other than 'GRH' or 'none' is refused before any work (it meant GRH)."""
        c = C.Curve(name='c', ainvs=['0', '0', '1', '-1', '0'], bad_primes=['37'])
        with mock.patch.object(selmer, '_prove', side_effect=AssertionError('ran')):
            for h in ('None', 'uncond', 'grh', None):
                self.assertRaisesRegex(ValueError, 'hypothesis', selmer.prove, c, hypothesis=h)

    def test_inf_points_close_roots(self):
        """The real point lies between the two smaller roots of W, exactly, when they are too close for the midpoint's
        convergent: W = X^3 - 2 (a X - 1)^2 has two roots 1e-17 apart just above 1/a = 1e-7, where the convergent is 0
        and W(0) = -2 (the checker refused it).  Well-separated roots keep the convergent."""
        a = 10 ** 7
        W = [-2, 4 * a, -2 * a * a, 1]
        fl = A.real_roots_floor(W, 200)
        e0, e1 = Fraction(fl[0], 2 ** 200), Fraction(fl[1] + 1, 2 ** 200)     # e0 <= root 0 < root 1 < e1
        self.assertLess(e1 - e0, Fraction(1, 10 ** 16))
        with localcontext() as ctx:
            ctx.prec = 110
            r = selmer.realroots(W)
            old = A.bestappr((r[0] + r[1]) / 2, 2 ** 20)
        self.assertEqual((old, A.peval(W, old)), (0, -2))
        (x,), (s,) = selmer.inf_points(W, [0, 1, 0], W)
        self.assertTrue(e0 < x < e1 and A.peval(W, x) > 0, x)
        self.assertEqual(s, [0, 1, 1])
        W = [3, -7, 0, 1]
        with localcontext() as ctx:
            ctx.prec = 110
            r = selmer.realroots(W)
            old = A.bestappr((r[0] + r[1]) / 2, 2 ** 20)
        (x,), (s,) = selmer.inf_points(W, [0, 1, 0], W)
        self.assertEqual((x, s), (old, [0, 1, 1]))
        self.assertGreater(A.peval(W, x), 0)


class TestDescent(unittest.TestCase):
    def test_composites_checked(self):
        """Descent.prove refuses a composite that does not divide the discriminant (or is below 2) before factoring,
        as the Selmer routes do."""
        with tempfile.TemporaryDirectory() as d:
            for c, msg in (('15', 'does not divide the discriminant'), ('1', 'is not an integer above 1')):
                cur = C.Curve(name='c', ainvs=['0', '0', '0', '-1', '0'], bad_primes=['2'], composites=[c])
                w = os.path.join(d, c)
                os.makedirs(w)
                self.assertRaisesRegex(ValueError, '^The composite %s %s.$' % (c, msg), D.Descent(w).prove, cur, None,
                                       Resources(ecm_hours=1.0), runtime.Budget())
                self.assertFalse(os.path.exists(os.path.join(w, 'factor.json')))

    def test_lift_names(self):
        """lift keeps the module name cv (curve) unshadowed."""
        self.assertNotIn('cv', D.lift.__code__.co_varnames)

    def test_twotor_not_integral(self):
        """A lifted class whose quartic did not minimise (rational coefficients) fails its pairing, and the bound
        without it stands; it raised TypeError in reduce, so the whole descent failed.  y^2 = x^3 - 113^2 x, with
        classg's quartics moved to a non-integral model by (x, z) -> (x/2, 2z)."""
        mm, S = [0, 0, 0, -12769, 0], [2, 113]
        real = ctp.classg

        def unminimised(*a, **k):
            g, m = real(*a, **k)
            return (None if g is None else ctp.qsub(g, [[Fraction(1, 2), 0], [0, 2]])), m
        logs = []
        with mock.patch.object(ctp, 'classg', unminimised), mock.patch.object(D, 'LOG', logs.append):
            self.assertRaisesRegex(RuntimeError, 'twotor: the quartic of the lift of 2 is not integral', D.twotor,
                                   mm, S)
            out = D.descent(mm, S)
        self.assertEqual((out['cassels_tate'], out['B'], out['S']), (None, 2, 2))
        self.assertTrue(logs and all('not integral' in l and 'the bound without it stands' in l for l in logs), logs)
        for i in out['isogenies']:
            for g in (i['cassels_tate'] or {}).get('quartics', []):
                self.assertTrue(all(Fraction(c).denominator == 1 for c in g), g)
        self.assertEqual(D.descent(mm, S)['B'], 0)          # with the pairing: rank <= 0


class TestCasselsTate(unittest.TestCase):
    def test_add_arithmetic_error(self):
        """A ZeroDivisionError or a decimal error in the pairing step is a failed step (ct_fail), and the witness
        stands; descent's timed catches the same exceptions."""
        said = []
        wit = {'claims': {'S': 3}, 'hypothesis': 'GRH', 'format': 6}
        for e in (ZeroDivisionError('x'), decimal.InvalidOperation(), decimal.DivisionByZero(), OverflowError()):
            def body(w, b, e=e):
                raise e
            with mock.patch.multiple(ctp, py_body=body, wanted=lambda w: True, selmer_basis=lambda w: [],
                                     _kept=lambda w: None, _publish=lambda w, ct: None,
                                     say=lambda k, **kw: said.append(k)):
                out = ctp.add(wit, seconds=60)
            self.assertEqual((out['claims'], said[-1]), ({'S': 3}, 'ct_fail'))
        self.assertEqual(ctp.FAILED, (RuntimeError, ValueError, ArithmeticError))

    def test_csqrt(self):
        """_csqrt of a real positive re whose square rounds down (r < re) gives its square root, not InvalidOperation."""
        with localcontext() as c:
            c.prec = 30
            re = Decimal('3.42785464323580757461940038411')
            a, b = ctp._csqrt((re, Decimal(0)))
            self.assertEqual(b, 0)
            self.assertLess(abs(a * a - re), Decimal(10) ** -25)
            a, b = ctp._csqrt((-re, Decimal(0)))
            self.assertEqual(a, 0)
            self.assertLess(abs(b * b - re), Decimal(10) ** -25)

    def test_ctpair_lengths(self):
        """ctpair refuses points that do not match the places one to one (zip dropped the extra)."""
        S, X = [5], [11]
        W = A.isog_places(S) + X
        for n in (len(W) - 1, len(W) + 1):
            self.assertRaisesRegex(RuntimeError, 'points', ctp.ctpair, None, None, None, None, None, None, S, X,
                                   [(0, 1)] * n)


def random_rows(rnd, n, ncols):
    return [sorted(rnd.sample(range(ncols), rnd.randint(1, 4))) for _ in range(n)]


@unittest.skipUnless(os.path.exists(linalg.ENGINE) and os.path.exists(linalg.KERNEL), 'needs make build')
class TestLinalg(unittest.TestCase):
    def matrix(self):
        rnd = random.Random(41)
        M = linalg.Matrix({'J': []}, [(i, 0) for i in range(20)])
        for r in random_rows(rnd, 200, 120):
            M._add([(c, 0) if c < 20 else ('L', c) for c in r], 'x')
        return M

    def test_record_kept(self):
        """A solve that stops (budget, time limit, SIGTERM, a failed f2elim) before f2elim writes anything puts the
        earlier record back (it was left deleted)."""
        M = self.matrix()
        d = tempfile.mkdtemp(prefix='f2elim')
        try:
            r0 = linalg.solve(M, d, 0, name='best')
            rec = os.path.join(d, 'best.json')
            with open(rec) as f:
                old = f.read()
            for e in (RuntimeError('failed'), runtime.TimeLimit('time', 0), KeyboardInterrupt()):
                with mock.patch.object(linalg, 'run_engine', side_effect=e):
                    self.assertRaises(type(e), linalg.solve, M, d, 0, name='best', keep=7)
                with open(rec) as f:
                    self.assertEqual(f.read(), old)
            self.assertEqual(linalg.solve(M, d, 0, name='best').bound, r0.bound)
        finally:
            shutil.rmtree(d)

    def test_empty_output(self):
        """kernel with f2elim's stdout empty, and _parse on a blank line, raise no IndexError."""
        rnd = random.Random(7)
        rows = [sorted(rnd.sample(range(10, 400), rnd.randint(1, 5))) for _ in range(50)]
        with mock.patch.object(linalg, 'run_engine', return_value=(0, '', '')):
            self.assertRaisesRegex(RuntimeError, "kernel's elimination failed", linalg.kernel, rows, 400, 10)
        self.assertEqual(linalg._parse('result rank 2 bound 1\n\n  \npurge excess 3\n')[:2],
                         ({'excess': 3.0}, {'rank': 2, 'bound': 1}))


class TestCurve(unittest.TestCase):
    def test_minimal_small_primes(self):
        """minimal with a "prime" below 2 raises ValueError ([1] looped, [0] divided by zero)."""
        a = [0, 0, 1, -1, 0]
        with deadline(10):
            for ps in ([1], [0], [-5], [37, 1]):
                self.assertRaises(ValueError, C.minimal, a, ps)
        self.assertEqual(C.minimal(a, [37])[0], a)

    def write(self, d, entry):
        path = os.path.join(d, 'list.json')
        with open(path, 'w') as f:
            json.dump({'curves': [dict({'id': 1, 'ainvs': [-432, 8208]}, **entry)]}, f)
        return path

    def test_from_list(self):
        """from_list checks bad primes and composites as from_ainvs does, and keeps a4,a6 as five a-invariants."""
        with tempfile.TemporaryDirectory() as d:
            for e, msg in (({'bad_primes': ['1']}, 'bad prime 1 is not prime'),
                           ({'bad_primes': ['-37']}, 'bad prime -37 is not prime'),
                           ({'bad_primes': [0]}, 'bad prime 0 is not prime'),
                           ({'bad_primes': ['2'], 'composites': [1.5]}, 'composite'),
                           ({'bad_primes': ['2'], 'composites': ['x']}, 'composite')):
                self.assertRaisesRegex(ValueError, msg, C.from_list, self.write(d, e))
            c, = C.from_list(self.write(d, {'bad_primes': [2, '3'], 'composites': [35]}))
            self.assertEqual((c.ainvs, c.bad_primes, c.composites), (['0', '0', '0', '-432', '8208'], ['2', '3'], ['35']))

    def test_empty_proof(self):
        """A cited r with a proof of fewer points is refused before any work: from a list, as a Curve and by descent
        (the descent recorded r = 0 proved and dropped r; the Selmer route raised after the 2-descent).  r = 0 with no
        points stands."""
        with tempfile.TemporaryDirectory() as d:
            for e in ({'r': 5, 'proof': {'points': []}}, {'r': 2, 'proof': {'points': [['0', '0']]}}):
                msg = 'r = %d but the proof has %d points' % (e['r'], len(e['proof']['points']))
                self.assertRaisesRegex(ValueError, msg, C.from_list, self.write(d, dict(e, bad_primes=[2, 3])))
            c, = C.from_list(self.write(d, {'bad_primes': [2, 3], 'r': 0, 'proof': {'points': []}}))
            self.assertEqual((c.r, c.proof['points']), (0, []))
        a = ['0', '0', '0', '-1', '0']
        c = C.Curve(name='c', ainvs=a, bad_primes=['2'], r=5, proof={'points': []})
        for route in (D.Descent, selmer.Selmer, selmer.Job):
            with tempfile.TemporaryDirectory() as w:
                self.assertRaisesRegex(D.RankboundError, '^r = 5 but the proof of c has 0 points.$', route(w).precheck,
                                       c)
                route(w).precheck(dataclasses.replace(c, r=0))
        with mock.patch.object(D, 'prove_py', side_effect=AssertionError('ran')):
            self.assertRaisesRegex(D.RankboundError, '^r = 5 but the proof has 0 points', D.descent, a, ['2'],
                                   {'points': []}, 5)

    def test_halve_negative(self):
        """_halve where x(H) is real but y(H) is not (y^2 = x^3 + x, R = (0, 0), x(H) = -1): None, not isqrt's
        ValueError."""
        self.assertIsNone(C._halve([0, 0, 0, 1, 0], (Fraction(0), Fraction(0))))
        a = [0, 0, 1, -1, 0]                    # 2 (0, 0) on 37a1 is still halved
        H = (Fraction(0), Fraction(0))
        R = C.add(a, H, H)
        H2 = C._halve(a, R)
        self.assertTrue(H2 is not None and C.add(a, H2, H2)[0] == R[0])

    def test_signatures_slack(self):
        """_signatures takes the kernel combination after slack usable primes in a row that do not raise the rank,
        counted from the last that did (as descent._char_scan); it took one fewer after a success."""
        rows = {5: [1, 0], 7: [1, 0], 13: [1, 0], 17: [0, 1], 19: [1, 0]}
        Q = ['P0', 'P1']
        with mock.patch.multiple(C, _sig_root=lambda T, p: 0, _sig_value=lambda z, p, e: rows[p][Q.index(z)]):
            a = [0, -1, 1, 0, 0]                # 11a3: discriminant -11
            self.assertEqual(C._signatures(a, Q, 2, [5, 7, 13, 17], 3, 3), ([5, 17], None))
            self.assertEqual(C._signatures(a, Q, 2, [5, 7, 13, 19, 17], 3, 3), ([5], 2))
            self.assertEqual(C._signatures(a, Q, 2, [5, 7, 13, 19, 17], 3, None), ([5, 17], None))


class TestCharacterPrimes(unittest.TestCase):
    BIG = 2 ** 64 + 13                     # a prime

    def test_matrix_and_linalg(self):
        """A relation prime of 2^64 or more is skipped by the characters, not exceeded (q stayed above every prime,
        so it passed 2^64, which f2elim (2^62) and the checker refuse)."""
        self.assertTrue(A.is_prime(self.BIG))
        M = linalg.Matrix({'J': []}, [(2, 0)])
        M.add_relation('3,1:%x,%x' % (101, self.BIG))
        self.assertEqual((M.maxp, M.above), (101, {self.BIG}))
        poly = [-1, -2, 2, 2]                   # 37a1's field, low degree first
        ch = linalg.characters(poly, max(1000, M.maxp), 8, skip=M.above)
        self.assertTrue(all(1000 < q < 2 ** 62 for q, _ in ch), ch)
        self.assertEqual(linalg.characters(poly, 1000, 8), ch)
        skip = {ch[0][0]}
        self.assertNotIn(ch[0][0], [q for q, _ in linalg.characters(poly, 1000, 8, skip=skip)])

    def test_selmer_floor(self):
        """The witness's character primes lie above the relations' primes below CHAR_TOP and skip the others."""
        lines = ['f:7', '3,1:65,%x' % self.BIG, '5,2:3,b', '1,1:%x' % (linalg.CHAR_TOP + 1)]
        self.assertEqual(selmer.char_floor(lines), (101, {self.BIG, linalg.CHAR_TOP + 1}))
        self.assertEqual(selmer.char_floor(['f:7', '1,1:65']), (101, set()))
        f = [-1, -2, 2, 2]
        ch = selmer.chars(f, {2, 3, 37} | {103}, 101, 6)
        self.assertTrue(all(101 < q < 2 ** 64 and q != 103 and f[3] % q for q, _ in ch), ch)


E37 = [-16, 16]                             # 37a1 as y^2 = x^3 - 16 x + 16: a 2-element curve list entry


class TestCertifyReuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """A run stopped after its sieve's checks, before the witness (Job.witness raises Stopped)."""
        from rankbound import rankbound, Stopped
        cls.tmp = tempfile.mkdtemp(prefix='certify')
        cls.dir = os.path.join(cls.tmp, 'run')
        with mock.patch.object(selmer.Job, 'witness', side_effect=Stopped(cls.dir)):
            try:
                rankbound(E37, compute=True, workdir=cls.dir)
            except Stopped:
                pass

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def stopped(self, name):
        """A copy of the stopped run's folder."""
        B = os.path.join(self.tmp, name)
        shutil.copytree(self.dir, B, ignore=lambda d, fs: [f for f in fs if f.endswith('.lock')])
        return B

    def certify(self, B):
        """Return the outputs of the f2elim runs of Job(B).witness() (best: the certify, shrink: its trim) and the
        rank bound."""
        calls, real = [], linalg.run_engine

        def counting(args, *a, **k):
            if not k.get('engine'):
                calls.append(os.path.basename(args[3]))
            return real(args, *a, **k)
        with mock.patch.object(linalg, 'run_engine', counting), self.assertLogs('rankbound', 'INFO'):
            p = selmer.Job(B).witness()
        return calls, p.rank_bound

    def test_reused(self):
        """The resumed certify solves as the sieve did (its characters and dense limits, recorded in best.json), so
        the elimination of la/best is reused: no f2elim run; best.json without that record solves again, as before."""
        B = self.stopped('a')
        rec = runtime.read_json(os.path.join(B, 'la', 'best.json'))
        self.assertIn('solve', rec)
        calls, S = self.certify(B)
        self.assertEqual((calls.count('best'), S), (0, 1))
        B = self.stopped('b')
        p = os.path.join(B, 'la', 'best.json')
        rec = runtime.read_json(p)
        self.assertTrue(rec['solve']['chars'] and not rec.get('shrunk'))     # the check's solve, with characters
        rec.pop('solve')
        runtime.write_json(p, rec)
        selmer.sieve.State(B).commit_best(os.path.join(B, 'la'))
        calls, _ = self.certify(B)
        self.assertEqual(calls.count('best'), 1)


class TestShortCurveList(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='short')
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.path = os.path.join(self.tmp, 'list.json')
        with open(self.path, 'w') as f:
            json.dump({'curves': [{'id': 1, 'ainvs': E37}]}, f)

    def run_list(self, curves, root):
        from rankbound import runner
        it = next(runner.each(runner.Ask(compute=True, root=root, cores=1), curves=curves))
        self.assertIsNone(it.error or it.stopped)
        return it.result

    def test_fresh(self):
        """A curve list's [a4, a6] is kept as [0, 0, 0, a4, a6], as from_ainvs keeps it: one curve, one fingerprint."""
        c, = C.from_list(self.path)
        self.assertEqual(c.ainvs, ['0', '0', '0', '-16', '16'])
        e = C.from_ainvs(E37)
        self.assertEqual((e.ainvs, C.curve_fingerprint(c)), (c.ainvs, C.curve_fingerprint(dataclasses.replace(e, name=c.name))))
        res = self.run_list([c], self.tmp)
        key = runtime.read_json(os.path.join(self.tmp, c.name, 'run.json'))['key']
        self.assertEqual((key['curve'], res.rank_bound), (c.ainvs, 1))

    def test_old_folder(self):
        """A folder made from a curve list before (run.json's key, curve.json and field.json for [a4, a6]): its result
        is reused, and with no result its curve, field and slices are, without sieving again."""
        c, = C.from_list(self.path)
        old = dataclasses.replace(c, ainvs=c.ainvs[3:])
        r0 = self.run_list([old], self.tmp)
        W = os.path.join(self.tmp, c.name)
        p = os.path.join(W, 'run.json')
        self.assertEqual(runtime.read_json(p)['key']['curve'], ['-16', '16'])
        bad = runtime.read_json(os.path.join(W, 'curve.json'))['bad_primes']
        fp = (c.ainvs, bad, None, c.name)
        self.assertIsNone(runtime.load(W, 'field', F.FORMAT, F.fingerprint(*fp)))
        self.assertIsNotNone(runtime.load(W, 'field', F.FORMAT, F.fingerprints(*fp)))      # another r's resume
        self.assertIsNotNone(C.saved(W, c))
        res = self.run_list([c], self.tmp)
        self.assertEqual((res.rank_bound, res.details.get('earlier')), (r0.rank_bound, True))
        self.assertEqual(runtime.read_json(p)['key']['curve'], c.ainvs)
        runtime.write_json(p, dict(runtime.read_json(p), result=None))
        seen = lambda: {f: os.stat(os.path.join(W, f)).st_mtime_ns for f in ('field.manifest.json', 'history.json')}
        slices = sorted(os.listdir(os.path.join(W, 'slices')))
        before = seen()
        res = self.run_list([c], self.tmp)
        self.assertEqual(res.rank_bound, r0.rank_bound)
        self.assertEqual((seen(), sorted(os.listdir(os.path.join(W, 'slices')))), (before, slices))


if __name__ == '__main__':
    unittest.main()


class TestShortCurveProof(unittest.TestCase):
    """A folder made when from_list kept [a4, a6] committed its proof under that key; pending_proof still finds it."""

    def test_old_key(self):
        from rankbound import runner
        d = tempfile.mkdtemp(prefix='rbshort')
        self.addCleanup(shutil.rmtree, d, True)
        p = os.path.join(d, 'l.json')
        with open(p, 'w') as f:
            json.dump({'curves': [{'id': 1, 'ainvs': [-929, -10595]}]}, f)
        req = runner.request_of(C.from_list(p)[0], runner.SIEVE, '/tmp/w')
        keys = runner.proof_keys(req)
        self.assertEqual(keys[0], req.key())
        self.assertEqual(keys[1][:16], 'd9394ec68acc334e')      # 2f39fde's key for this entry (from_list kept a4, a6)
