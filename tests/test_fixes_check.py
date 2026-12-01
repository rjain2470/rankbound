"""The checker's fixes of November 2026, one test (or a few) each: the relation processes' exit status and DONE line,
the decimal length of relation lines, lc(F) bounded and factored once, a rejection that does not wait for the other gp
processes, JSON integers and prime keys over MAX_DIGITS, a stale check binary, an empty Cassels-Tate section, the
fingerprint of the places in a split class computation, the uncompressed sha256 of a gzipped witness, and the column
names of check rel (C) against ckcol (GP) for every kind of label."""
import copy, gzip, hashlib, json, os, shutil, stat, subprocess, sys, tempfile, time, unittest
from unittest import mock
from rankbound import check as checker
from rankbound.check import selmer as vs
from helpers import REFROWS, TESTS

DATA = os.path.join(TESTS, 'data')
CHECK_DIR = os.path.dirname(os.path.abspath(checker.__file__))


def data(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


def fake_gp(d, code):
    """Return the path of an executable 'gp' in d: Python that runs code with args (gp's arguments), script (the text
    of its -f file) and real (the real gp's path) defined."""
    p = os.path.join(d, 'gp')
    with open(p, 'w') as f:
        f.write('#!%s\nimport os, subprocess, sys, time\nargs = sys.argv[1:]\nreal = %r\n'
                'script = open(args[args.index("-f") + 1]).read() if "-f" in args else ""\n'
                'calls = lambda n: any(l.startswith(n + "(") and l.rstrip().endswith(");") for l in script.splitlines())\n'
                '%s\n' % (sys.executable, shutil.which('gp'), code))
    os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR)
    return p


class Base(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix='rankbound_fixes')
        self.addCleanup(shutil.rmtree, self.d, True)

    def write(self, c, name='t.witness.json', gz=False):
        p = os.path.join(self.d, name)
        raw = json.dumps(c).encode()
        with open(p, 'wb') as f:
            f.write(gzip.compress(raw, mtime=0) if gz else raw)
        return p


class TestRelationProcesses(Base):
    """gp_rows: a relation process must exit 0 and end with DONE n (a gp killed while writing could leave its last row
    short)."""
    POLY = ['7', '-2', '5', '20']
    RELS = ['[3,1,[2,293]]', '[18446744073709551629]']      # the second goes to gp (a prime of 2^64 or more)

    def test_truncated_last_row(self):
        cut = ('r = subprocess.run([real] + args, capture_output=True, text=True)\n'
               'L = r.stdout.splitlines()\n'
               'if any(l.startswith("R ") for l in L):\n'
               '    L = [l for l in L if not l.startswith("DONE")]\n'
               '    L[-1] = L[-1].rsplit(" ", 1)[0]\n'
               '    sys.stdout.write("\\n".join(L) + "\\n"); sys.exit(%s)\n'
               'sys.stdout.write(r.stdout); sys.stderr.write(r.stderr); sys.exit(r.returncode)')
        good = vs.gp_rows(self.POLY, [], self.RELS, 1)
        for rc in ('0', '137'):
            with self.subTest(exit=rc):
                gp = fake_gp(self.d, cut % rc)
                with self.assertRaisesRegex(RuntimeError, 'relations|exit'):
                    print(vs.gp_rows(self.POLY, [], self.RELS, 1, gp=gp), good)

    def test_exit_status(self):
        gp = fake_gp(self.d, 'r = subprocess.run([real] + args)\n'
                             'sys.exit(9 if calls("ckrels") else r.returncode)')
        with self.assertRaisesRegex(RuntimeError, 'PARI/GP failed'):
            vs.gp_rows(self.POLY, [], self.RELS, 1, gp=gp)


class TestRelationLength(Base):
    """A relation line is limited in decimal digits: free relations too, and hex primes by their decimal length."""

    def test_gpvec(self):
        for line in ('f:' + '1' * 4100, '3,1:' + 'f' * 3900, 'e:1,2,3,1:' + 'f' * 3900):
            with self.subTest(line[:12]):
                with self.assertRaises(checker.LimitExceeded):
                    vs._gpvec(line, True)
        self.assertEqual(vs._gpvec('f:' + '7' * 30), '[%s]' % ('7' * 30))

    def test_verdict(self):
        for line in ('f:' + '1' * 4100, '3,1:' + 'f' * 3900):
            with self.subTest(line[:12]):
                c = data('37a1.witness.json')
                c['relations'][0] = line
                v = checker.check(self.write(c))
                self.assertEqual(v['verdict'], 'limit', v['reason'])


class TestLeadingCoefficient(Base):
    """|c3| is bounded before any work, and factored once per witness."""

    def test_bound(self):
        c = data('37a1.witness.json')
        k = 10 ** 30          # F(x, y + k x): the same discriminant, c3 = F(1, k) of 90 digits
        c0, c1, c2, c3 = (int(x) for x in c['field']['poly'])
        F = lambda a, b: c3 * a ** 3 + c2 * a ** 2 * b + c1 * a * b ** 2 + c0 * b ** 3
        c['field']['poly'][3] = str(F(1, k))
        t = time.time()
        v = checker.check(self.write(c))
        self.assertEqual(v['verdict'], 'limit', v['reason'])
        self.assertIn('lc(F)', v['reason'])
        self.assertLess(time.time() - t, 30)

    def test_once(self):
        """One factorization per witness (a fake gp logs each call of cklc), passed to every gp process and check rel."""
        log = os.path.join(self.d, 'cklc.log')
        with open(os.path.join(CHECK_DIR, 'check.gp')) as f:
            src = f.read()
        inject = 'cklc0 = cklc; cklc(c) = write(%s, c); cklc0(c);' % json.dumps(log)
        gp = fake_gp(self.d, 'script = script.replace(%r, %r + "\\n" + %r, 1)\n'
                             'open(args[args.index("-f") + 1], "w").write(script)\n'
                             'os.execv(real, [real] + args)' % (src, src, inject))

        def count():
            if not os.path.exists(log):
                return 0
            with open(log) as f:
                return len(f.read().split())
        c = data('37a1.witness.json')
        c['relations'][-1] = 'e:3,0,0,1:3'                # a general relation: a gp relation process
        c['claims']['dimV'] = 99                           # every process runs, then the claims fail
        with mock.patch.object(vs, 'PAR_RELS', 1):
            v = checker.check(self.write(c), cores=2, gp=gp)
        self.assertEqual(v['verdict'], 'rejected', v['reason'])
        self.assertIn('relations_checked', [x['check'] for x in v['checks']])
        self.assertEqual(count(), 1)
        rels = [vs._gpvec(l, True) for l in c['relations']]
        poly = c['field']['poly']
        self.assertEqual(vs.gp_rows(poly, ['37'], rels, 1, gp=gp, lc=[]), vs.gp_rows(poly, ['37'], rels, 1, gp=gp))
        self.assertEqual(count(), 2)                       # the second gp_rows only (no lc given)


class TestKillOnRejection(Base):
    """A rejection in the first gp process stops the others at once."""

    def test_kill(self):
        c = data('37a1.witness.json')
        c['s_columns'] = [['2', '0']]                     # 0 is not a root of F(x, 1) mod 2: v4main fails
        p = self.write(c)
        gp = fake_gp(self.d, 'if calls("v4relsonly"):\n    time.sleep(120)\n'
                             'os.execv(real, [real] + args)')
        t = time.time()
        with mock.patch.object(vs, 'PAR_RELS', 1):
            v = checker.check(p, cores=2, gp=gp)
        self.assertEqual(v['verdict'], 'rejected', v['reason'])
        self.assertIn('not a root', v['reason'])
        self.assertLess(time.time() - t, 60)


class TestJSONNumbers(Base):
    def test_long_integer(self):
        """A JSON integer of more than MAX_DIGITS digits is a limit, on any Python (no int/str limit before 3.11)."""
        raw = json.dumps(data('37a1.witness.json')).replace('"torsion": []', '"torsion": [%s]' % ('1' * 5000))
        p = os.path.join(self.d, 't.witness.json')
        with open(p, 'w') as f:
            f.write(raw)
        v = checker.check(p)
        self.assertEqual(v['verdict'], 'limit', v['reason'])
        with self.assertRaises(checker.LimitExceeded):
            checker.load(p)

    def test_long_prime_key(self):
        """A prime key of local.p over MAX_DIGITS digits is rejected (it cannot be a prime of S), not an error."""
        c = data('37a1.witness.json')
        c['local']['p']['1' * 5000] = c['local']['p']['2']
        v = checker.check(self.write(c))
        self.assertEqual(v['verdict'], 'rejected', v['reason'])
        self.assertIn('format', v['reason'] + v['checks'][0]['check'])


class TestStaleBinary(Base):
    """check/check must be built from check/check.c as it is: it carries the sha256 of its source."""

    def test_built_binary(self):
        with open(vs.CHECK + '.c', 'rb') as f:
            want = hashlib.sha256(f.read()).hexdigest()
        r = subprocess.run([vs.CHECK, 'sha'], capture_output=True, text=True, timeout=60)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, want))

    def test_stale(self):
        with open(vs.CHECK + '.c') as f:
            src = f.read() + '\n/* changed */\n'
        sha = hashlib.sha256(src.encode()).hexdigest()
        exe = os.path.join(self.d, 'check')
        with open(exe + '.c', 'w') as f:
            f.write(src)
        for define in (['-DSOURCE_SHA256="%s"' % sha], []):
            with self.subTest(define=bool(define)):
                subprocess.run(['cc', '-O1', '-pthread'] + define + ['-o', exe, exe + '.c', '-lm'], check=True)
                with mock.patch.object(vs, 'CHECK', exe):
                    v = checker.check(os.path.join(DATA, '37a1.witness.json'))
                self.assertEqual(v['verdict'], 'error', v['reason'])
                self.assertIn('make -B build', v['reason'])

    def test_setup_rebuilds_on_content(self):
        """setup.py compiles whenever the program's source changed, whatever the files' times."""
        with open(os.path.join(os.path.dirname(TESTS), 'setup.py')) as f:
            src = f.read()
        self.assertNotIn('getmtime', src)


class TestEmptyCasselsTate(Base):
    """A Cassels-Tate section with no quartics (rank 0) is valid: GP's if() takes [[], [], [], 0] for false."""

    def test_empty(self):
        empty = {'quartics': [], 'local': [], 'rank': 0, 'pairs': []}
        c = data('n113.witness.json')
        c['cassels_tate'] = empty
        v = checker.check(self.write(c, 'a.witness.json'))
        self.assertEqual(v['verdict'], 'accepted', v['reason'])
        c = data('n113.witness.json')
        c['descent'][1]['cassels_tate'] = copy.deepcopy(empty)
        v = checker.check(self.write(c, 'b.witness.json'))
        self.assertEqual(v['verdict'], 'accepted', v['reason'])
        self.assertIn('cassels_tate_2', [x['check'] for x in v['checks']])


class TestPlaceFingerprint(Base):
    """The gp processes of a split class computation must build the same places: a process whose classes are in
    another basis (as if PARI chose otherwise) makes the check an error."""

    def test_fingerprint(self):
        gp = fake_gp(self.d, 'if calls("v4relsonly"):\n'
                             '    i = script.rindex("v4relsonly(")\n'
                             '    script = script[:i] + "v4cls0 = v4cls; v4cls(nf, y, pl) = Vecrev(v4cls0(nf, y, pl));\\n" '
                             '+ script[i:]\n'
                             '    f = args[args.index("-f") + 1]\n'
                             '    open(f, "w").write(script)\n'
                             'os.execv(real, [real] + args)')
        with mock.patch.object(vs, 'PAR_RELS', 1):
            good = checker.check(os.path.join(DATA, '37a1.witness.json'), cores=2)
            v = checker.check(os.path.join(DATA, '37a1.witness.json'), cores=2, gp=gp)
        self.assertEqual(good['verdict'], 'accepted', good['reason'])
        self.assertEqual(v['verdict'], 'error', v['reason'])
        self.assertIn('places', v['reason'])


class TestFingerprintPresent(Base):
    """Every gp process must print exactly one non-empty FP line: processes that print none do not agree vacuously."""

    def test_missing(self):
        gp = fake_gp(self.d, 'r = subprocess.run([real] + args, capture_output=True, text=True)\n'
                             'sys.stdout.write("".join(l for l in r.stdout.splitlines(True) if not l.startswith("FP ")))\n'
                             'sys.stderr.write(r.stderr); sys.exit(r.returncode)')
        for cores in (1, 2):
            with self.subTest(cores=cores), mock.patch.object(vs, 'PAR_RELS', 1):
                v = checker.check(os.path.join(DATA, '37a1.witness.json'), cores=cores, gp=gp)
                self.assertEqual(v['verdict'], 'error', v['reason'])
                self.assertIn('places', v['reason'])

class TestModeLine(unittest.TestCase):
    """check rank's mode line is read strictly: a malformed one is a clear error, not a traceback."""

    def test_strict(self):
        good = ('mode=whole by=memory block_words=1 words=1 dense=8 held=0 memory=0 temp=0 clearings=0 threaded=0 '
                'threads_started=0 threads_max=1')
        self.assertEqual(vs.rank_mode(b'check rank: ' + good.encode())['memory_mib'], None)
        for bad in (good.replace(' held=0', ''), good + ' held=0', good.replace('dense=8', 'dense8'),
                    good.replace('dense=8', 'dense=8=8'), good.replace('words=1 ', 'words=x ')):
            with self.subTest(bad=bad[:40]), self.assertRaisesRegex(RuntimeError, 'mode line'):
                vs.rank_mode(b'check rank: ' + bad.encode())
        self.assertIsNone(vs.rank_mode(b'check rank: done'))


class TestUncompressedSha(Base):
    """For a gzipped witness, the verdict gives the sha256 of the uncompressed witness too (witnesses.tsv's)."""

    def test_sha(self):
        c = data('37a1.witness.json')
        raw = json.dumps(c).encode()
        p = self.write(c, 't.witness.json.gz', gz=True)
        lines = []
        v = checker.check(p, log=lines.append)
        with open(p, 'rb') as f:
            self.assertEqual(v['sha256'], hashlib.sha256(f.read()).hexdigest())
        self.assertEqual(v['sha256_uncompressed'], hashlib.sha256(raw).hexdigest())
        self.assertIn(v['sha256_uncompressed'], lines[0])
        v = checker.check(self.write(c))
        self.assertEqual(v['sha256_uncompressed'], v['sha256'])
        self.assertEqual(checker.KEYS.count('sha256_uncompressed'), 1)


class TestColumnNames(unittest.TestCase):
    """check rel (C) and ckcol (GP) name every kind of prime alike: p:r, p:p at (1:0) for a prime of c3 below 2^64
    and of 2^64 or more, p::f; otherwise a column could split in two (dim V too large, G too small)."""

    def test_names(self):
        q = 18446744073709551629                           # a prime of c3 beyond 2^64: C names it by its digits
        for poly, kind in (([1, 1, 0, q], '%d:%d' % (q, q)), ([2, 9, -5, 245], '5:5'), ([-5, 0, 0, 1], '::2')):
            with self.subTest(poly=poly):
                f = vs.gp_poly(poly)
                out = checker.run_gp(
                    'f = %s; print(poldisc(f) == nfdisc(f)); F2 = substvec(f, [x], [x / y]) * y^3; '
                    'forstep(a = -40, 40, 1, for(b = 1, 9, my(n = subst(subst(F2, x, a), y, b)); if(gcd(a, b) == 1 && n, '
                    'my(fa = factor(abs(n)), H = if(#fa~, concat(vector(#fa~, i, vector(fa[i, 2], j, fa[i, 1]))), [])); '
                    'if(#H == 0 || vecmax(H) < 2^64, print("[", a, ",", b, ",[", strjoin(apply(z -> Str(z), H), ","), "]]")))))'
                    % f, seconds=300).split()
                self.assertEqual(out[0], '1')
                rels = out[1:] + ['[%d]' % p for p in (2, 3, 5, 7, 11, 13, 101)]
                P = checker.run_gp('print(strjoin(apply(z -> Str(z), factor(abs(poldisc(%s)))[, 1]~), ","));' % f,
                                   seconds=300).split()[0].split(',')
                rows, names = vs.gp_rows([str(c) for c in poly], P, rels, 1)
                got = [sorted(names[i] for i in r) for r in rows]
                ref = checker.run_gp(REFROWS + 'K = ckinit(%s, [%s]); refrows(K, [%s]);' % (f, ','.join(P), ','.join(rels)),
                                     seconds=600)
                want = [sorted(l.split()[2:]) for l in ref.splitlines() if l.startswith('R ')]
                self.assertEqual(got, want)
                self.assertTrue(any(n == kind or n.endswith(kind) and kind[0] == ':' for r in got for n in r), kind)


if __name__ == '__main__':
    unittest.main()
