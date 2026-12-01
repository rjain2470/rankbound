"""Fixes in the prover's native programs: the siever's prime-power entries (roots mod p^k lifted, affine and (1 : 0)
kept apart) against an independent lift in Python, read from sieve.c built with a small driver; the inputs the
siever refuses; its SCALE probe and server stops; f2kernel's vector sizes and temporary path; f2elim's replay of
the records of its blocks; test_linalg's build of check rank that clears every word on the threads."""
import array, os, random, re, shutil, signal, subprocess, tempfile, unittest
from rankbound import arith, linalg, sieve

SIEVE_C = sieve.BIN + '.c'
# the prime-power table of setup(), one "m a b" line per entry (hits where a x + b y = 0 mod m)
QDUMP = r'''
#define main sieve_main
#include "%s"
#undef main
int main(int argc, char **argv) {
    if (argc != 2 || parse_poly(argv[1])) return 2;
    LIM = 1 << 16; LOGN = 16; LPB = 20; MFB = 20; SCALE = 1;
    fb_compute(LIM);
    setup();
    for (size_t f = 0; f < NQ; f++) printf("%%u %%u %%u\n", QM[f], QA[f], QB[f]);
    return 0;
}
'''


def build(tmp, name, src):
    c, exe = os.path.join(tmp, name + '.c'), os.path.join(tmp, name)
    with open(c, 'w') as f:
        f.write(src)
    subprocess.run(['cc', '-O1', '-w', '-pthread', '-o', exe, c, '-lm'], check=True)
    return exe


def prime_power_entries(f):
    """The entries (m, a, b) of F = f[0] y^3 + f[1] x y^2 + f[2] x^2 y + f[3] x^3 for m = p^k, k >= 2,
    32 <= m < 2^16: (1, -x) for each affine root x mod m, (-y, 1) for each root (1 : y) with p | y."""
    c0, c1, c2, c3 = f
    out = []
    for p in arith.primes(2, 256):
        aff = [x for x in range(p) if (c3 * x ** 3 + c2 * x * x + c1 * x + c0) % p == 0]
        inf = [0] if c3 % p == 0 else []
        m = p
        while m * p < 1 << 16 and (aff or inf):
            m2 = m * p
            aff = [x + t * m for x in aff for t in range(p) if (c3 * (x + t * m) ** 3 + c2 * (x + t * m) ** 2
                                                               + c1 * (x + t * m) + c0) % m2 == 0]
            inf = [y + t * m for y in inf for t in range(p) if (c3 + c2 * (y + t * m) + c1 * (y + t * m) ** 2
                                                               + c0 * (y + t * m) ** 3) % m2 == 0]
            m = m2
            if m >= 32:
                out += [(m, 1, -x % m) for x in aff] + [(m, -y % m, 1) for y in inf]
    return sorted(out)


class TestPrimePowers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='rbfix')
        cls.qdump = build(cls.tmp, 'qdump', QDUMP % SIEVE_C)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_lifts(self):
        """The entries equal the lift in Python, once each: forms with a multiple affine root that lifts and a root at
        (1 : 0) (non-maximal at 37 and at 2; there sieve.c once lifted the (1 : 0) roots as affine ones), two fields'
        index forms and one with projective roots at 2, 3 and 5."""
        for f in ([1369, 37, 1, 37], [125660, -54364, 16181, 28286], [1689346, -210086, 9013, 159877],
                  [-51467, 51467, 37355, 37355], [3743484470, -120770739562, -1909331149, 17397990103], [7, -5, 3, 30]):
            out = subprocess.run([self.qdump, ','.join(map(str, f))], capture_output=True, text=True, check=True).stdout
            got = sorted((m, a % m, b % m) for m, a, b in (map(int, l.split()) for l in out.splitlines()))
            self.assertEqual(got, prime_power_entries(f), f)


def run(*args):
    return subprocess.run([sieve.BIN] + [str(a) for a in args], capture_output=True, text=True, timeout=60)


SIEVE = ('sieve', '-poly', '7,-5,3,30', '-lim', 1000, '-lpb', 14, '-mfb', 14, '-N', 16)


class TestRefused(unittest.TestCase):
    def test_not_primitive(self):
        """F = 0 mod p (5 | 5, 5, 5, 10) is refused, with roots and sieve; a primitive F is not."""
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, 'r')
            for args in (('roots', '5,5,5,10', 100, out), ('sieve', '-poly', '5,5,5,10', '-lim', 1000, '-lpb', 14,
                                                           '-mfb', 14, '-N', 16, '-q0', 1009, '-q1', 1010)):
                r = run(*args)
                self.assertEqual((r.returncode, r.stderr), (2, 'sieve: F is not primitive\n'), args)
            self.assertEqual(run('roots', '1,5,5,10', 100, out).returncode, 0)

    def test_roots_file(self):
        """A roots file with 4 roots for a prime is refused; with 3, it is read."""
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, 'r')
            for roots, code, err in (('0,1,2,3', 2, 'sieve: more than 3 roots for a prime in the roots file\n'),
                                     ('0,1,2', 0, '')):
                with open(out, 'w') as f:
                    f.write('# roots of F mod p, p <= 1000\n37: %s\n' % roots)
                r = run(*SIEVE + ('-roots', out, '-q0', 1009, '-q1', 1010))
                self.assertEqual((r.returncode, r.stderr), (code, err), roots)

    def test_special_q_2(self):
        """A special-q range below 3 is refused (q = 2 gave relations whose primes did not multiply to F(a, b)),
        given by -q0, in a sample, or on the server; [3, 5) is sieved."""
        for args, inp in ((('-q0', 2, '-q1', 3), None), (('-q0', 0, '-q1', 100, '-sample', 5), None),
                          (('-server',), '2 3\n')):
            r = subprocess.run([sieve.BIN] + [str(a) for a in SIEVE + args], input=inp, capture_output=True,
                               text=True, timeout=60)
            self.assertEqual((r.returncode, r.stderr), (2, 'sieve: special-q below 3\n'), args)
        r = run(*SIEVE + ('-q0', 3, '-q1', 5))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('# Total', r.stdout)

    def test_lim(self):
        """-lim 2^31 is refused (the walk's lattice reduction is in 32-bit signed integers); 2^31 - 1 is read."""
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, 'r')
            with open(out, 'w') as f:
                f.write('# roots of F mod p, p <= 2147483647\n37: 4\n2147483647: 1622492804,1655615748,1661103836\n')
            for lim, code, err in ((2 ** 31, 2, 'sieve: parameters out of range\n'), (2 ** 31 - 1, 0, '')):
                r = run('sieve', '-poly', '7,-5,3,30', '-lim', lim, '-lpb', 32, '-mfb', 32, '-N', 16, '-roots', out,
                        '-q0', 1009, '-q1', 1010)
                self.assertEqual((r.returncode, r.stderr), (code, err), lim)


class TestScaleProbe(unittest.TestCase):
    def test_small_q1(self):
        """The probe for SCALE below a small q1 (10: fewer than 4 roots in the 400 numbers below it) never passes
        isprime64 a number of 2^63 or more (it wrapped below 0); the build aborts if it does."""
        with open(SIEVE_C) as f:
            src = f.read()
        head = 'static int isprime64(uint64_t n) {'
        self.assertEqual(src.count(head), 1)
        with tempfile.TemporaryDirectory() as d:
            exe = build(d, 'sieve', src.replace(head, head + ' if (n >> 63) abort();'))
            for f in ('-2,0,0,1', '7,-5,3,30'):
                r = subprocess.run([exe, 'sieve', '-poly', f, '-lim', '1000', '-lpb', '14', '-mfb', '14', '-N', '16',
                                    '-q0', '3', '-q1', '10'], capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, (f, r.stderr))
                self.assertIn('# Total', r.stdout)


class TestServerStop(unittest.TestCase):
    def test_stop_once(self):
        """SIGUSR1 stops the slice it arrives in, not the next one too."""
        p = subprocess.Popen([sieve.BIN, 'sieve', '-poly', '7,-5,3,30', '-lim', '65536', '-lpb', '18', '-mfb', '18',
                              '-N', '20', '-server'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            def slice(a, b, stop):
                p.stdin.write('%d %d\n' % (a, b))
                p.stdin.flush()
                out = []
                for l in p.stdout:
                    if stop and not out:
                        p.send_signal(signal.SIGUSR1)       # after the first line: inside the slice
                    out.append(l)
                    if l == '# done\n':
                        return out
                self.fail('no "# done"')
            self.assertTrue(any(l.startswith('# stopped before special-q') for l in slice(100003, 10 ** 7, True)))
            out = slice(1009, 1031, False)
            self.assertFalse([l for l in out if l.startswith('# stopped')])
            self.assertGreater(sum(l[0] != '#' for l in out), 0)
        finally:
            p.stdin.close()
            p.wait(60)


# addvec of 2^30 ids from a read-only mapping: the size asked of malloc (it was computed in 32 bits: 0)
ADDVEC = r'''
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
static void *malloc_seen(size_t n) {
    if (n >> 32) { printf("malloc %%zu\n", n); exit(0); }
    return malloc(n);
}
#define malloc malloc_seen
#define main f2kernel_main
#include "%s"
#undef main
int main(void) {
    uint32_t n = 1u << 30, *ids = mmap(0, (size_t)n * 4, PROT_READ, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (ids == MAP_FAILED) return 1;
    addvec(ids, n);
    return 3;
}
'''


class TestF2kernel(unittest.TestCase):
    def test_addvec_size(self):
        """A vector of 2^30 row ids gets 2^32 bytes (in 32 bits it got 0, and memcpy overran it)."""
        with tempfile.TemporaryDirectory() as d:
            exe = build(d, 'addvec', ADDVEC % (linalg.KERNEL + '.c'))
            r = subprocess.run([exe], capture_output=True, text=True, timeout=60)
            self.assertEqual((r.returncode, r.stdout), (0, 'malloc %d\n' % 2 ** 32))

    def test_long_path(self):
        """An OUT whose OUT.tmp does not fit in 4096 bytes is refused, not truncated (OUT.t); one that fits is
        written."""
        with tempfile.TemporaryDirectory() as d:
            pool = os.path.join(d, 'pool')
            with open(pool, 'wb') as f:
                f.write(array.array('I', [1, 7, 0]).tobytes())         # one empty row, id 7
            out = os.path.join(d, 'out')
            r = subprocess.run([linalg.KERNEL, pool, './' * 2045 + out, '1', '1', '0'], capture_output=True,
                               text=True, timeout=60)
            self.assertEqual(r.returncode, 2)
            self.assertTrue(r.stderr.startswith('path too long: '), r.stderr)
            self.assertFalse(os.path.exists(out + '.t'))
            r = subprocess.run([linalg.KERNEL, pool, out, '1', '1', '0'], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            with open(out, 'rb') as f:
                self.assertEqual(array.array('I', f.read()).tolist(), [1, 1, 7])


# one record of f2elim's blocks on word 0 (K pivots, each row 0; row 1 updated by the combination M), replayed on word 1
REPLAY = r'''
#define main f2elim_main
#include "%s"
#undef main
int main(int argc, char **argv) {
    int k = atoi(argv[1]); uint64_t m = strtoull(argv[2], 0, 16), A[4] = {0, 0, 1, 0}, pm[64] = {0};
    uint32_t pr[64] = {0}, th = 0;
    Upd up[1] = {{1, m}};
    DW = 2; B0 = 0; B1 = 2;
    if (!(frec = tmpfile())) return 1;
    record(0, k, k, pr, pm, up, 1);
    replay(A, 2, up, 1, &th, (uint64_t)ftello(frec));
    printf("%%llx\n", (unsigned long long)A[3]);
    return 0;
}
'''


class TestF2elim(unittest.TestCase):
    def test_replay_combination(self):
        """A replayed record whose combination names a pivot it does not have (bit k or above of k pivots) is a bad
        record; with all 64 pivots every combination is one."""
        with tempfile.TemporaryDirectory() as d:
            exe = build(d, 'replay', REPLAY % (linalg.ENGINE + '.c'))
            for k, m, want in ((1, '1', (0, '1\n', '')), (2, '3', (0, '0\n', '')), (64, 'f' * 16, (0, '0\n', '')),
                               (1, '20', None), (2, '4', None), (0, '1', None), (63, '8' + '0' * 15, None)):
                r = subprocess.run([exe, str(k), m], capture_output=True, text=True, timeout=60)
                self.assertEqual((r.returncode, r.stdout, r.stderr),
                                 want or (2, '', 'f2elim: a bad record in a temporary file\n'), (k, m))


class TestLinalgBuild(unittest.TestCase):
    def test_threaded_clearing(self):
        """test_linalg's second build of check rank (TestF2.small) clears on the threads; the normal build does not,
        at this size."""
        import test_linalg
        T = test_linalg.TestF2
        T.setUpClass()
        try:
            rnd = random.Random(5)
            rows = [set(rnd.sample(range(300), 150)) for _ in range(120)]
            a = array.array('I', [len(rows), 300, 100, 0, len(rows)])
            for r in rows:
                a.append(len(r))
                a.extend(sorted(r))
            a.extend(range(len(rows)))
            got = {}
            for name, exe in (('small', T.small), ('normal', test_linalg.vsel.CHECK)):
                p = subprocess.run([exe, 'rank', '4'], input=a.tobytes(), capture_output=True, timeout=60)
                self.assertEqual(p.returncode, 0, p.stderr)
                got[name] = (p.stdout.split()[1], int(re.search(rb'threaded=(\d+)', p.stderr).group(1)))
            self.assertEqual(got['small'][0], got['normal'][0])
            self.assertGreater(got['small'][1], 0)
            self.assertEqual(got['normal'][1], 0)
        finally:
            T.tearDownClass()


if __name__ == '__main__':
    unittest.main()
