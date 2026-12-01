"""The estimates' and the budget's fixes: the 1 core-hour floor applies to any estimate, 0 included; a re-tune keeps
the first estimate and raises a default budget, never a given one; the trial's N supplies the relations, at the
distinct share its sample measures; the estimate has parts (the sieve, the checks, the fixed costs), and after a
check a default budget covers the checks still expected; the wall time counts the serial steps; the table's rates
are timed on this machine."""
import math, os, shutil, sys, tempfile, unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rankbound import runtime, selmer, sieve  # noqa: E402
from rankbound.messages import core_hours, duration  # noqa: E402
from test_scheduling import PRM846  # noqa: E402
from test_stopping import R, FakeRun  # noqa: E402


def tmpdir(test):
    d = tempfile.mkdtemp(prefix='rb-est-')
    test.addCleanup(shutil.rmtree, d, True)
    return d


def store(test, **run):
    st = runtime.RunStore(tmpdir(test))
    st.begin({'k': 1}, **run)
    return st


class TestBudgetFloor(unittest.TestCase):
    def test_floor(self):
        """An estimate that rounds to 0 (#5423, #263: no budget at all before) gets the floor; no estimate (the
        descent) and none given: no cap."""
        for est in (0.0, 1e-7, 4e-5):
            self.assertEqual(store(self).set_budget(est), runtime.BUDGET_FLOOR, est)
        self.assertIsNone(store(self).set_budget(None))
        self.assertEqual(store(self).set_budget(0.5), 1.5)

    def test_unrounded(self):
        """The sieve's estimate is the model's unrounded time: core_hours, rounded to 4 places, is 0 here."""
        prm = {'model': {'relations_needed': 1000, 'rate': 100.0, 'core_hours': 0.0}}
        self.assertAlmostEqual(sieve.sieve_estimate(prm), 10 / 3600 * sieve.SIEVE_MORE)
        self.assertEqual(sieve.sieve_estimate({'model': {'relations_needed': 0, 'rate': 0.0, 'core_hours': 0.0}}), 0)


class TestRetune(unittest.TestCase):
    def tune(self, d, h, lpb_min=None):
        """Job.tune with parameters whose estimate is h core-hours."""
        e = {'sieve': h, 'checks': 0.0, 'fixed': 0.0, 'total': h}
        with mock.patch.object(selmer.fld, 'load', lambda d: {}), \
                mock.patch.object(selmer.sieve, 'tune', lambda d, F, lpb_min=None: {'lpb0': lpb_min}), \
                mock.patch.object(selmer.sieve, 'estimate', lambda prm, cores=1: e):
            return selmer.Job(d).tune(lpb_min=lpb_min)

    def test_default_raised(self):
        """A re-tune records the new estimate, keeps the first (estimate_first) and raises a default budget to 3x
        the new estimate; a smaller new estimate never lowers it.  Before, the budget stayed 3x the first."""
        st = store(self)
        self.tune(st.dir, 2.0)
        self.assertEqual(st.set_budget(2.0), 6.0)
        self.tune(st.dir, 5.0, lpb_min=24)
        d = st.info()
        self.assertEqual((d['estimate_first'], d['estimate'], d['budget_core_hours'], d['budget_given']),
                         (2.0, 5.0, 15.0, False))
        self.tune(st.dir, 1.0, lpb_min=26)
        self.assertEqual((st.info()['estimate_first'], st.info()['budget_core_hours']), (2.0, 15.0))

    def test_given_kept(self):
        """A given --budget is never changed by a re-tune."""
        st = store(self)
        self.tune(st.dir, 2.0)
        self.assertEqual(st.set_budget(2.0, 4.0), 4.0)
        self.tune(st.dir, 5.0, lpb_min=24)
        self.assertEqual((st.info()['budget_core_hours'], st.info()['estimate_first']), (4.0, 2.0))

    def test_old_folder(self):
        """A run.json from before budget_given and estimate_first: its budget is the default if it is 3x its
        estimate (at least the floor), else taken as given; its estimate is the first."""
        st = store(self, estimate=2.0, budget_core_hours=6.0)
        self.tune(st.dir, 5.0, lpb_min=24)
        self.assertEqual((st.info()['budget_core_hours'], st.info()['estimate_first']), (15.0, 2.0))
        st = store(self, estimate=2.0, budget_core_hours=30.0)        # --budget 30
        self.tune(st.dir, 50.0, lpb_min=24)
        self.assertEqual((st.info()['budget_core_hours'], st.info()['budget_given']), (30.0, True))
        st = store(self, estimate=1e-4, budget_core_hours=1.0)        # the floor
        self.assertTrue(runtime.budget_default(st.info()))

    def test_meter_sees_it(self):
        """The run's Meter has the raised budget at once, not at its next write to run.json."""
        st = store(self)
        st.set_budget(2.0)
        with runtime.metered(st) as m:
            self.tune(st.dir, 5.0, lpb_min=24)
            self.assertEqual(m.budget, 15.0)


# #7333's trial on the HPC (11-27): relations and CPU seconds per special-q at (lpb, N); the distinct shares are its
# sample's on the laptop (dup.py, 11-27)
T7333 = {(20, 21): (2.125, 0.01075, 0.609), (20, 23): (5.2, 0.0275, 0.62), (20, 25): (12.25, 0.096, 0.62),
         (22, 23): (31.95, 0.041, 0.65), (24, 23): (142.625, 0.08225, 0.71)}


class TestSupply(unittest.TestCase):
    def test_distinct_share(self):
        """The mean of 1/k over the sample's relations, k its primes in the band [lo, hi) (a repeated prime once);
        None below DISTINCT_MIN relations."""
        rel = lambda *ps: '1,2:%s:' % ','.join('%x' % p for p in ps)
        out = '\n'.join(['# Total cpu time 1.00s'] + [rel(3, 1100)] * 10 + [rel(1100, 1100, 1500)] * 10 +
                        [rel(1030, 1100, 1500, 4096)] * 10)
        self.assertAlmostEqual(sieve.distinct_share(out, 1024, 2048), round((10 + 5 + 10 / 3) / 30, 3))
        self.assertIsNone(sieve.distinct_share(rel(1100), 1024, 2048))

    def trial(self, distinct=True):
        def rate(T, prm, nq=10):
            rq, sq, share = T7333[prm['lpb0'], prm['N']]
            return {'rate': rq / sq, 'sec_per_q': sq, 'rels_per_q': rq, 'distinct': share if distinct else None}
        F = {'GB': 2 ** 17 + 1, 'log2_skew': 2.0, 'poly': [7, -5, 3, 2]}
        with mock.patch.object(sieve.Trial, 'rate', rate), tempfile.TemporaryDirectory() as d:
            return sieve.trial_params(d, F, 22, 2.0)

    def test_7333(self):
        """#7333: lpb 20, where N 21 is fastest but its 2.1 relations per special-q supply 0.82 of the relations
        needed at the measured share; N 23 supplies 2.0 and is chosen.  At the 0.9 assumed N 21 was supplied (1.21),
        was chosen, and the run dried up at G 22."""
        prm = self.trial()
        self.assertEqual((prm['lpb0'], prm['N']), (20, 23))
        self.assertGreaterEqual(prm['model']['supply'], sieve.SUPPLY_MIN)
        self.assertEqual(prm['model']['distinct'], 0.62)
        old = self.trial(distinct=False)
        self.assertEqual((old['lpb0'], old['N'], old['model']['supply']), (20, 21, 1.21))


# #634's checks on 32 cores (HPC, 11-27): the purge, the untrimmed solve given up as too dense, then trimmed solves
# with G stuck at 21 above the characters' 20
H634 = [dict(relations=803963, excess=-16939, solve_s=1.1, threads=32, check_ch=0.009778, cost_ch=2.486756),
        dict(relations=844910, excess=14435, solve_s=24.8, threads=32, check_ch=0.220444, cost_ch=2.837647),
        dict(relations=844910, excess=14435, bound=21, lb=20, solve_s=385.7, threads=32, check_ch=3.428444,
             cost_ch=6.266091),
        dict(relations=1015488, excess=156746, bound=21, lb=20, solve_s=309.5, threads=32, check_ch=2.751111,
             cost_ch=9.615744),
        dict(relations=1221149, excess=343072, bound=21, lb=20, solve_s=278.1, threads=32, check_ch=2.472,
             cost_ch=12.952319),
        dict(relations=1466654, excess=576022, bound=21, lb=20, solve_s=340.8, threads=32, check_ch=3.029333,
             cost_ch=17.202218)]


class TestParts(unittest.TestCase):
    def test_parts(self):
        """The estimate's parts add up; the checks scale with the cores they hold; trial and fixed costs are
        counted."""
        prm = dict(PRM846, trial={'cpu_s': 8.6, 'wall_s': 13.0})
        a, b = sieve.estimate(prm, 16), sieve.estimate(prm, 32)
        self.assertAlmostEqual(a['total'], a['sieve'] + a['checks'] + a['fixed'])
        self.assertAlmostEqual(a['sieve'], sieve.sieve_estimate(prm))
        self.assertAlmostEqual(b['checks'], 2 * a['checks'])
        self.assertAlmostEqual(a['fixed'], (8.6 + sieve.FIXED_CPU_S) / 3600)
        self.assertEqual(sieve.estimate({'model': {'relations_needed': 0, 'rate': 0.0, 'core_hours': 0.0}})['checks'], 0)

    def test_wall(self):
        """The wall time: the trial, the sieve over the cores, the checks (not over the cores) and the fixed steps.
        #7333 on 16 cores read 45 s (its core-hours over the cores) and took 251 s; #846 took 392 s."""
        prm = dict(PRM846, trial={'cpu_s': 8.6, 'wall_s': 13.0})
        a, b = sieve.estimate(prm, 16), sieve.estimate(prm, 32)
        self.assertAlmostEqual(a['wall_s'] - b['wall_s'], a['sieve'] * 3600 / 32)
        self.assertTrue(392 / 1.5 <= a['wall_s'] <= 392 * 1.5, a)
        p7333 = {'model': {'relations_needed': 60992, 'rate': 177.9, 'core_hours': 0.0952},
                 'trial': {'cpu_s': 12.9, 'wall_s': 17.5}}
        e = sieve.estimate(p7333, 16)
        self.assertGreater(e['wall_s'], 2 * e['total'] * 3600 / 16)
        self.assertGreater(e['wall_s'], 100)

    def test_message(self):
        """--estimate says the sieve's core-hours, then the whole run's with its checks and its wall time."""
        prm = dict(PRM846, trial={'cpu_s': 8.6, 'wall_s': 13.0})
        J = selmer.Job(tmpdir(self))
        curve = mock.Mock()
        curve.name = 'curve846'
        with mock.patch.object(J, 'prepare', lambda *a: None), mock.patch.object(J, 'logging', mock.MagicMock()), \
                mock.patch.object(selmer.sieve.State, 'params', lambda S: prm), \
                self.assertLogs('rankbound', 'INFO') as log:
            h = J.estimate(curve, cores=16)
        e = sieve.estimate(prm, 16)
        self.assertEqual(h, e['total'])
        self.assertIn('Sieving for relations should take about %s, and the run, with %s of checks, about %s in all, '
                      '%s on 16 cores.' % (core_hours(e['sieve']), core_hours(e['checks']), core_hours(e['total']),
                                          duration(e['wall_s'])), log.output[-1])

    def test_job_records(self):
        """run.json holds the total as the estimate, and its parts."""
        st = store(self)
        with mock.patch.object(selmer.fld, 'load', lambda d: {}), \
                mock.patch.object(selmer.sieve, 'tune', lambda d, F, lpb_min=None: dict(PRM846)):
            J = selmer.Job(st.dir)
            J.cores = 16
            J.tune()
        e, d = sieve.estimate(PRM846, 16), st.info()
        self.assertEqual((d['estimate'], d['estimate_first']), (round(e['total'], 4),) * 2)
        self.assertEqual(d['estimate_parts'], {k: round(e[k], 4) for k in ('sieve', 'checks', 'fixed')})


class TestChecksAhead(unittest.TestCase):
    def test_634(self):
        """#634: after each check with a bound, the checks until the give-up rule (3x the cost when G = 21 was first
        reached: 18.8) could stop it, at the last check's cost scaled by the square of the relations: two checks
        after the first, one after the last.  The default budget from its estimate (23.6 at 32 cores) covers that
        (it spent 13.9 core-hours to its fourth); 3x the sieve alone was 10.9."""
        sieve_ch = lambda k: H634[k - 1]['cost_ch'] - sum(x['check_ch'] for x in H634[:k])
        self.assertIsNone(sieve.budget_ahead(H634[:2], 32, sieve_ch(2)))        # no bound yet
        ahead = [sieve.budget_ahead(H634[:k], 32, sieve_ch(k)) for k in range(3, 7)]
        c3 = (24.8 + 385.7) * 32 / 3600
        two = 0.2 * sieve_ch(3) + c3 * 1.44 + 0.24 * sieve_ch(3) + c3 * 1.44 ** 2 + sieve.FIXED_CPU_S / 3600
        self.assertAlmostEqual(ahead[0], two, places=6)
        c6 = 340.8 * 32 / 3600
        self.assertAlmostEqual(ahead[3], 0.2 * sieve_ch(6) + c6 * 1.44 + sieve.FIXED_CPU_S / 3600, places=6)
        prm = {'model': {'relations_needed': 801123, 'rate': 123.0, 'core_hours': 1.8095}, 'trial': {'cpu_s': 10.8}}
        start = runtime.RunStore.default_budget(sieve.estimate(prm, 32)['total'])
        self.assertAlmostEqual(start, 23.6, places=1)
        self.assertGreater(start, max(H634[k - 1]['cost_ch'] + a for k, a in zip(range(3, 7), ahead)))

    def test_raise(self):
        """A default budget is raised, never lowered, at most BUDGET_MAX times its start (3x the estimate); a given
        one is never raised."""
        st = store(self)
        st.set_budget(2.0)
        self.assertEqual(st.raise_budget(4.0), 6.0)
        self.assertEqual(st.raise_budget(20.0), 20.0)
        self.assertEqual(st.raise_budget(1e6), runtime.BUDGET_MAX * 6.0)
        st = store(self)
        st.set_budget(2.0, 3.0)
        self.assertEqual(st.raise_budget(20.0), 3.0)


class TestBudgetRun(FakeRun, unittest.TestCase):
    """sieve_run with a stand-in siever and checks of 1 core-hour each (a CPU clock that the checks move)."""

    def run_budget(self, given=None):
        st = runtime.RunStore(self.d)
        st.begin({'k': 1})
        st.set_budget(0.4, given)                   # default: max(3 x 0.4, 1) = 1.2 core-hours
        clock = [0.0]
        self.nxt = R                                # a check after every slice

        def answer(V, dry):
            clock[0] += 3600.0
            V.sieve_ch = 0.0
            V.hist.append(dict(relations=V.nrel, rows=1, excess=1, bound=5, lb=4, solve_s=3600.0, threads=1,
                               check_ch=1.0, cost_ch=float(len(V.hist) + 1)))
            return 'plateau' if dry else None
        self.answer = answer
        meter = runtime.Meter(st, cpu=lambda: clock[0])
        try:
            with self.assertLogs('rankbound', 'INFO'):
                out = jobs_run(self.d, meter)
        finally:
            meter.close()
        return out, len(self.checks), self.S.stop_record().get('budget_core_hours')

    def test_default(self):
        """A default budget of 1.2 core-hours is raised after each check to cover those ahead, so checks of 1
        core-hour run on; it stops at BUDGET_MAX x 1.2 (12 core-hours, after 12 checks).  Before, the first
        check's 1 core-hour and the second ended it ('budget' at 1.2)."""
        self.assertEqual(self.run_budget(), ('budget', 12, runtime.BUDGET_MAX * 1.2))

    def test_given(self):
        """--budget 1.2: the same run stops after its second check, as before."""
        self.assertEqual(self.run_budget(given=1.2), ('budget', 2, 1.2))


class TestTableTimed(unittest.TestCase):
    F = {'GB': 13004, 'ns': 1577, 'log2_skew': 2.0, 'log2_dK': 46.5 / math.log10(2), 'poly': [7, -5, 3, 2]}

    def test_timed(self):
        """The table route's model takes the rates timed here (#212 on the laptop: 0.005 s and 234 relations per
        special-q against the table's 0.009 s and 180), at the table's lpb and N; without a relation, or if the
        siever fails, the table's rates stand."""
        for t, want in (({'rate': 46800.0, 'sec_per_q': 0.005, 'rels_per_q': 234.0, 'pairs': 40}, (234.0, 0.005)),
                        ({'rate': 0.0, 'sec_per_q': 0.005, 'rels_per_q': 0.0, 'pairs': 40}, (2000, 0.010)),
                        (RuntimeError('sieve failed'), (2000, 0.010))):
            def rate(T, prm, nq=10, t=t):
                self.assertEqual((prm['lpb0'], prm['N']), (16, 21))
                T.cpu += 0.2
                if isinstance(t, Exception):
                    raise t
                return t
            with mock.patch.object(sieve.Trial, 'rate', rate), tempfile.TemporaryDirectory() as d:
                prm = sieve.table_params(self.F, d)
            self.assertEqual((prm['model']['rels_per_q'], prm['model']['sec_per_q']), want)
            self.assertEqual((prm['polys']['F']['sec_per_q'], prm['trial']['table'], prm['trial']['cpu_s']),
                             (want[1], True, 0.2))
        self.assertEqual(sieve.table_params(self.F)['model']['sec_per_q'], 0.010)     # no folder: no timing


def jobs_run(d, meter):
    return sieve.sieve_run(d, jobs=1, budget=runtime.Budget(), meter=meter)[0]


if __name__ == '__main__':
    unittest.main()
