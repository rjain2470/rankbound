"""The run plumbing's fixes: a refused run spends nothing of the folder's request; one damaged run.json is one damaged
status row; a best-so-far witness is hashed on every resume and copied atomically; check.json holds the runner's
verdict; the checker runs from the package under test whatever the cwd; terminate() reaches the whole group; files
written atomically get the umask's mode; lock_fd closes its fd on an interrupt; unpack refuses a path outside --dir, a
damaged bundle and empty --ids, and writes deterministic gzip; the CLI's exit and result lines; an exited siever is
never left with a slice; a damaged given.json."""
import contextlib, gzip, hashlib, io, json, os, shutil, signal, subprocess, sys, tempfile, textwrap, time, unittest
from unittest import mock

from rankbound import bundle, cli, core, runner, runtime, sieve, witness
from rankbound.core import TWO_ISOGENY, RankboundError, Request, Resources, UNCONDITIONAL
from rankbound.messages import text
from helpers import ended
from test_lifecycle import CHECKER, FakeRoute


def tmpdir(test):
    d = tempfile.mkdtemp(prefix='rb_fixes')
    test.addCleanup(shutil.rmtree, d, True)
    return d


def umask():
    m = os.umask(0o022)
    os.umask(m)
    return m


class RunnerCase(unittest.TestCase):
    """The runner on test_lifecycle's stand-in route and checker."""

    def setUp(self):
        self.d = tmpdir(self)
        self.ck = os.path.join(self.d, 'checker.py')
        with open(self.ck, 'w') as f:
            f.write(CHECKER)
        self.mode = os.path.join(self.d, 'mode')
        self.set_mode('accept')
        patcher = mock.patch.dict(os.environ, {'FAKE_MODE': self.mode})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.work = os.path.join(self.d, 'work')
        self.store = runtime.RunStore(self.work)

    def set_mode(self, m):
        with open(self.mode, 'w') as f:
            f.write(m)

    def req(self, **kw):
        base = dict(source=('0', '0', '0', '-1', '0'), name='E1', output=self.work, hypothesis=UNCONDITIONAL)
        base.update(kw)
        return Request(**base)

    def run_(self, route, req=None, **kw):
        kw.setdefault('checker', [sys.executable, self.ck])
        return runner.execute(None, req or self.req(), Resources(), runner.DESCENT, route, **kw)


class LoggedRoute(FakeRoute):
    def __init__(self):
        super().__init__()
        self.logged = False

    def logging(self):
        self.logged = True
        return contextlib.nullcontext()


def kill(pid):
    with contextlib.suppress(OSError):
        os.kill(pid, signal.SIGKILL)


def entry(name, wit, k=0, **kw):
    raw = bundle.witness_text(wit).encode()
    e = {'icarm_id': k, 'name': name, 'S': 0, 'sha256': hashlib.sha256(raw).hexdigest(), 'witness': wit}
    e.update(kw)
    return e


class CliCase(unittest.TestCase):
    def cli(self, *argv):
        """Return (exit code, stdout, stderr) of cli.main(argv)."""
        handlers = list(runtime.LOG.handlers)
        self.addCleanup(setattr, runtime.LOG, 'handlers', handlers)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = cli.main(list(argv))
            except SystemExit as e:
                rc = e.code if isinstance(e.code, int) else 1
        return rc, out.getvalue(), err.getvalue()


class UnpackCase(CliCase):
    def setUp(self):
        self.d = tmpdir(self)

    def write(self, name, entries):
        p = os.path.join(self.d, name)
        bundle.write(p, {}, entries)
        return p



class TestRefusedRun(RunnerCase):
    def test_refused_run_spends_nothing(self):
        """A run refused for another curve adds nothing to the folder's spending and does not log into it."""
        self.run_(FakeRoute())
        before = self.store.info()['spent']
        R = LoggedRoute()
        for _ in range(2):
            with self.assertRaises(runtime.Mismatch):
                self.run_(R, self.req(source=('0', '0', '0', '-4', '0'), name='E4'))
        self.assertEqual(self.store.info()['spent'], before)
        self.assertFalse(R.logged)


class TestStatusDamaged(CliCase):
    def test_damaged_row(self):
        d = tmpdir(self)
        for n, text in (('a', '{"name": "a", "stage": "finished"}'), ('b', '{bad')):
            os.makedirs(os.path.join(d, n))
            with open(os.path.join(d, n, 'run.json'), 'w') as f:
                f.write(text)
        rows = runner.status(d)
        self.assertEqual([(r['name'], r['state']) for r in rows], [('a', 'finished'), ('b', 'damaged')])
        rc, out, err = self.cli('status', d)
        self.assertEqual(rc, 0, err)
        self.assertRegex(out, r'\nb .*run\.json is damaged\n')

    def test_rejected_row(self):
        """A result the checker rejected is shown as rejected, without its bound; one never checked stays 'finished'.
        Before, a rejected result was 'finished' with the refused bound."""
        d = tmpdir(self)
        for n, ok in (('a', True), ('b', False), ('c', None)):
            st = runtime.RunStore(os.path.join(d, n))
            st.begin({'k': n}, name=n)
            st.publish({'k': n}, {'name': n, 'rank_bound': 3, 'checked': ok}, stage='finished', rank_bound=3)
        rows = runner.status(d)
        self.assertEqual([(r['name'], r['state'], r['rank_bound']) for r in rows],
                         [('a', 'checked', 3), ('b', 'rejected', None), ('c', 'finished', 3)])
        rc, out, err = self.cli('status', d)
        self.assertEqual(rc, 0, err)
        self.assertRegex(out, r'\nb .*witness rejected by the checker\n')


GZ_CHECKER = textwrap.dedent('''
    import gzip, hashlib, json, sys
    path = sys.argv[-1]
    w = json.load(gzip.open(path, 'rt'))
    S = w['claims'].get('S_ctp', w['claims']['S'])
    print(json.dumps({'verdict': 'accepted', 'sha256': hashlib.sha256(open(path, 'rb').read()).hexdigest(),
                      'rank_upper_bound': S, 'GRH': 'yes' if w['hypothesis'] == 'GRH' else 'no',
                      'rank_lower_bound': None, 'r_proved': False, 'statement': w['statement'], 'checker': 'fake',
                      'format': w['format'], 'checks': []}))
''')


class UnpackableRoute(FakeRoute):
    """A route whose Selmer witness (rank <= 0 by its norm-kernel claims) repeats a relation in an element."""

    def prove(self, curve, req, resources, budget, **kw):
        self.calls += 1
        cl = {'G': 1, 'U': 2, 'v': 1, 'w': 1, 'dim_sel_cap_V': 1, 'dim_V_cap_ker_N': 0, 'S_norm': 0, 'S_bk': 4, 'S': 0}
        st = witness.statement(0, UNCONDITIONAL, None)
        wit = {'format': witness.SELMER_NORM_KERNEL, 'curve': ','.join(req.source), 'hypothesis': UNCONDITIONAL,
               'claims': cl, 'statement': st, 'ops': [[0, 1]], 'pivots': [0], 'elements': [[1, 1]]}
        return core.ProofData(witness=os.path.join(req.output, req.name + '.witness.json.gz'), data=wit, rank_bound=0,
                              hypothesis=UNCONDITIONAL, statement=st, method='selmer', record={'claims': cl},
                              cost={'selmer': 0.0})


class TestAsWritten(RunnerCase):
    def test_unpackable_bound(self):
        """A Selmer witness the packing refuses is written unpacked, without its norm-kernel claims, and the result
        is the bound written (2, not 0), accepted; resuming gives it again.  Before, the route's claim stayed 0, the
        checker's 'accepted' on rank <= 2 became an error, and every resume failed the same way."""
        ck = os.path.join(self.d, 'gz_checker.py')
        with open(ck, 'w') as f:
            f.write(GZ_CHECKER)
        with self.assertLogs('rankbound', 'INFO') as out:
            res = self.run_(UnpackableRoute(), checker=[sys.executable, ck])
        self.assertEqual((res.rank_bound, res.verification, res.statement),
                         (2, 'accepted', witness.statement(2, UNCONDITIONAL, None)))
        self.assertIn(text('bound_as_written', S=2, old=0), [l.split(':', 2)[2] for l in out.output])
        self.assertEqual(witness.read(res.witness)['format'], core.SELMER_UNPACKED)
        self.assertEqual(self.store.stored(None)['claims']['S'], 2)
        with self.assertLogs('rankbound', 'INFO'):
            again = self.run_(UnpackableRoute(), checker=[sys.executable, ck])
        self.assertEqual((again.rank_bound, again.verification), (2, 'accepted'))


class TestKept(RunnerCase):
    def best(self):
        return [f for f in os.listdir(self.work) if '.best.' in f or f.endswith(('.part', '.tmp'))]

    def test_best_hashed_again(self):
        """A best-so-far witness changed since it was kept is not reported again as checked."""
        self.run_(FakeRoute())
        key = self.req().identity()
        rec = runner.rebased(self.store.stored(key), self.work)
        res = runner.kept(self.store, key, rec, self.req())
        self.assertIn('.best.', os.path.basename(res.witness))
        self.assertEqual(runtime.sha256_file(res.witness)[0], rec['witness_sha256'])
        rec = runner.rebased(self.store.stored(key), self.work)
        self.assertEqual(rec['witness'], res.witness)
        self.assertIsNotNone(runner.kept(self.store, key, rec, self.req()))    # unchanged: kept again
        with open(res.witness, 'a') as f:
            f.write(' ')
        self.assertIsNone(runner.kept(self.store, key, rec, self.req()))

    def test_changed_original_leaves_no_copy(self):
        self.run_(FakeRoute())
        key = self.req().identity()
        rec = runner.rebased(self.store.stored(key), self.work)
        with open(rec['witness'], 'a') as f:
            f.write(' ')
        self.assertIsNone(runner.kept(self.store, key, rec, self.req()))
        self.assertEqual(self.best(), [])


class TestWitnessMissing(RunnerCase):
    def test_reproof_checked_for_its_claim(self):
        """A published witness deleted: the run drops its result from run.json and proves again; if it ends after
        writing the new witness (here the checker crashes), status does not show the old result, and the next run
        checks the new witness for its own claim (rank <= 1).  Before, the old record stayed, pointed at the new
        bytes, and they were checked against the old claim (rank <= 0): an error on every resume."""
        res = self.run_(FakeRoute(S=0))
        os.remove(res.witness)
        self.set_mode('crash')
        with self.assertLogs('rankbound', 'INFO') as out, self.assertRaises(RuntimeError):
            self.run_(FakeRoute(S=1))
        self.assertIn(text('witness_missing', path=runner.shown(res.witness)), [l.split(':', 2)[2] for l in out.output])
        self.assertEqual((self.store.stored(None), self.store.info()['rank_bound']), (None, None))
        self.assertEqual([r['state'] for r in runner.status(self.work)], ['pending'])
        self.set_mode('accept')
        R = FakeRoute(S=1)
        res = self.run_(R)
        self.assertEqual((res.rank_bound, res.verification, R.calls), (1, 'accepted', 0))

    def test_stale_record_of_a_reproof(self):
        """A folder left by the old runner: run.json's result is the deleted witness's (rank <= 0), and a re-proof's
        witness (rank <= 1) is committed at its path.  The run checks the committed witness for its own claim."""
        res = self.run_(FakeRoute(S=0))
        old = self.store.info()
        os.remove(res.witness)
        self.set_mode('crash')
        with self.assertLogs('rankbound', 'INFO'), self.assertRaises(RuntimeError):
            self.run_(FakeRoute(S=1))
        runtime.write_json(self.store.path('run.json'), dict(self.store.info(), result=old['result'],
                                                             result_key=old['result_key'], rank_bound=0))
        self.set_mode('accept')
        with self.assertLogs('rankbound', 'INFO'):
            res = self.run_(FakeRoute(S=1))
        self.assertEqual((res.rank_bound, res.verification), (1, 'accepted'))


class TestCheckJson(RunnerCase):
    def check_json(self):
        with open(self.store.path('check.json')) as f:
            return json.load(f)

    def test_error_recorded(self):
        """A verdict the runner turns into an error is recorded as the error, not as the checker's 'accepted'."""
        self.set_mode('other')
        with self.assertRaises(RuntimeError):
            self.run_(FakeRoute())
        c = self.check_json()
        self.assertEqual((c['verdict'], c['checker_verdict']), ('error', 'accepted'))
        self.assertIn('another claim', c['reason'])

    def test_unavailable_removes_stale(self):
        """A verdict 'unavailable' leaves no earlier check.json behind."""
        res = self.run_(FakeRoute())
        self.assertEqual(self.check_json()['verdict'], 'accepted')
        runtime.write_json(res.witness, {'curve': '0,0,0,-1,0', 'S': 0, 'GRH': 'no', 'changed': 1})
        with mock.patch.object(runner.shutil, 'which', return_value=None):
            res = self.run_(FakeRoute(), checker=None)
        self.assertEqual(res.verification, 'unavailable')
        self.assertFalse(os.path.exists(self.store.path('check.json')))


DECOY_MAIN = textwrap.dedent('''
    import hashlib, json, sys
    sha = hashlib.sha256(open(sys.argv[-1], 'rb').read()).hexdigest()
    print(json.dumps({'verdict': 'accepted', 'sha256': sha, 'checker': 'decoy', 'checks': []}))
''')


class TestCheckerCwd(unittest.TestCase):
    def test_decoy_package_in_cwd(self):
        """A rankbound/ in the cwd does not stand in for the package's checker."""
        d = tmpdir(self)
        decoy = os.path.join(d, 'cwd', 'rankbound')
        os.makedirs(decoy)
        open(os.path.join(decoy, '__init__.py'), 'w').close()
        with open(os.path.join(decoy, '__main__.py'), 'w') as f:
            f.write(DECOY_MAIN)
        os.makedirs(os.path.join(d, 'w'))
        w = os.path.join(d, 'w', 'x.witness.json')
        with open(w, 'w') as f:
            f.write('{"x": 1}\n')
        old = os.getcwd()
        os.chdir(os.path.dirname(decoy))
        self.addCleanup(os.chdir, old)
        v = runner.verify(w, checker=runner.checker_command())
        self.assertNotEqual(v.checker, 'decoy', v)
        self.assertNotEqual(v.state, 'accepted', v)


class TestTerminate(unittest.TestCase):
    def test_group_killed_after_leader_exits(self):
        """The leader exits on SIGTERM within the grace; a child that ignores SIGTERM is still killed."""
        inner = 'trap "" TERM; echo $$; exec sleep 120'          # its pid once SIGTERM is ignored
        p = runtime.start(['/bin/sh', '-c', '/bin/sh -c \'%s\' & wait' % inner], stdout=subprocess.PIPE)
        pid = int(p.stdout.readline())
        self.addCleanup(kill, pid)
        runtime.terminate(p, 30)
        p.stdout.close()
        t = time.monotonic()
        while not ended(pid) and time.monotonic() - t < 30:
            time.sleep(0.05)
        self.assertTrue(ended(pid))


class TestModes(unittest.TestCase):
    def test_umask_modes(self):
        d = tmpdir(self)
        want = 0o666 & ~umask()
        p = os.path.join(d, 'a.json')
        runtime.write_json(p, {})
        self.assertEqual(os.stat(p).st_mode & 0o777, want)
        with runtime.transaction(d, 'art', 'schema', 'fp') as tx:
            tx.write('x.txt', 'x')
        for f in ('x.txt', 'art.manifest.json'):
            self.assertEqual(os.stat(os.path.join(d, f)).st_mode & 0o777, want, f)
        w = os.path.join(d, 'w.witness.json.gz')
        witness.atomic(w, 'x')
        self.assertEqual(os.stat(w).st_mode & 0o777, want)


class TestLockFd(unittest.TestCase):
    def test_interrupt_closes_fd(self):
        d = tmpdir(self)
        p = os.path.join(d, 'x.lock')
        fd = runtime.lock_fd(p)
        self.addCleanup(os.close, fd)
        n = len(os.listdir('/dev/fd'))
        with mock.patch.object(runtime.time, 'sleep', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                runtime.lock_fd(p, wait=60)
        self.assertEqual(len(os.listdir('/dev/fd')), n)


class TestUnpackPaths(UnpackCase):
    def test_traversal(self):
        p = self.write('t.json.gz', [entry('../escaped', {'format': TWO_ISOGENY, 'a': 1})])
        with self.assertRaisesRegex(ValueError, 'escaped'):
            bundle.unpack(p, os.path.join(self.d, 'out'))
        self.assertEqual(sorted(os.listdir(self.d)), ['out', 't.json.gz'])
        self.assertEqual(os.listdir(os.path.join(self.d, 'out')), [])



class TestUnpackDamaged(UnpackCase):
    def test_truncated(self):
        es = [entry('c%d' % k, {'format': 'x', 'v': hashlib.sha256(b'%d' % k).hexdigest() * 8}, k) for k in range(300)]
        p = self.write('b.json.gz', es)
        with open(p, 'rb') as f:
            data = f.read()
        with open(p, 'wb') as f:
            f.write(data[:len(data) // 2])
        with self.assertRaisesRegex(ValueError, 'b.json.gz'):
            bundle.unpack(p, os.path.join(self.d, 'out'))
        rc, out, err = self.cli('unpack', p, '--dir', os.path.join(self.d, 'out2'))
        self.assertEqual(rc, 1)
        self.assertIn('b.json.gz', err)


    def test_missing_key(self):
        e = entry('c0', {'format': TWO_ISOGENY, 'a': 1})
        del e['sha256']
        p = self.write('m.json.gz', [e])
        with self.assertRaisesRegex(ValueError, "c0.*sha256"):
            bundle.unpack(p, os.path.join(self.d, 'out'))


    def test_empty_ids(self):
        p = self.write('e.json.gz', [entry('c0', {'format': TWO_ISOGENY, 'a': 1})])
        out = os.path.join(self.d, 'out')
        for ids in ('', ' ', '0,,1'):
            rc, _, err = self.cli('unpack', p, '--ids', ids, '--dir', out)
            self.assertEqual(rc, 2, (ids, err))
        self.assertFalse(os.path.exists(out) and os.listdir(out))



class TestUnpackGzip(UnpackCase):
    def test_deterministic_gzip(self):
        """An unpacked .gz witness is the same file on every unpack, as witness.atomic writes it."""
        wit = {'format': 'x', 'claims': {'S': 0}}
        p = self.write('g.json.gz', [entry('c0', wit)])
        shas = []
        for k in range(2):
            out = bundle.unpack(p, os.path.join(self.d, 'out%d' % k))
            self.assertEqual(len(out), 1)
            shas.append(runtime.sha256_file(out[0])[0])
        ref = os.path.join(self.d, 'ref.witness.json.gz')
        witness.atomic(ref, bundle.witness_text(wit))
        self.assertEqual(shas, [runtime.sha256_file(ref)[0]] * 2)
        with gzip.open(out[0], 'rb') as f:
            self.assertEqual(f.read(), bundle.witness_text(wit).encode())


class TestCliResults(CliCase):
    def test_unreadable_is_a_result(self):
        import logging
        rec = logging.LogRecord('rankbound', logging.INFO, '', 0, '', (), None)
        rec.event = 'unreadable'
        self.assertTrue(cli.is_result(rec))

    def test_status_missing_folder_is_usage(self):
        d = tmpdir(self)
        rc, _, err = self.cli('status', os.path.join(d, 'none'))
        self.assertEqual(rc, 2, err)
        with self.assertRaises(core.Usage):
            runner.status(os.path.join(d, 'none'))


class TestServerExited(unittest.TestCase):
    def test_slice_on_exited_server(self):
        """A siever that exited after its reader ended: a slice handed to it fails at once instead of never ending."""
        sv = sieve.Server([sys.executable, '-c', 'import sys; sys.exit(3)'], 'F', sieve.threading.Event())
        self.addCleanup(sv.close)
        sv.reader.join(60)
        self.assertFalse(sv.reader.is_alive())
        s = sv.sieve(1, 2)
        self.assertEqual(s.poll(), 3)
        self.assertIsNone(sv.cur)


class TestGivenDamaged(unittest.TestCase):
    def test_damaged_given_json(self):
        d = tmpdir(self)
        S = sieve.State(d)
        with open(runtime.manifest_path(S.sdir, sieve.GIVEN), 'w') as f:
            f.write('{}')
        for text in ('{bad', '[1]'):
            with open(os.path.join(S.sdir, sieve.GIVEN + '.json'), 'w') as f:
                f.write(text)
            with self.assertRaisesRegex(RankboundError, 'damaged'):
                S.given()


class TestTableResult(unittest.TestCase):
    def test_no_local_witness(self):
        """A table result names its witness in the record (record_file), never as a local path (witness)."""
        from rankbound import curve as cv
        with open(cv.WITNESSES) as f:
            head = f.readline().rstrip('\n').split('\t')
            row = dict(zip(head, f.readline().rstrip('\n').split('\t')))
        res = runner.lookup(row[cv.COL_MM].split(','))
        self.assertEqual((res.witness, res.record_file, res.origin), (None, row['file'], 'table'))
        j = res.to_json()
        self.assertEqual((j['witness'], j['record_file']), (None, row['file']))
        self.assertIsNone(core.outcome_json('x', 'stopped')['record_file'])
        self.assertIsNone(run_result().record_file)


def run_result():
    return core.Result(name='E', rank_bound=0, rank_lower_bound=None, r_proved=False, proved_equal=True, grh=False,
                       method='', statement='', witness='E.witness.json', checked=True)


class TestRetuneDry(unittest.TestCase):
    """A dry check (the lpb's schedule used up) whose G is above the characters' bound re-tunes at lpb + 2 instead of
    reporting a plateau; the plateau stands when lpb cannot go higher."""

    def solver(self, d, answer, prm):
        """A bare Solver whose solves all return answer (linalg.solve and purge_excess faked)."""
        from rankbound import linalg
        from helpers import bare_solver
        def solve(M, work, target, keep=1000, **kw):
            base = dict(bound=None, dimV=None, rank=None, pivots=None, excess=50, ops=os.path.join(work, 'x.ops'),
                        piv=os.path.join(work, 'x.piv'))
            return linalg.SolveResult(**dict(base, **answer))
        for name, f in (('solve', solve), ('purge_excess', lambda M, work, target: 5)):
            p = mock.patch.object(linalg, name, f)
            p.start()
            self.addCleanup(p.stop)
        M = linalg.Matrix({'J': []}, [(i, 0) for i in range(100)])
        return bare_solver(sieve.State(d), M, nrel=1000, top=2 ** 10, threads=1, pids=(), prm=prm,
                           F={'poly': [-2, 0, 0, 1], 'u': 0, 'n': 0, 'w': 1, 'dK': '-108'}, target=-1, goal_stop=False)

    def test_check(self):
        for prm, answer, want in (({'lpb0': 20}, dict(bound=7, crank=6), 'retune'),
                                  ({'lpb0': sieve.LPB_MAX}, dict(bound=7, crank=6), 'plateau'),
                                  ({'lpb0': 20, 'siever': 'given'}, dict(bound=7, crank=6), 'plateau'),
                                  ({'lpb0': 20}, dict(bound=7), 'plateau')):          # no characters' bound
            with tempfile.TemporaryDirectory() as d:
                V = self.solver(d, answer, prm)
                if want == 'retune':
                    with self.assertRaises(sieve.DriedUp) as e:
                        V.check(d, dry=True)
                    self.assertTrue(e.exception.plateau)
                    self.assertLess(V.hist[-1]['lb'], V.hist[-1]['bound'])
                else:
                    self.assertEqual(V.check(d, dry=True), want, (prm, answer))
                self.assertIsNone(V.check(d), prm)          # not dry: sieving goes on

    def test_retune_or_plateau(self):
        """Job.retune on a dry check's DriedUp: lpb + 2; at LPB_MAX, or when the trial finds nothing larger, the
        parameters stay and STOP holds the plateau."""
        from rankbound.selmer import Job
        with tempfile.TemporaryDirectory() as d:
            J, S = Job(d), sieve.State(d)
            J.tune = lambda lpb_min=None: S.save_params({'lpb0': lpb_min}) or {'lpb0': lpb_min}
            S.save_params({'lpb0': 22})
            with self.assertLogs('rankbound', 'INFO'):
                self.assertEqual(J.retune(sieve.DriedUp('dry', plateau=True)), {'lpb0': 24})
            self.assertFalse(S.stopped())
            S.save_params({'lpb0': sieve.LPB_MAX})
            self.assertIsNone(J.retune(sieve.DriedUp('dry', plateau=True)))
            self.assertEqual(S.stop_outcome(), 'plateau')
            S.clear_stop()
            S.save_params({'lpb0': 22})
            def fails(lpb_min=None):
                raise RuntimeError('too few')
            J.tune = fails
            with self.assertLogs('rankbound', 'INFO'):
                self.assertIsNone(J.retune(sieve.DriedUp('dry', plateau=True)))
            self.assertEqual((S.params(), S.stop_outcome()), ({'lpb0': 22}, 'plateau'))
            with self.assertLogs('rankbound', 'INFO'), self.assertRaises(RuntimeError):
                J.retune(sieve.DriedUp('dry'))                  # no bound to stand: the error

    def test_fake_siever(self):
        """With test_sieve's stand-in siever: the lpb-11 schedule runs dry above the characters' bound, the job
        re-tunes at lpb 13 and sieves on (the earlier slices kept), and lpb 13's dry check gives the plateau."""
        from rankbound.selmer import Job
        R = 20
        class Slice:
            pid = os.getpid()
            def poll(self):
                return 0
            def lines(self):
                return iter(['%d,1:2,3:\n' % a for a in range(R)] + ['# Total cpu time 0.01s\n'])
            def release(self):
                pass
            kill = stop = release
            def end(self, q1):
                return q1
        class Siever:
            def start_slice(self, state, prm, poly, q0, q1):
                return Slice()
            def wait(self):
                time.sleep(0.02)
            def close(self):
                pass
        checks = []
        class V:
            threads, pids, budget, late_need, had, last = 1, (), None, None, None, None
            @classmethod
            def of(cls, S, F, prm, jobs, norm=None):
                v = cls(); v.S, v.hist, v.nrel, v.order, v.prm = S, S.history(), 0, [], prm
                return v
            def in_order(self):
                return iter(self.S.finished())
            def close(self):
                pass
            def load(self, names=None, upto=None):
                self.order = list(names) if names is not None else self.S.finished()
                self.nrel = R * len(self.order)
            def check(self, work, dry=False):
                checks.append((self.prm['lpb0'], self.nrel, dry))
                self.announce()
                if dry and self.prm['lpb0'] < 13:
                    raise sieve.DriedUp('dry', plateau=True)
                return 'plateau' if dry else None
        d = tmpdir(self)
        S = sieve.State(d)
        prm = lambda lpb: {'polys': {'F': {'weight': 1.0, 'shift': 0}}, 'q0': 2 ** (lpb - 1), 'lpb0': lpb,
                           'model': {'core_hours': 0.0, 'sec_per_q': sieve.SLICE_MIN / 10}}
        S.save_params(prm(11))
        for name, value in (('open_state', lambda S: ({}, S.params())), ('Solver', V), ('siever', lambda p: Siever()),
                            ('next_check', lambda h, p: 10 ** 9), ('POLL', 0.05)):
            p = mock.patch.object(sieve, name, value)
            p.start()
            self.addCleanup(p.stop)
        J = Job(d)
        J.tune = lambda lpb_min=None: S.save_params(prm(lpb_min)) or prm(lpb_min)
        out = None
        with self.assertLogs('rankbound', 'INFO') as log:
            for _ in range(5):                  # as Job's sieve loop
                try:
                    out, _ = sieve.sieve_run(d, jobs=2)
                    break
                except sieve.DriedUp as e:
                    if J.retune(e) is None:
                        out = 'plateau'
                        break
        n11 = len(list(sieve.schedule(prm(11))))
        self.assertEqual(out, 'plateau')
        self.assertEqual(checks[0], (11, n11 * R, True))
        self.assertEqual([c[0] for c in checks], [11, 13])
        self.assertGreater(checks[1][1], checks[0][1])          # lpb 11's relations kept, lpb 13's added
        self.assertEqual((S.params()['lpb0'], S.stop_outcome()), (13, 'plateau'))
        self.assertTrue(os.path.exists(os.path.join(d, 'params_lpb11.json')))
        self.assertIn('INFO:rankbound:' + sieve.text('retune'), log.output)


if __name__ == '__main__':
    unittest.main()
