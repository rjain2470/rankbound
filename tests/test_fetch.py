"""`rankbound fetch` against a local server with Zenodo's API and range requests (nothing goes to Zenodo): the default
is the concept's latest version, --record pins one; only the table, the bundle's index and the witness's byte range
are downloaded, and the witness is the file `rankbound unpack` writes; a download cut short goes on from where it
stopped.  Refused: a table without offsets (rankbound 3.0: unpack instead), a witness whose sha256 is not its entry's,
an index entry (byte range, sha256) that is not the table's, a sha256 that the clone's witnesses.tsv does not give, a
server that ignores ranges, a table that is not the record's (md5), an unknown id, no answer.  Skipped where a loopback
socket cannot be bound."""
import contextlib, csv, hashlib, http.server, io, json, os, re, shutil, tempfile, threading, time, unittest
from unittest import mock
from rankbound import bundle, cli, fetch, runtime
from rankbound.core import TWO_ISOGENY

CONCEPT = fetch.CONCEPT
COLS = ['name', 'icarm_id', 'file', 'offset', 'length', 'rank lower bound', 'rank upper bound', 'sha256']


def entry(k, wit):
    raw = bundle.witness_text(wit).encode()
    return {'icarm_id': k, 'name': 'icarm%d' % k, 'r': k, 'S': k, 'sha256': hashlib.sha256(raw).hexdigest(),
            'witness': wit}


ES = [entry(0, {'format': TWO_ISOGENY, 'claims': {'S': 0}})] + [
    entry(k, {'format': 'x', 'claims': {'S': k}, 'v': [hashlib.sha256(b'%d' % i).hexdigest() for i in range(400 * k)]})
    for k in (1, 2, 3)]


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(('127.0.0.1', 0), Handler)
        self.files, self.records, self.log = {}, {}, []
        self.cut = self.no_range = self.slow = False
        self.base = 'http://127.0.0.1:%d/api' % self.server_address[1]

    def handle_error(self, request, client_address):
        pass                        # a client that gave up (test_no_answer)

    def publish(self, rid, files, version='3.1'):
        """Serve the record rid with these files {name: bytes}."""
        es = []
        for name, data in files.items():
            url = '%s/records/%s/files/%s/content' % (self.base, rid, name)
            self.files[url[len(self.base) - 4:]] = data
            es.append({'key': name, 'size': len(data), 'checksum': 'md5:' + hashlib.md5(data).hexdigest(),
                       'links': {'self': url}})
        self.records['/api/records/%s' % rid] = json.dumps({'id': rid, 'metadata': {'version': version},
                                                            'files': es}).encode()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        S = self.server
        rng = self.headers.get('Range')
        S.log.append((self.path, rng))
        if S.slow:
            time.sleep(2)
        if self.path == '/api/records/%s/versions/latest' % CONCEPT:
            self.send_response(302)
            self.send_header('Location', S.base + '/records/%s' % max(S.records)[len('/api/records/'):])
            self.end_headers()
            return
        data = S.records.get(self.path, S.files.get(self.path))
        if data is None:
            self.send_error(404)
            return
        m = re.fullmatch(r'bytes=(\d+)-(\d*)', rng or '')
        if m and not S.no_range:
            a = int(m[1])
            b = int(m[2]) if m[2] else len(data) - 1
            self.send_response(206)
            self.send_header('Content-Range', 'bytes %d-%d/%d' % (a, b, len(data)))
            body = data[a:b + 1]
        else:
            self.send_response(200)
            body = data
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        if S.cut and self.path in S.files:      # the connection drops halfway, once
            S.cut = False
            self.wfile.write(body[:len(body) // 2])
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(body)


def tsv(rows, cols=COLS):
    f = io.StringIO()
    w = csv.DictWriter(f, cols, delimiter='\t', lineterminator='\n', extrasaction='ignore')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


class TestFetch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            S = cls.S = Server()
        except OSError as e:            # PermissionError too: a sandbox that forbids listening on 127.0.0.1
            raise unittest.SkipTest('binding a loopback socket is not permitted here (%s)' % e)
        cls.d = tempfile.mkdtemp(prefix='rb_fetch')
        threading.Thread(target=S.serve_forever, daemon=True).start()
        cls.b = os.path.join(cls.d, 'b.json.gz')
        bundle.write(cls.b, {'title': 'test'}, ES)
        with open(cls.b, 'rb') as f:
            cls.data = f.read()
        cls.offs = bundle.offsets(cls.b)
        rows = [dict(e, file='icarm_b.json.gz', offset=o, length=n, **{'rank lower bound': e['r'], 'rank upper bound': e['S']})
                for e, (o, n) in zip(ES, cls.offs)]
        rows.append({'name': 'icarm9', 'icarm_id': 9, 'file': '', 'offset': '', 'length': ''})     # no witness
        cls.rows = rows
        S.publish(7, {'icarm.tsv': tsv(rows), 'icarm_b.json.gz': cls.data})
        old = [dict(r, file='icarm_b.json.gz') for r in rows]
        S.publish(6, {'icarm.tsv': tsv(old, [c for c in COLS if c not in ('offset', 'length')]),
                      'icarm_b.json.gz': cls.data}, '3.0')
        bad = [dict(r, sha256='0' * 64) if r['icarm_id'] == 2 else dict(r) for r in rows]
        bad[1]['offset'] = rows[3]['offset']            # curve 1's range is curve 3's member
        bad[1]['length'] = rows[3]['length']
        S.publish(5, {'icarm.tsv': tsv(bad), 'icarm_b.json.gz': cls.data})
        e = json.loads(json.dumps(ES[3]))
        e['witness']['claims']['S'] = 99                # changed after its sha256
        b2 = os.path.join(cls.d, 'b2.json.gz')
        bundle.write(b2, {}, [e])
        with open(b2, 'rb') as f:
            d2 = f.read()
        (o, n), = bundle.offsets(b2)
        S.publish(4, {'icarm.tsv': tsv([dict(rows[3], file='x.json.gz', offset=o, length=n)]), 'x.json.gz': d2})
        cls.ref = os.path.join(cls.d, 'ref')
        cls.unpacked = {os.path.basename(p): p for p in bundle.unpack(cls.b, cls.ref)}

    @classmethod
    def tearDownClass(cls):
        cls.S.shutdown()
        cls.S.server_close()
        shutil.rmtree(cls.d, True)

    def setUp(self):
        self.S.log.clear()
        self.S.cut = self.S.no_range = self.S.slow = False
        self.out = tempfile.mkdtemp(dir=self.d)
        p = mock.patch.dict(os.environ, RANKBOUND_ZENODO_API=self.S.base)
        p.start()
        self.addCleanup(p.stop)
        q = mock.patch.object(fetch, 'SHIPPED', os.path.join(self.d, 'absent.tsv'))   # the clone's table: other curves
        q.start()
        self.addCleanup(q.stop)

    def cli(self, *argv):
        handlers = list(runtime.LOG.handlers)
        self.addCleanup(setattr, runtime.LOG, 'handlers', handlers)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = cli.main(list(argv) + ['--dir', self.out])
            except SystemExit as e:
                rc = e.code if isinstance(e.code, int) else 1
        return rc, out.getvalue(), err.getvalue()

    def same_as_unpack(self, path):
        with open(path, 'rb') as f, open(self.unpacked[os.path.basename(path)], 'rb') as g:
            self.assertEqual(f.read(), g.read())

    def test_latest(self):
        """The default record is the concept's latest version; only the table and the entry's range are read."""
        for k in (0, 2):
            self.S.log.clear()
            rc, out, err = self.cli('fetch', str(k))
            self.assertEqual(rc, 0, err)
            path, how = out.splitlines()
            self.assertEqual(os.path.basename(path), 'icarm%d.witness.json%s' % (k, '' if k == 0 else '.gz'))
            self.same_as_unpack(path)
            self.assertEqual(how, 'From record 7. To check it, run: rankbound check %s' % path)
            o, n = self.offs[k]
            b = '/api/records/7/files/icarm_b.json.gz/content'
            self.assertEqual(self.S.log, [('/api/records/%s/versions/latest' % CONCEPT, None), ('/api/records/7', None),
                                          ('/api/records/7/files/icarm.tsv/content', None),
                                          (b, 'bytes=0-%d' % (self.offs[0][0] - 1)),      # the index
                                          (b, 'bytes=%d-%d' % (o, o + n - 1))])

    def test_pinned(self):
        for rec, k in (('7', 'icarm3'), ('10.5281/zenodo.7', '#1'), ('https://doi.org/10.5281/zenodo.7', '0')):
            rc, out, err = self.cli('fetch', k, '--record', rec)
            self.assertEqual(rc, 0, err)
            self.same_as_unpack(out.splitlines()[0])
        self.assertNotIn(('/api/records/%s/versions/latest' % CONCEPT, None), self.S.log)
        rc, _, err = self.cli('fetch', '1', '--record', 'zenodo')
        self.assertEqual(rc, 1)
        self.assertIn('not a Zenodo record id', err)
        rc, _, err = self.cli('fetch', 'abc')
        self.assertEqual(rc, 2)

    def test_old_record(self):
        """A table without offsets (rankbound 3.0) says to download the bundle and unpack it."""
        rc, out, err = self.cli('fetch', '2', '--record', '6')
        self.assertEqual((rc, out), (1, ''))
        self.assertIn('version 3.0', err)
        self.assertIn('rankbound unpack icarm_b.json.gz --ids 2', err)
        self.assertEqual(os.listdir(self.out), [])

    def test_refused(self):
        for rec, k, msg in (('5', '2', "entry of curve #2 in the index of icarm_b.json.gz is not the table's"),
                            ('5', '1', "entry of curve #1 in the index of icarm_b.json.gz is not the table's"),
                            ('4', '3', r'witness in x.json.gz \(the witness of icarm3, .* does not match its sha256'),
                            ('7', '8', 'has no curve with the id 8'),
                            ('7', '9', 'Curve #9 has no witness'),
                            ('8', '1', 'HTTP 404')):
            rc, out, err = self.cli('fetch', k, '--record', rec)
            self.assertEqual((rc, out), (1, ''), (rec, k))
            self.assertRegex(err, msg)
        self.assertEqual(os.listdir(self.out), [])

    def test_shipped(self):
        """In a clone, the witness's sha256 must also be one that witnesses.tsv gives for the id (a curve that the clone's
        table lacks, without that table, or from a record of another version, is fetched as before)."""
        t = os.path.join(self.d, 'witnesses-%s.tsv' % self.id().rsplit('.', 1)[1])
        with open(t, 'wb') as f:
            f.write(tsv([{'name': 'icarm2', 'icarm_id': 2, 'sha256': '0' * 64},
                         {'name': 'icarm2', 'icarm_id': 2, 'sha256': ES[2]['sha256']},
                         {'name': 'icarm3', 'icarm_id': 3, 'sha256': '1' * 64}]))
        with mock.patch.object(fetch, 'SHIPPED', t):
            for k in ('2', '1'):
                rc, out, err = self.cli('fetch', k)
                self.assertEqual(rc, 0, err)
                self.same_as_unpack(out.splitlines()[0])
            with mock.patch.object(fetch, 'VERSION', '3.2.0'):
                rc, out, err = self.cli('fetch', '3')            # record 7 is version 3.1: not compared
                self.assertEqual(rc, 0, err)
            os.remove(out.splitlines()[0])
            with mock.patch.object(fetch, 'VERSION', '3.1.0'):
                rc, out, err = self.cli('fetch', '3')
        self.assertEqual((rc, out), (1, ''))
        self.assertIn("The witness of curve #3 in record 7 (version 3.1) has the sha256 %s, and this package's "
                      "witnesses.tsv gives %s." % (ES[3]['sha256'], '1' * 64), err)
        self.assertNotIn('icarm3.witness.json.gz', os.listdir(self.out))

    def test_table_md5(self):
        meta = json.loads(self.S.records['/api/records/7'])
        meta['id'] = 3
        next(f for f in meta['files'] if f['key'] == 'icarm.tsv')['checksum'] = 'md5:' + '0' * 32
        self.S.records['/api/records/3'] = json.dumps(meta).encode()
        rc, _, err = self.cli('fetch', '1', '--record', '3')
        self.assertEqual(rc, 1)
        self.assertIn('icarm.tsv of record 3 does not match its md5', err)

    def test_cut_short(self):
        """A dropped connection: the download goes on with a range request from where it stopped."""
        self.S.cut = True
        rc, out, err = self.cli('fetch', '3', '--record', '7')
        self.assertEqual(rc, 0, err)
        self.same_as_unpack(out.splitlines()[0])
        self.assertEqual(self.S.log[1][0], self.S.log[2][0])        # the table, twice: from 0, then the rest
        self.assertRegex(self.S.log[2][1], r'bytes=\d+-$')
        data = fetch.get(self.S.base + '/records/7/files/icarm_b.json.gz/content', 'x', 100, start=50)
        self.assertEqual(data, self.data[50:150])

    def test_no_range(self):
        self.S.no_range = True
        rc, _, err = self.cli('fetch', '1', '--record', '7')
        self.assertEqual(rc, 1)
        self.assertRegex(err, r'did not send the byte range of the index of icarm_b.json.gz \(HTTP 200, not 206\)')

    def test_no_answer(self):
        self.S.slow = True
        with mock.patch.object(fetch, 'TIMEOUT', 0.3), mock.patch.object(fetch, 'TRIES', 2):
            rc, _, err = self.cli('fetch', '1', '--record', '7')
        self.assertEqual(rc, 1)
        self.assertRegex(err, 'Could not download the record from .*timed out')


if __name__ == '__main__':
    unittest.main()
