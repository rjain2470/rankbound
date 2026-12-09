"""Bundles (rankbound/bundle.py, `rankbound unpack`): a witness put in a bundle comes back byte for byte, its sha256
checked; a changed witness or a missing id is refused.  A bundle is one gzip member per line, the same bytes on every
write, with the uncompressed text of a single-stream bundle; each entry's offsets give exactly its member; a
single-stream bundle (rankbound 3.0) still unpacks, and has no offsets."""
import gzip, hashlib, io, json, os, shutil, subprocess, sys, tempfile, unittest
from unittest import mock
from rankbound import bundle, rankbound
from rankbound.core import TWO_ISOGENY
from helpers import SRC

ENV = dict(os.environ, PYTHONPATH=SRC)


def raw(path):
    with gzip.open(path, 'rb') if path.endswith('.gz') else open(path, 'rb') as f:
        return f.read()


class TestBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        cls.res = [rankbound(a, points=pts, workdir=os.path.join(cls.d, 'w%d' % k))
                   for k, (a, pts) in enumerate((([0, 0, 0, -25, 0], [['-4', '6']]),        # 2-isogeny, .json
                                                 ([0, -1, 1, -929, -10595], [])))]           # 2-Selmer, .json.gz
        cls.entries = []
        for k, res in enumerate(cls.res):
            b = raw(res.witness)
            cls.entries.append({'icarm_id': k, 'name': 'c%d' % k, 'S': res.rank_bound,
                                'sha256': hashlib.sha256(b).hexdigest(), 'witness': json.loads(b)})
        cls.path = os.path.join(cls.d, 'b.json.gz')
        bundle.write(cls.path, {'source': 'test'}, cls.entries)

    def test_round_trip(self):
        self.assertEqual(bundle.header(self.path), {'source': 'test'})
        self.assertEqual([e['name'] for e in bundle.entries(self.path)], ['c0', 'c1'])
        out = os.path.join(self.d, 'out')
        r = subprocess.run([sys.executable, '-m', 'rankbound', 'unpack', self.path, '--dir', out], env=ENV,
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        paths = r.stdout.split()
        self.assertEqual([os.path.basename(p) for p in paths], ['c0.witness.json', 'c1.witness.json.gz'])
        for p, res in zip(paths, self.res):
            self.assertEqual(raw(p), raw(res.witness))
        self.assertEqual(bundle.unpack(self.path, os.path.join(self.d, 'one'), ['1']),
                         [os.path.join(self.d, 'one', 'c1.witness.json.gz')])

    def test_refused(self):
        bad = os.path.join(self.d, 'bad.json.gz')
        e = json.loads(json.dumps(self.entries[0]))
        e['witness']['claims'] = dict(e['witness'].get('claims') or {}, S=99)
        bundle.write(bad, {}, [e])
        with self.assertRaisesRegex(ValueError, 'does not match its sha256'):
            bundle.unpack(bad, os.path.join(self.d, 'bad'))
        with self.assertRaisesRegex(ValueError, 'no curve with the id 7'):
            bundle.unpack(self.path, os.path.join(self.d, 'none'), ['7'])


def entry(k, wit):
    raw = bundle.witness_text(wit).encode()
    return {'icarm_id': k, 'name': 'icarm%d' % k, 'S': k, 'sha256': hashlib.sha256(raw).hexdigest(), 'witness': wit}


def old_write(path, header, entries):
    """Write a bundle as rankbound 3.0 did: one gzip stream."""
    with open(path, 'wb') as o, gzip.GzipFile(filename='', mode='wb', fileobj=o) as g, io.TextIOWrapper(g) as f:
        f.write(json.dumps(header)[:-1] + (', ' if header else '') + '"curves": [\n')
        for n, e in enumerate(entries):
            f.write((',\n' if n else '') + json.dumps(e, separators=(',', ':')))
        f.write('\n]}\n')


class TestFormat2(unittest.TestCase):
    """Synthetic witnesses: one of the 2-isogeny format (.json), the others gzipped, of several sizes."""
    HEAD = {'title': 't', 'count': 4}

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)
        self.es = [entry(0, {'format': TWO_ISOGENY, 'claims': {'S': 0}, 'pad': 'x' * 10})] + [
            entry(k, {'format': 'x', 'claims': {'S': k}, 'v': [hashlib.sha256(b'%d' % i).hexdigest() for i in range(k * 900)]})
            for k in (1, 2, 3)]
        self.ref = {}                   # the witness files as `rankbound unpack` of a 3.0 bundle writes them
        for p in bundle.unpack(self.path('old.json.gz', old_write), os.path.join(self.d, 'ref')):
            with open(p, 'rb') as f:
                self.ref[os.path.basename(p)] = f.read()

    def path(self, name, writer=bundle.write, es=None):
        p = os.path.join(self.d, name)
        writer(p, self.HEAD, self.es if es is None else es)
        return p

    def test_layout(self):
        """The first member is the header and the index; then one member per witness, back to back to the end."""
        p = self.path('new.json.gz')
        with open(p, 'rb') as f:
            data = f.read()
        with open(self.path('again.json.gz'), 'rb') as f:
            self.assertEqual(f.read(), data)                    # deterministic
        self.assertEqual(subprocess.run(['gzip', '-t', p]).returncode, 0)
        h, n = bundle.index(p)
        self.assertEqual(h['format'], 'rankbound-bundle-2')
        self.assertEqual(bundle.header(p), self.HEAD)
        idx = h['entries']
        self.assertEqual([{k: v for k, v in x.items() if k not in ('file', 'offset', 'length')} for x in idx],
                         [{k: v for k, v in e.items() if k != 'witness'} for e in self.es])
        self.assertEqual([x['file'] for x in idx], ['icarm0.witness.json'] + ['icarm%d.witness.json.gz' % k for k in (1, 2, 3)])
        self.assertEqual([x['offset'] for x in idx], [n] + [x['offset'] + x['length'] for x in idx[:-1]])
        self.assertEqual(idx[-1]['offset'] + idx[-1]['length'], len(data))
        self.assertEqual(json.loads(gzip.decompress(data[:n])), h)
        self.assertEqual(gzip.decompress(data), gzip.decompress(data[:n]) + b''.join(
            bundle.witness_text(e['witness']).encode() for e in self.es))
        for x in idx:                                           # mtime 0 in every member
            self.assertEqual(data[x['offset']:x['offset'] + 8], b'\x1f\x8b\x08\x00\x00\x00\x00\x00')
        self.assertEqual(list(bundle.entries(p)), self.es)
        self.assertEqual(bundle.offsets(p), [(x['offset'], x['length']) for x in idx])

    def test_range_read(self):
        """A range read of a built bundle (offset, length), gunzipped, is the witness file byte for byte; a gzipped
        witness file is the range itself; gunzip | sha256sum is the entry's sha256."""
        p = self.path('new.json.gz')
        for (o, n), e in zip(bundle.offsets(p), self.es):
            with open(p, 'rb') as f:
                f.seek(o)
                part = f.read(n)
            x = os.path.join(self.d, 'part.gz')
            with open(x, 'wb') as f:
                f.write(part)
            r = subprocess.run(['gzip', '-dc', x], capture_output=True)
            self.assertEqual(r.returncode, 0)
            self.assertEqual(r.stdout, bundle.witness_text(e['witness']).encode())
            self.assertEqual(hashlib.sha256(r.stdout).hexdigest(), e['sha256'])
            name = bundle.witness_name(e)
            self.assertEqual(part if name.endswith('.gz') else r.stdout, self.ref[name])

    def test_read_as_before(self):
        """unpack writes the same files from a format-2 bundle as from a 3.0 one; a 3.0 bundle has no byte ranges."""
        p, q = self.path('new.json.gz'), os.path.join(self.d, 'old.json.gz')
        for b in (p, q):
            self.assertEqual(bundle.header(b), self.HEAD)
            self.assertEqual(list(bundle.entries(b)), self.es)
        got = bundle.unpack(p, os.path.join(self.d, 'a'))
        self.assertEqual(sorted(os.path.basename(x) for x in got), sorted(self.ref))
        for x in got:
            with open(x, 'rb') as f:
                self.assertEqual(f.read(), self.ref[os.path.basename(x)])
        self.assertEqual(bundle.unpack(p, os.path.join(self.d, 'c'), ['2']), [os.path.join(self.d, 'c', 'icarm2.witness.json.gz')])
        self.assertIsNone(bundle.index(q)[0])
        with self.assertRaisesRegex(ValueError, 'one gzip stream'):
            bundle.offsets(q)
        e = self.path('empty.json.gz', es=[])
        self.assertEqual((list(bundle.entries(e)), bundle.offsets(e), bundle.unpack(e, os.path.join(self.d, 'e'))),
                         ([], [], []))

    def test_padding(self):
        """The first member is padded (a gzip extra field) to the length its offsets assume, whatever their digits."""
        for pad in (0, 6, 7, 300):
            m = bundle.member(b'{"a":1}\n', pad)
            self.assertEqual(gzip.decompress(m), b'{"a":1}\n')
            self.assertEqual(len(m), len(bundle.member(b'{"a":1}\n')) + pad)
            r = subprocess.run(['gzip', '-dc'], input=m, capture_output=True)
            self.assertEqual(r.stdout, b'{"a":1}\n')
        for n in (1, 5, 40, 400):
            idx = [{'name': 'c%d' % k, 'offset': 10 ** (k % 7) + k, 'length': 3} for k in range(n)]
            m = bundle.head_member({'title': 'x' * n}, idx)
            h = json.loads(gzip.decompress(m))
            self.assertEqual([x['offset'] for x in h['entries']], [x['offset'] + len(m) for x in idx])

    def test_refused(self):
        """A damaged or tampered bundle: unpack writes nothing for that witness and names the file."""
        p = self.path('new.json.gz')
        with open(p, 'rb') as f:
            data = f.read()
        o, n = bundle.offsets(p)[2]
        h, hn = bundle.index(p)
        bad_file = dict(h, entries=[dict(x, file='../icarm2.witness.json.gz') if x['name'] == 'icarm2' else x
                                    for x in h['entries']])
        es = [dict(e, sha256='0' * 64) if e['name'] == 'icarm2' else e for e in self.es]
        with open(self.path('sha.json.gz', es=es), 'rb') as f:
            sha = f.read()
        cases = (('cut.json.gz', data[:o + n // 2], 'ends early'),
                 ('flip.json.gz', data[:o + n // 2] + bytes([data[o + n // 2] ^ 1]) + data[o + n // 2 + 1:],
                  'damaged|not exactly one|does not match'),
                 ('sha.json.gz', sha, 'does not match its sha256'),
                 ('file.json.gz', bundle.member(json.dumps(bad_file, separators=(',', ':')).encode() + b'\n') + data[hn:],
                  'names the witness file'))
        for name, raw_, msg in cases:
            q = os.path.join(self.d, name)
            with open(q, 'wb') as f:
                f.write(raw_)
            out = os.path.join(self.d, 'out-' + name)
            with self.assertRaisesRegex(ValueError, msg) as c:
                bundle.unpack(q, out, ['2'])
            self.assertIn(name, str(c.exception))
            self.assertEqual(os.listdir(out), [])

    def test_bomb(self):
        """Decompression stops at MAX_WITNESS (a witness) and MAX_INDEX (the first member), and nothing is written:
        a member of 30 MB of zeros, under 1 MB gzipped, is refused at a cap of 1 MiB."""
        p = self.path('new.json.gz')
        with open(p, 'rb') as f:
            data = f.read()
        h, hn = bundle.index(p)
        o, n = bundle.offsets(p)[2]
        bomb = bundle.member(b'0' * (30 << 20))
        self.assertLess(len(bomb), 1 << 20)
        es = [dict(x, offset=x['offset'] + len(bomb) - n) if x['offset'] > o else
              dict(x, length=len(bomb)) if x['offset'] == o else x for x in h['entries']]
        q = os.path.join(self.d, 'bomb.json.gz')
        with open(q, 'wb') as f:
            f.write(bundle.head_member({}, [dict(x, offset=x['offset'] - hn) for x in es]) + data[hn:o] + bomb +
                    data[o + n:])
        with mock.patch.object(bundle, 'MAX_WITNESS', 1 << 20):
            for k, run in enumerate((lambda out: bundle.unpack(q, out, ['2']), lambda out: list(bundle.entries(q)))):
                out = os.path.join(self.d, 'out-bomb%d' % k)
                with self.assertRaisesRegex(ValueError, r'icarm2.* is larger than 1\.04858 MB uncompressed'):
                    run(out)
                self.assertEqual(os.listdir(out) if os.path.isdir(out) else [], [])
            with self.assertRaisesRegex(ValueError, 'the bomb is larger than'):
                bundle.take([bomb], '0' * 64, None, False, 'the bomb')
            self.assertEqual(bundle.unpack(p, os.path.join(self.d, 'ok'), ['2']),
                             [os.path.join(self.d, 'ok', 'icarm2.witness.json.gz')])
        with mock.patch.object(bundle, 'MAX_INDEX', 100):
            with self.assertRaisesRegex(ValueError, 'The first member of .*new.json.gz is larger than'):
                bundle.index(p)

if __name__ == '__main__':
    unittest.main()
