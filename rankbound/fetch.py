"""`rankbound fetch`: one witness of the database's Zenodo record, read from its byte range in its bundle.

The record's table (icarm.tsv) gives each curve's bundle, the byte range of its witness file there (one gzip member:
the gzipped file) and the sha256 of the witness: the table, the bundle's index and that range are downloaded.  In a
clone of the repository, a record of the clone's version must also give the sha256 of witnesses.tsv.  RANKBOUND_ZENODO_API replaces Zenodo's
API, for a mirror or a test server.
"""
import csv, hashlib, http.client, io, json, os, re, urllib.error, urllib.parse, urllib.request
from typing import Any, Dict, List, Optional, Tuple

from . import bundle
from .core import VERSION

CONCEPT = '23479585'            # the concept record of 10.5281/zenodo.23479585: by default its latest version
API = 'https://zenodo.org/api'
TABLE = 'icarm.tsv'
TIMEOUT = 60                    # seconds without an answer before a download fails
TRIES = 4
MAX_META, MAX_TABLE = 16 << 20, 256 << 20
SHIPPED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'witnesses.tsv')   # in a clone
RECORD = re.compile(r'(?:(?:https?://)?(?:dx\.)?doi\.org/)?(?:10\.5281/zenodo\.)?([0-9]+)', re.I)
ID = re.compile(r'(?:icarm|#)?([0-9]+)', re.I)


def api() -> str:
    return os.environ.get('RANKBOUND_ZENODO_API', API).rstrip('/')


def get(url: str, what: str, limit: int, start: Optional[int] = None) -> bytes:
    """Return the body of url (at most limit bytes); with start, exactly the bytes [start, start + limit).

    A download cut short goes on from where it stopped, by a range request, up to TRIES times in all."""
    out, n, want, err = [], 0, limit if start is not None else None, None      # want: the body's length, -1 unknown
    for _ in range(TRIES):
        headers, lo = {'User-Agent': 'rankbound/' + VERSION}, (start or 0) + n
        ranged = start is not None or n > 0
        if ranged:
            headers['Range'] = 'bytes=%d-%s' % (lo, '' if start is None else start + limit - 1)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=TIMEOUT) as r:
                if ranged and (r.status != 206 or not (r.headers.get('Content-Range') or '').startswith(
                        'bytes %d-' % lo)):
                    raise ValueError('%s did not send the byte range of %s (HTTP %d, not 206).' % (url, what, r.status))
                if want is None:
                    size = r.headers.get('Content-Length') or ''
                    want = int(size) if size.isdigit() else -1
                while n <= limit:               # one byte more than limit shows a longer body
                    x = r.read(min(bundle.CHUNK, limit + 1 - n))
                    if not x:
                        break
                    out.append(x)
                    n += len(x)
            err = None
        except urllib.error.HTTPError as e:
            raise ValueError('Could not download %s: HTTP %d %s (%s).' % (what, e.code, e.reason, url))
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:     # timeouts are OSErrors
            err = e
        if n > limit or (want is not None and want > limit):
            raise ValueError('%s is larger than %d bytes, too large for %s.' % (url, limit, what))
        if n == want or (want == -1 and err is None):
            return b''.join(out)
    raise ValueError('Could not download %s from %s: %s.' % (
        what, url, getattr(err, 'reason', None) or err if err else 'it stopped after %d of %d bytes' % (n, want)))


def record(rec: Optional[str] = None) -> Dict[str, Any]:
    """Return the metadata of the record rec (an id or a DOI), by default the latest version of the database."""
    if rec is None:
        url = '%s/records/%s/versions/latest' % (api(), CONCEPT)
    else:
        m = RECORD.fullmatch(rec.strip())
        if not m:
            raise ValueError('%r is not a Zenodo record id (like 24571366) or DOI (like 10.5281/zenodo.24571366).'
                             % rec)
        url = '%s/records/%s' % (api(), m[1])
    data = get(url, 'the record', MAX_META)
    try:
        meta = json.loads(data)
    except ValueError:
        meta = None
    if not isinstance(meta, dict) or 'id' not in meta or 'files' not in meta:
        raise ValueError('%s is not the JSON of a record with files.' % url)
    return meta


def files(meta: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Return the record's files by name (Zenodo's list, or InvenioRDM's {"entries": ...})."""
    fs = meta['files']
    fs = list(fs.get('entries', {}).values()) if isinstance(fs, dict) else fs
    return {f['key']: f for f in fs if isinstance(f, dict) and isinstance(f.get('key'), str)}


def url_of(meta: Dict[str, Any], f: Dict[str, Any]) -> str:
    links = f.get('links') or {}
    return links.get('self') or links.get('content') or '%s/records/%s/files/%s/content' % (
        api(), meta['id'], urllib.parse.quote(f['key']))


def table(meta: Dict[str, Any]) -> Tuple[Any, list]:
    """Return (the column names, the rows) of the record's icarm.tsv, its md5 checked against the record's."""
    f = files(meta).get(TABLE)
    if f is None:
        raise ValueError('Record %s has no %s.' % (meta['id'], TABLE))
    data = get(url_of(meta, f), TABLE, MAX_TABLE)
    algo, _, want = str(f.get('checksum') or '').partition(':')
    if algo in ('md5', 'sha256') and hashlib.new(algo, data).hexdigest() != want:
        raise ValueError('The %s of record %s does not match its %s.' % (TABLE, meta['id'], algo))
    rows = csv.DictReader(io.StringIO(data.decode('utf-8')), delimiter='\t')
    return rows.fieldnames or [], list(rows)


def shipped(icarm_id: str) -> List[str]:
    """Return the sha256 of each witness of the curve icarm_id in this package's witnesses.tsv ([] without it)."""
    if not os.path.isfile(SHIPPED):
        return []
    with open(SHIPPED, newline='', encoding='utf-8') as f:
        return [r['sha256'] for r in csv.DictReader(f, delimiter='\t')
                if r.get('icarm_id') == icarm_id and r.get('sha256')]


def fetch(icarm_id: str, folder: str, rec: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
    """Write the witness of the curve icarm_id from the record into folder; return (its path, the record's metadata).

    Only the table, the bundle's index (its first member) and the witness's byte range are downloaded; the witness's
    sha256 is checked against its entry's and the table's, and against witnesses.tsv's when this package has that
    table and the record is of this package's version (another version's witnesses can differ).  Raise ValueError if the record's table has no byte offsets
    (rankbound 3.0's bundles: download the bundle and use `rankbound unpack`)."""
    meta = record(rec)
    name = 'record %s%s' % (meta['id'], ' (version %s)' % meta['metadata']['version']
                            if isinstance(meta.get('metadata'), dict) and meta['metadata'].get('version') else '')
    cols, rows = table(meta)
    row = next((r for r in rows if r.get('icarm_id') == icarm_id), None)
    if row is None:
        raise ValueError('The %s of %s has no curve with the id %s.' % (TABLE, name, icarm_id))
    if not row.get('file'):
        raise ValueError('Curve #%s has no witness in %s.' % (icarm_id, name))
    if 'offset' not in cols or 'length' not in cols:
        raise ValueError('The %s of %s has no byte offsets: its bundles have no index (rankbound 3.0). Download %s '
                         'from the record and run: rankbound unpack %s --ids %s' % (TABLE, name, row['file'],
                                                                                     row['file'], icarm_id))
    try:
        off, n = int(row['offset']), int(row['length'])
    except ValueError:
        raise ValueError('The %s of %s has no byte range for curve #%s.' % (TABLE, name, icarm_id))
    f = files(meta).get(row['file'])
    if f is None:
        raise ValueError('%s has no file %s.' % (name.capitalize(), row['file']))
    if off < 0 or n <= 0 or (isinstance(f.get('size'), int) and off + n > f['size']):
        raise ValueError('The byte range of curve #%s is not inside %s.' % (icarm_id, row['file']))
    try:        # the first member, the bundle's index, ends where its first witness starts
        head = min(int(r['offset']) for r in rows if r.get('file') == row['file'] and r.get('offset'))
    except ValueError:
        raise ValueError('The %s of %s has a byte range that is not a number.' % (TABLE, name))
    url = url_of(meta, f)
    h = bundle.parse_head(get(url, 'the index of %s' % row['file'], head, start=0) if head > 0 else b'',
                          '%s (bytes 0-%d) of %s' % (row['file'], head - 1, name))
    k, e = next(((k, e) for k, e in enumerate(h['entries']) if isinstance(e, dict) and
                 str(e.get('icarm_id')) == icarm_id), (0, None))
    if e is None:
        raise ValueError('The index of %s in %s has no curve with the id %s.' % (row['file'], name, icarm_id))
    bundle.check_index(e, k, row['file'])
    bundle.plain_name(e, row['file'])
    if (e['name'], e['offset'], e['length'], e['sha256']) != (row.get('name'), off, n, row.get('sha256')):
        raise ValueError("The entry of curve #%s in the index of %s is not the table's (its name, byte range or "
                         "sha256)." % (icarm_id, row['file']))
    version = meta['metadata'].get('version') if isinstance(meta.get('metadata'), dict) else None
    known = shipped(icarm_id) if str(version) == '.'.join(VERSION.split('.')[:2]) else []
    if known and e['sha256'] not in known:
        raise ValueError("The witness of curve #%s in %s has the sha256 %s, and this package's witnesses.tsv gives %s."
                         % (icarm_id, name, e['sha256'], ' or '.join(known)))
    where = '%s (the witness of %s, bytes %d-%d) of %s' % (row['file'], e['name'], off, off + n - 1, name)
    data = get(url, 'curve #%s' % icarm_id, n, start=off)
    os.makedirs(folder, exist_ok=True)
    return bundle.take([data], e['sha256'], os.path.join(folder, e['file']), e['file'].endswith('.gz'), where), meta


def curve_id(s: str) -> str:
    """Return the id N of N, #N or icarmN; raise ValueError otherwise."""
    m = ID.fullmatch(s.strip())
    if not m:
        raise ValueError('%r is not an ICARM curve id like 3862 or icarm3862.' % s)
    return str(int(m[1]))
