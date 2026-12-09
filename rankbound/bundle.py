"""Bundles of witnesses: one gzip file holding the entries of many curves, each with its witness.

A bundle (format rankbound-bundle-2) is a sequence of gzip members.  The first holds one line of JSON: the header's
keys, "format" and "entries", the index, which gives each entry's fields but its witness, the name of its witness
file ("file"), and the byte range ("offset", "length") of the next members, one per entry, each the gzip of exactly
the witness file's bytes.  A gzipped witness file is that member itself; its sha256 ("sha256") is of the uncompressed
file.  So one range request gives a witness file, byte for byte.

rankbound 3.0's bundles are one gzip stream of a JSON object whose last key is "curves", a list with one entry per
line, each with its witness ("witness"); they are read as before, and have no byte ranges.
"""
import gzip, hashlib, io, json, os, shutil, struct, tempfile, zlib
from typing import Any, BinaryIO, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from . import runtime
from .core import NAME, TWO_ISOGENY
from .witness import atomic, gzip_to, selmer_text

INDEXED = 'rankbound-bundle-2'     # an index, then one gzip member per witness file
CHUNK = 1 << 20
PAD = 6                         # the shortest extra field of a gzip header: XLEN and one empty subfield
MAX_WITNESS = 4000 * 10 ** 6    # bytes of a witness file uncompressed: rankbound check's limit without --max-mb
MAX_INDEX = 1000 * 10 ** 6      # bytes of the first member uncompressed (an index entry takes about 200)


def inflate(d: Any, chunks: Iterable[bytes], cap: int, where: str) -> Iterator[bytes]:
    """Yield what the decompressor d gives for chunks, at most CHUNK bytes at a time; raise ValueError once that is
    more than cap bytes, so that a compression bomb is stopped before it fills the memory or the disk."""
    n = 0
    for x in chunks:
        while True:
            y = d.decompress(x, CHUNK)
            n += len(y)
            if n > cap:
                raise ValueError('%s is larger than %g MB uncompressed.' % (where, cap / 1e6))
            if y:
                yield y
            x = d.unconsumed_tail
            if d.eof or (not x and len(y) < CHUNK):     # a full CHUNK may leave output inside d
                break


def witness_text(w: Dict[str, Any]) -> str:
    """Return the text of the witness file of w, as the prover wrote it."""
    return json.dumps(w, indent=1) + '\n' if w.get('format') == TWO_ISOGENY else ''.join(selmer_text(w))


def witness_name(e: Dict[str, Any]) -> str:
    """Return the file name of the entry's witness: gzipped unless it is a 2-isogeny witness."""
    return e['name'] + ('.witness.json' if e['witness'].get('format') == TWO_ISOGENY else '.witness.json.gz')


def member(data: bytes, pad: int = 0) -> bytes:
    """Return data as one gzip member (level 9, mtime 0, no name), pad bytes longer by an extra field (0 or >= PAD)."""
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    body = c.compress(data) + c.flush()
    head = b'\x1f\x8b\x08' + (b'\x04' if pad else b'\x00') + b'\x00\x00\x00\x00\x02\xff'
    if pad:
        head += struct.pack('<H2sH', pad - 2, b'RB', pad - PAD) + bytes(pad - PAD)
    return head + body + struct.pack('<II', zlib.crc32(data), len(data) & 0xffffffff)


def head_member(header: Dict[str, Any], index: List[Dict[str, Any]]) -> bytes:
    """Return the first member: the header and the index, whose offsets (relative to its end) become absolute.

    The offsets count the member's own length, so it is padded (an extra field) to the length that they assume."""
    def text(n):
        es = [dict(e, offset=e['offset'] + n) for e in index]
        return (json.dumps(dict(header, format=INDEXED, entries=es), separators=(',', ':')) + '\n').encode()
    n = 0
    while True:
        m = member(text(n))
        if len(m) == n:
            return m
        if len(m) + PAD <= n:
            return member(text(n), n - len(m))
        n = max(len(m), n + 1)


def write(path: str, header: Dict[str, Any], entries: Iterable[Dict[str, Any]]) -> int:
    """Write the bundle: header's keys and the index, then each entry's witness file; return the number of entries.

    Each entry gives its witness ("witness") and its other fields, sha256 included, which go into the index."""
    assert 'entries' not in header and 'format' not in header
    index = []
    with tempfile.TemporaryFile(dir=os.path.dirname(os.path.abspath(path))) as body:
        for e in entries:
            w = e['witness']
            start = body.tell()
            gzip_to(body, (json.dumps(w, indent=1) + '\n',) if w.get('format') == TWO_ISOGENY else selmer_text(w))
            index.append(dict({k: v for k, v in e.items() if k != 'witness'}, file=witness_name(e), offset=start,
                              length=body.tell() - start))
        body.seek(0)
        with runtime.atomic_file(path) as o:
            o.write(head_member(header, index))
            shutil.copyfileobj(body, o, CHUNK)
    return len(index)


def read_head(f: BinaryIO, where: str) -> Tuple[Optional[Dict[str, Any]], int]:
    """Return (the first member's JSON, its length) if f is a bundle of format 2, else (None, 0)."""
    d, out, n = zlib.decompressobj(31), bytearray(), 0

    def chunks():
        nonlocal n
        while True:
            x = f.read(CHUNK)
            if not x:
                return
            n += len(x)
            yield x
    try:
        for y in inflate(d, chunks(), MAX_INDEX, 'The first member of %s' % where):
            out += y
            k = out.find(b'\n')
            if k >= 0 and out[:k].rstrip().endswith(b'"curves": ['):
                return None, 0      # the first line of a bundle of rankbound 3.0
            if 0 <= k < len(out) - 1:
                return None, 0      # the first member of a bundle of format 2 is one line
            if d.eof:
                break
    except zlib.error:
        return None, 0
    if not d.eof or out.find(b'\n') != len(out) - 1:
        return None, 0
    try:
        h = json.loads(bytes(out))
    except ValueError:
        return None, 0
    if not isinstance(h, dict) or h.get('format') != INDEXED:
        return None, 0
    if not isinstance(h.get('entries'), list):
        raise ValueError('%s has no index of its entries.' % where)
    return h, n - len(d.unused_data)


def index(path: str) -> Tuple[Optional[Dict[str, Any]], int]:
    """Return (the header and index, the first member's length) of a bundle of format 2, else (None, 0)."""
    if not path.endswith('.gz'):
        return None, 0
    with open(path, 'rb') as f:
        return read_head(f, path)


def parse_head(data: bytes, where: str) -> Dict[str, Any]:
    """Return the header and index held by data, the first member of a bundle (its byte range)."""
    h, n = read_head(io.BytesIO(data), where)
    if h is None or n != len(data):
        raise ValueError('%s is not the first member of a bundle of format %s.' % (where, INDEXED))
    return h


def take(chunks: Iterable[bytes], sha256: str, out: Optional[str], raw: bool, where: str) -> Optional[str]:
    """Write out from chunks, exactly one gzip member whose content has this sha256: the member's bytes if raw, else
    its content (out None: only check).  Raise ValueError (out not written) otherwise; return out."""
    d, h = zlib.decompressobj(31), hashlib.sha256()
    with runtime.atomic_file(out) if out else open(os.devnull, 'wb') as o:
        def members():
            for x in chunks:
                if raw:
                    o.write(x)
                yield x
        try:
            for y in inflate(d, members(), MAX_WITNESS, where):
                h.update(y)
                if not raw:
                    o.write(y)
        except zlib.error as e:
            raise ValueError('%s is damaged (%s).' % (where, e))
        if not d.eof or d.unused_data:
            raise ValueError('%s is not exactly one gzip member%s.' % (where, '' if d.eof else ' (it ends early)'))
        if h.hexdigest() != sha256:
            raise ValueError('The witness in %s does not match its sha256.' % where)
    return out


def read_range(path: str, off: int, n: int) -> Iterator[bytes]:
    """Yield the bytes [off, off + n) of path (fewer if it ends early)."""
    with open(path, 'rb') as f:
        f.seek(off)
        while n > 0:
            x = f.read(min(n, CHUNK))
            if not x:
                return
            n -= len(x)
            yield x


INDEX_KEYS = ('icarm_id', 'name', 'sha256', 'file', 'offset', 'length')       # what unpack reads of an index entry


def check_index(e: Any, k: int, where: str) -> None:
    """Raise ValueError unless e (entry k of where's index) has the keys unpack reads, a byte range and a witness
    file named after it."""
    if not isinstance(e, dict) or any(x not in e for x in INDEX_KEYS):
        name = e.get('name') if isinstance(e, dict) else None
        raise ValueError('The entry %s of %s is not an entry with %s.' % (
            name if isinstance(name, str) else '#%d' % k, where, ', '.join(INDEX_KEYS)))
    if not all(isinstance(e[x], int) and not isinstance(e[x], bool) and e[x] >= 0 for x in ('offset', 'length')):
        raise ValueError('The entry %s of %s has no byte range.' % (e['name'], where))
    if not isinstance(e['sha256'], str) or e['file'] not in (
            str(e['name']) + '.witness.json', str(e['name']) + '.witness.json.gz'):
        raise ValueError('The entry %r of %s names the witness file %r.' % (e['name'], where, e['file']))


def entries(path: str) -> Iterator[Dict[str, Any]]:
    """Yield the bundle's entries one at a time, each with its witness ("witness")."""
    h, _ = index(path)
    if h is not None:
        for k, e in enumerate(h['entries']):
            check_index(e, k, path)
            d = zlib.decompressobj(31)
            try:
                text = b''.join(inflate(d, read_range(path, e['offset'], e['length']), MAX_WITNESS,
                                        'The witness of %s in %s' % (e['name'], path)))
            except zlib.error as x:
                raise ValueError('%s is damaged (%s).' % (path, x))
            if not d.eof:
                raise ValueError('%s ends early.' % path)
            try:
                w = json.loads(text)
            except ValueError as x:
                raise ValueError('The witness of %s in %s is not JSON (%s).' % (e['name'], path, x))
            yield dict({x: v for x, v in e.items() if x not in ('file', 'offset', 'length')}, witness=w)
        return
    try:
        with gzip.open(path, 'rt') if path.endswith('.gz') else open(path) as f:
            head = f.readline()
            if not head.rstrip().endswith('"curves": ['):
                raise ValueError('%s is not a bundle of witnesses.' % path)
            for line in f:
                line = line.rstrip('\n')
                if line == ']}':
                    return
                yield json.loads(line[:-1] if line.endswith(',') else line)
    except (EOFError, zlib.error) as e:     # a truncated or damaged gzip file
        raise ValueError('%s is damaged (%s).' % (path, e))
    raise ValueError('%s ends early.' % path)


KEYS = ('icarm_id', 'name', 'sha256', 'witness')     # what unpack reads of an entry of rankbound 3.0's bundle


def header(path: str) -> Dict[str, Any]:
    """Return the bundle's keys other than its entries (and its format)."""
    h, _ = index(path)
    if h is not None:
        return {k: v for k, v in h.items() if k not in ('format', 'entries')}
    with gzip.open(path, 'rt') if path.endswith('.gz') else open(path) as f:
        head = f.readline().rstrip()
    return json.loads(head[:-len('"curves": [')].rstrip(', ') + '}')


def offsets(path: str) -> List[Tuple[int, int]]:
    """Return the byte range (offset, length) of each entry's witness file in path, in the bundle's order.

    Raise ValueError if path is not a bundle of format 2 (rankbound 3.0's bundles are one gzip stream)."""
    h, _ = index(path)
    if h is None:
        raise ValueError('%s is not a bundle of format %s (rankbound 3.0 wrote one gzip stream), so its entries have '
                         'no byte ranges.' % (path, INDEXED))
    for k, e in enumerate(h['entries']):
        check_index(e, k, path)
    return [(e['offset'], e['length']) for e in h['entries']]


def save(e: Any, folder: str, where: str) -> str:
    """Write the witness of the entry e of rankbound 3.0's bundle into folder, checked against its sha256."""
    txt = witness_text(e['witness'])
    if hashlib.sha256(txt.encode()).hexdigest() != e['sha256']:
        raise ValueError('The witness of %s in %s does not match its sha256.' % (e['name'], where))
    p = os.path.join(folder, witness_name(e))
    atomic(p, txt)          # gzip as the prover writes it: the same bytes on every unpack
    return p


def check_entry(e: Any, k: int, where: str) -> None:
    """Raise ValueError unless e (entry k of where) is a dict with the keys unpack reads."""
    if not isinstance(e, dict) or not isinstance(e.get('witness'), dict) or any(x not in e for x in KEYS):
        name = e.get('name') if isinstance(e, dict) else None
        raise ValueError('The entry %s of %s is not an entry with %s.' % (
            name if isinstance(name, str) else '#%d' % k, where, ', '.join(KEYS)))


def plain_name(e: Dict[str, Any], where: str) -> None:
    if not (isinstance(e['name'], str) and NAME.fullmatch(e['name']) and e['name'].strip('.')):
        raise ValueError('The entry %r in %s is not a plain curve name.' % (e['name'], where))


def unpack(path: str, folder: str, ids: Optional[Sequence[str]] = None) -> List[str]:
    """Write the witnesses of the bundle's entries (those of ids, if given) into folder; return their paths.

    Raise ValueError if a witness's sha256 is not its entry's, or an id is not in the bundle."""
    os.makedirs(folder, exist_ok=True)
    want = None if ids is None else {str(i) for i in ids}
    out, seen = [], set()
    h, _ = index(path)
    for k, e in enumerate(entries(path) if h is None else h['entries']):
        (check_entry if h is None else check_index)(e, k, path)
        if want is not None and str(e['icarm_id']) not in want:
            continue
        seen.add(str(e['icarm_id']))
        plain_name(e, path)
        if h is None:
            out.append(save(e, folder, path))
        else:           # the member is the gzipped file itself, or the gzip of the plain file
            where = '%s (the witness of %s, bytes %d-%d)' % (path, e['name'], e['offset'], e['offset'] + e['length'] - 1)
            out.append(take(read_range(path, e['offset'], e['length']), e['sha256'], os.path.join(folder, e['file']),
                            e['file'].endswith('.gz'), where))
    if want is not None and want - seen:
        raise ValueError('%s has no curve with the id %s.' % (path, ', '.join(sorted(want - seen))))
    return out
