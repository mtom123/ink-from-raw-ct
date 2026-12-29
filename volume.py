"""volume.py : cubes of an OME-Zarr scan, from a public address (https:// or s3://) or a folder. Zarr v2 (blosc and friends) and the sharded Zarr v3
of December 2026 (vc-delta3d chunks). A chunk that was never written is empty; one that is denied or fails is tried again, and then it is an error: it
is never replaced with zeros."""
import collections, http.client, json, math, re, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np


def web(u):
    """s3://bucket/key as an ordinary address. The buckets of the challenge are public: no key and no extra library is needed."""
    return re.sub("^s3://([^/]+)", r"https://\1.s3.amazonaws.com", u)


def fetch(u, tries=12, span=None):
    """Bytes at an address or path, None if there is nothing there. span = (start, end), or (-n, None) for the last n bytes."""
    u = web(u)
    if "://" not in u:
        try:
            with open(u, "rb") as f:
                if span is None:
                    return f.read()
                f.seek(span[0], 0 if span[0] >= 0 else 2); return f.read() if span[1] is None else f.read(span[1] - span[0])
        except FileNotFoundError:
            return None
    r = u if span is None else urllib.request.Request(u, headers={"Range": f"bytes={span[0]}" if span[1] is None else f"bytes={span[0]}-{span[1] - 1}"}); err = None
    for t in range(tries):
        try:
            b = urllib.request.urlopen(r, timeout=60).read()
            if span is not None and len(b) != (-span[0] if span[1] is None else span[1] - span[0]):
                raise OSError(f"{len(b)} bytes instead of the range {span}")
            return b
        except urllib.error.HTTPError as e:
            if e.code == 404:                                   # what the public bucket answers for a chunk that was never written
                return None
            if e.code in (401, 403) and t >= 3:                 # denied four times: that is not an empty chunk, and it must not look like one
                raise PermissionError(f"access denied (HTTP {e.code}): {u}\nSome servers give this answer also for a file that does not exist: "
                                      "take the scan from the public bucket (s3://vesuvius-challenge-open-data/...) or from a folder") from None
            err = e
        except (OSError, ValueError, http.client.HTTPException) as e:
            err = e
        time.sleep(min(30, .5 * 2 ** t))
    raise OSError(f"cannot read {u}: {err}")


class Volume:
    """cube(o, n): uint8 cube of side n with its corner at o = (z, y, x); what is outside the scan is zero."""

    def __init__(self, address, keep=700, threads=16):
        self.u = address.rstrip("/"); self.n = None; self.mem = collections.OrderedDict(); self.keep = keep; self.lock = threading.Lock(); self.pool = ThreadPoolExecutor(threads)
        for tail in ("/0", ""):
            b = fetch(self.u + tail + "/zarr.json")
            if b is not None and json.loads(b).get("node_type") == "array":
                self.u += tail; return self._v3(json.loads(b))
        for tail in ("/0", ""):
            b = fetch(self.u + tail + "/.zarray")
            if b is not None:
                self.u += tail; m = json.loads(b); break
        else:
            raise FileNotFoundError(f"no Zarr array at {address}")
        if m["dtype"] not in ("|u1", "<u1", "u1"):
            raise ValueError(f"expected uint8, found {m['dtype']}")
        self.sh, self.ch, self.sep = tuple(m["shape"]), tuple(m["chunks"]), m.get("dimension_separator", "."); self.dec = None
        if m["compressor"]:
            import numcodecs
            self.dec = numcodecs.get_codec(m["compressor"])

    def _v3(self, m):
        c = m["codecs"][0]["configuration"]; g = m["chunk_grid"]["configuration"]["chunk_shape"]
        if m["data_type"] != "uint8" or m["codecs"][0]["name"] != "sharding_indexed" or c["index_location"] != "end" or c["codecs"][-1]["name"] != "vc-delta3d":
            raise ValueError("this Zarr v3 layout is not supported")
        from vc_delta3d import Delta3D
        self.sh, self.ch = tuple(m["shape"]), tuple(c["chunk_shape"]); self.n = tuple(a // b for a, b in zip(g, self.ch)); self.dec = Delta3D(); self.idx = {}

    def _index(self, s):
        if s not in self.idx:
            k = int(np.prod(self.n)) * 16 + 4; b = fetch(f"{self.u}/c/{'/'.join(map(str, s))}", span=(-k, None)); self.idx[s] = None if b is None else np.frombuffer(b[:-4], "<u8").reshape(*self.n, 2)
        return self.idx[s]

    def chunk(self, c):
        with self.lock:
            if c in self.mem:
                self.mem.move_to_end(c); return self.mem[c]
        a = None
        if self.n is None:
            b = fetch(f"{self.u}/{self.sep.join(map(str, c))}")
        else:
            s = tuple(p // q for p, q in zip(c, self.n)); d = self._index(s); b = None
            if d is not None:
                i, k = (int(v) for v in d[tuple(p % q for p, q in zip(c, self.n))]); b = None if i == 2 ** 64 - 1 else fetch(f"{self.u}/c/{'/'.join(map(str, s))}", span=(i, i + k))
        if b is not None:
            a = np.frombuffer(self.dec.decode(b) if self.dec else b, np.uint8).reshape(self.ch)
        with self.lock:
            self.mem[c] = a
            while len(self.mem) > self.keep:
                self.mem.popitem(last=False)
        return a

    def smallest(self):
        """The smallest level of the pyramid this array belongs to, and how many times smaller it is on each axis. None if there is no pyramid."""
        root, _, mine = self.u.rpartition("/")
        for name in ("zarr.json", ".zattrs"):
            b = fetch(f"{root}/{name}"); m = {} if b is None else json.loads(b); m = m.get("attributes", m); m = m.get("ome", m).get("multiscales")
            levels = [d["path"] for d in m[0]["datasets"]] if m else []
            for path in levels[:levels.index(mine):-1] if mine in levels else ():
                try:
                    v = Volume(f"{root}/{path}")
                except FileNotFoundError:                       # named, but not there: a copy of a part of the scan
                    continue
                return v, [2 ** round(math.log2(a / b)) for a, b in zip(self.sh, v.sh)]

    def cube(self, o, n):
        """n: the side, or three of them."""
        n = [int(v) for v in np.broadcast_to(n, 3)]
        out = np.zeros(n, np.uint8); lo = [max(0, a) // c for a, c in zip(o, self.ch)]; hi = [(min(s, a + k) - 1) // c + 1 for s, a, c, k in zip(self.sh, o, self.ch, n)]
        cs = [(a, b, c) for a in range(lo[0], hi[0]) for b in range(lo[1], hi[1]) for c in range(lo[2], hi[2])]
        for c, a in zip(cs, self.pool.map(self.chunk, cs)):
            if a is None:
                continue
            p = [i * k for i, k in zip(c, self.ch)]; x0 = [max(q, v, 0) for q, v in zip(p, o)]; x1 = [min(q + k, v + m, s) for q, k, v, s, m in zip(p, self.ch, o, self.sh, n)]
            if all(b > a_ for a_, b in zip(x0, x1)):
                out[tuple(slice(a_ - v, b - v) for a_, b, v in zip(x0, x1, o))] = a[tuple(slice(a_ - q, b - q) for a_, b, q in zip(x0, x1, p))]
        return out
