"""test_ink3d.py : tests of ink3d.py on a processor. No card, no weights, about two minutes.

    python test_ink3d.py
    python test_ink3d.py --weights weights --villa villa      # also the two networks against the code they come from

The second form needs the weights and a checkout of github.com/ScrollPrize/villa with what its networks import (timm, einops ...)."""
import argparse, hashlib, http.server, itertools, json, os, sys, tempfile, threading, types

import numpy as np
import torch
import torch.nn.functional as F

import ink3d
import volume
from ink3d import N


def corners(grid, p, size):
    """Value of grid (C,D,H,W), which covers `size` voxels, at the points p (n,3): the formula of the original point head, 8 corners a point."""
    q = ((p + .5) * (grid.shape[-1] / size) - .5).clamp(0, grid.shape[-1] - 1)
    out = 0
    for up in itertools.product((0, 1), repeat=3):
        up = torch.tensor(up)
        i = (q.floor() + up).clamp(max=grid.shape[-1] - 1).long()
        out = out + grid[:, i[:, 0], i[:, 1], i[:, 2]] * torch.where(up > 0, q % 1, 1 - q % 1).prod(1)
    return out


def grid(part, n):
    """The points of a crop that DinoVol.head answers with n points along each axis."""
    k = 128 // n
    return torch.stack(torch.meshgrid(*(torch.arange(s.start, s.stop) * k + (k - 1) / 2 for s in part), indexing="ij"), -1).view(-1, 3)


def test_points():
    """On an even grid of points, the 8 corners of the original are a mean, a copy or an even enlargement: same numbers, no gathers."""
    torch.manual_seed(0)
    for n in (32, 64):
        for part in ([slice(0, n * 3 // 4)] * 3, [slice(n // 4, n * 3 // 4), slice(n // 4, n), slice(0, n)]):
            for m in (16, 32, 64, 128):
                x = torch.randn(1, 2, m, m, m)
                assert torch.allclose(ink3d.at_points(x, n, part).flatten(2)[0], corners(x[0], grid(part, n), 128), atol=1e-5), (n, m)


def test_crops():
    """The crops of a cube: every place gets its fingerprint once, from the crop in which it is most central, and at the right place."""
    class Stand(ink3d.DinoVol):                                          # the fingerprint of a point is its own value of the scan
        def __init__(self):
            self.dev = torch.device("cpu")

        def cnn(self, x):
            return [x, x]

        def tokens(self, x):
            return x

        def head(self, tok, maps, part, n):
            return ink3d.at_points(maps[0], n, part)[0].movedim(0, -1).expand(-1, -1, -1, 64)
    ct, saved = torch.arange(N)[:, None, None] * 2 + torch.arange(N)[:, None] * 3 + torch.arange(N) * 5 + 1, dict(ink3d.CFG)
    normal, ink3d.DinoVol.normal = ink3d.DinoVol.normal, staticmethod(lambda x: x)
    try:
        for crops in (8, 27):
            for points in (1, 8):
                ink3d.CFG.update(crops=crops, points=points)
                i = 1.5 + 4 * torch.arange(N // 4)
                want = i[:, None, None] * 2 + i[:, None] * 3 + i * 5 + 1
                assert torch.allclose(Stand()(ct, 3)[..., 7], want, atol=1e-2), (crops, points)
    finally:
        ink3d.CFG.update(saved)
        ink3d.DinoVol.normal = staticmethod(normal)


def test_norm():
    """The norm written out in ink3d.py is the one of torch."""
    torch.manual_seed(0)
    x, w, b = torch.randn(2, 16, 5, 6, 7) * 3 + torch.arange(16)[:, None, None, None], torch.rand(16), torch.rand(16)
    assert torch.allclose(ink3d.channel_norm(x, w, b), F.layer_norm(x.movedim(1, -1), (16,), w, b, 1e-5).movedim(-1, 1), atol=1e-5)


def test_lattice():
    shape, roi = (900, 1000, 1100), [100, 700, 0, 1000, 300, 800]
    for step in (128, 192):
        cubes = ink3d.lattice(roi, step, shape)
        for i in range(3):                                               # every voxel is well inside some cube, on a lattice that does not move
            c = np.array(sorted({o[i] for o in cubes}))
            v = np.arange(roi[2 * i], roi[2 * i + 1])
            assert (np.abs(v[:, None] - c - N / 2).min(1) <= step / 2).all() and ((c + (N - step) // 2) % step == 0).all()
        part = ink3d.lattice([300, 400, 0, 1000, 300, 800], step, shape)
        assert set(part) < set(cubes)
        points = np.array([[350.5, 20., 777.], [120., 999., 301.]])
        some = ink3d.lattice(roi, step, shape, points)
        assert set(some) == {o for o in cubes if any(((q >= o) & (q < np.array(o) + N)).all() for q in points)} and some


def test_output():
    """Blocks are the mean of their cubes weighted by position and confidence; a finished run is left alone; other settings are refused.
    The papyrus that no cube has read is counted."""
    rng, shape, roi = np.random.default_rng(0), (300, 200, 400), [10, 290, 0, 200, 20, 400]
    cubes = ink3d.lattice(roi, 192, shape)
    w = np.maximum(np.sin(np.pi * (np.arange(N) + .5) / N) ** 2, 1e-3)
    w = (w[:, None, None] * w[:, None] * w).astype(np.float32)
    ink, read, total, papyrus = (np.zeros(shape, t) for t in (np.float32, np.float32, np.float32, bool))
    with tempfile.TemporaryDirectory() as d:
        out = ink3d.Output(d + "/ink.zarr", shape, roi, 9.36, cubes, {})
        for i, o in enumerate(cubes):
            a = rng.integers(0, 256, (3, 32, 32, 32), np.uint8).repeat(8, 1).repeat(8, 2).repeat(8, 3) if i != 1 else None
            if a is not None:                                            # cube 1 is empty
                s = tuple(slice(max(0, v), min(v + N, size)) for v, size in zip(o, shape))
                c = tuple(slice(t.start - v, t.stop - v) for t, v in zip(s, o))
                ink[s] += w[c] * a[1][c] / 255 * a[0][c]
                read[s] += w[c] * a[1][c] / 255
                total[s] += w[c]
                papyrus[s] |= a[2][c] > 0
            out.save(o, a)
            assert out.blend() == len(cubes) - i - 1
        volume = ink3d.Volume(d + "/ink.zarr")
        got = np.concatenate([volume.cube((0, 0, x), 384)[:300, :200] for x in (0, 384)], 2)[:, :, :400]
        good = read / np.maximum(total, 1e-12)
        want = np.where(good >= ink3d.CFG["solid"], ink / np.maximum(read, 1e-12), 0)
        want[:10], want[290:], want[:, :, :20] = 0, 0, 0                 # nothing outside the region asked for
        assert (np.abs(got - want) <= .51).mean() > .9999                # the few others sit right at the threshold
        papyrus[:10], papyrus[290:], papyrus[:, :, :20] = 0, 0, 0
        blocks = np.loadtxt(d + "/ink.zarr.cubes/papyrus0.txt", int)
        confidence = ink3d.Volume(d + "/ink.zarr/confidence")
        sure = np.concatenate([confidence.cube((0, 0, x), 384)[:300, :200] for x in (0, 384)], 2)[:, :, :400]
        assert blocks[:, 3].sum() == papyrus.sum() and blocks[:, 4].sum() == (papyrus & (sure == 0)).sum() > 0
        meta = json.load(open(d + "/ink.zarr/.zattrs"))
        assert meta["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]["scale"] == [9.36] * 3
        again = ink3d.Output(d + "/ink.zarr", shape, roi, 9.36, cubes, {})
        assert again.blend(clean=True) == 0 and all(os.path.getsize(out.file(o)) <= 4 for o in cubes)
        assert ink3d.Output(d + "/ink.zarr", shape, roi, 9.36, cubes, {}).blend() == 0
        os.remove(d + "/ink.zarr/0/0/0/1")                               # a block that is lost after its cubes: an error, not zeros
        refused(ink3d.Output(d + "/ink.zarr", shape, roi, 9.36, cubes, {}).blend)
        refused(ink3d.Output, d + "/ink.zarr", shape, roi, 9.36, cubes, dict(step=128))


def refused(f, *a, says="", **k):
    """f must stop, and tell why."""
    try:
        f(*a, **k)
    except (SystemExit, FileNotFoundError, LookupError, PermissionError) as e:
        assert says in str(e), str(e)
        return
    raise AssertionError("this should have been refused")


def scan(folder, a, small=None):
    """A Zarr on disk, chunks of 128, not compressed. small: a second level of the pyramid, 32 times smaller."""
    levels = {"0": a} if small is None else {"0": a, "5": small}
    for name, v in levels.items():
        os.makedirs(f"{folder}/{name}")
        json.dump(dict(shape=v.shape, chunks=[128] * 3, dtype="|u1", compressor=None, fill_value=0, order="C", filters=None, zarr_format=2,
                       dimension_separator="/"), open(f"{folder}/{name}/.zarray", "w"))
        v = np.pad(v, [(0, -s % 128) for s in v.shape])
        for q in np.ndindex(*(s // 128 for s in v.shape)):
            ink3d.write("%s/%s/%d/%d/%d" % (folder, name, *q), v[tuple(slice(128 * i, 128 * i + 128) for i in q)].tobytes())
    json.dump(dict(multiscales=[dict(datasets=[dict(path=name) for name in levels])]), open(folder + "/.zattrs", "w"))


def test_download():
    """s3:// addresses; a chunk that was never written (404) is empty, one that is denied (403) is an error and not an empty chunk."""
    assert volume.web("s3://bucket/a/b.zarr/0/.zarray") == "https://bucket.s3.amazonaws.com/a/b.zarr/0/.zarray"
    assert volume.web("https://host/a") == "https://host/a" and volume.web("C:/a/b") == "C:/a/b"

    class Server(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            busy = self.path == "/busy" and asked.count("/busy") < 3     # an error that passes: tried again
            self.send_response(dict(denied=403, missing=404).get(self.path[1:], 503 if busy else 200))
            self.end_headers()
            self.wfile.write(b"0123456789"[2:5] if "Range" in self.headers else b"0123456789")

        def log_message(self, *a):
            pass
    asked, server, sleep = [], http.server.HTTPServer(("127.0.0.1", 0), Server), volume.time.sleep
    threading.Thread(target=server.serve_forever, daemon=True).start()
    u = f"http://127.0.0.1:{server.server_port}"
    try:
        volume.time = types.SimpleNamespace(sleep=lambda s: None)        # no waiting between the attempts
        assert volume.fetch(u + "/chunk") == b"0123456789" and volume.fetch(u + "/chunk", span=(2, 5)) == b"234"
        assert volume.fetch(u + "/missing") is None and asked.count("/missing") == 1
        assert volume.fetch(u + "/busy") == b"0123456789" and asked.count("/busy") == 3
        refused(volume.fetch, u + "/denied", says="access denied")
    finally:
        volume.time = __import__("time")
        server.shutdown()


def test_run():
    """The run itself, with a stand-in for the method: a cube gets its own voxels and nothing else, a stopped run goes on, parts add up."""
    a, calls = np.random.default_rng(0).integers(1, 256, (256, 256, 1024), np.uint8), []
    saved = {k: getattr(ink3d, k) for k in ("read_cube", "download", "SheetReader", "DinoVol", "SecondReader", "CFG")}

    def stand_in(ct, axis, dino, reader, batch, second=None):
        calls.append(hashlib.sha256(ct.numpy()).digest())
        return torch.stack([(ct // 2 + int(axis[0] - axis[1]) % 7).clamp_min(1), torch.full_like(ct, 200), torch.ones_like(ct)]), 1

    def go(out, volume="/scan_9.36um.zarr", **more):                     # how many cubes were read
        a = dict(volume=d + volume, umbilicus=d + "/axis.json", out=d + out, weights="", roi=[0, 256], micron=None, points=None, part=0,
                 parts=1, processes=1, batch=(1, 4), keep=True, device="cpu", copy=None)
        calls.clear()
        ink3d.run(argparse.Namespace(**{**a, **more}))
        return len(calls)

    def files(out):
        return {r[len(d + out):] + "/" + f: open(r + "/" + f, "rb").read() for r, _, names in os.walk(d + out) for f in names}
    try:
        ink3d.read_cube, ink3d.download = stand_in, lambda folder: (None, None, None)
        ink3d.SheetReader = ink3d.DinoVol = ink3d.SecondReader = lambda path, dev: None
        ink3d.CFG = dict(ink3d.CFG, step=192)
        with tempfile.TemporaryDirectory() as d:
            json.dump(dict(control_points=[dict(z=0, y=100, x=50), dict(z=400, y=140, x=90)]), open(d + "/axis.json", "w"))
            scan(d + "/scan_9.36um.zarr", a)
            cubes = ink3d.lattice([0, 256, 0, 256, 0, 1024], 192, a.shape)
            inside = {o: np.prod([min(v + N, size) - max(0, v) for v, size in zip(o, a.shape)]) / N ** 3 for o in cubes}
            full = [o for o in cubes if inside[o] >= ink3d.CFG["scanned"]]   # the others hardly touch the scan and are skipped
            assert go("/one") == len(full) < len(cubes)
            for o in full:                                               # exactly the voxels of the cube, zeros outside the scan
                want = np.zeros((N,) * 3, np.uint8)
                s = tuple(slice(max(0, v), min(v + N, size)) for v, size in zip(o, a.shape))
                want[tuple(slice(t.start - v, t.stop - v) for t, v in zip(s, o))] = a[s]
                assert calls.count(hashlib.sha256(want).digest()) == 1
            assert go("/one") == 0
            os.remove("%s/one.cubes/%d_%d_%d.ink" % (d, *full[3]))
            assert go("/one") == 1                                       # only the cube that is missing is read again
            shares = [dict(parts=2, part=0), dict(parts=2, part=1, processes=2, copy=0), dict(parts=2, part=1, processes=2, copy=1), dict()]
            counts = [go("/two", **share) for share in shares]           # one machine, two copies on another, then only the averaging
            assert sum(counts) == len(full) and min(counts[:3]) > 5 and counts[3] == 0
            assert {k: v for k, v in files("/two").items() if k != "/.zattrs"} == {k: v for k, v in files("/one").items() if k != "/.zattrs"}

            # another scan, the same only inside the cube at -32, -32, 352: the files of the cubes that see nothing else do not change
            b, s = np.random.default_rng(1).integers(1, 256, a.shape, np.uint8), (slice(0, 224), slice(0, 224), slice(352, 608))
            b[s] = a[s]
            scan(d + "/other_9.36um.zarr", b)
            go("/three", "/other_9.36um.zarr")
            one, three = ({k: open("%s%s.cubes/%d_%d_%d.ink" % (d, out, *k), "rb").read() for k in cubes} for out in ("/one", "/three"))
            assert {k for k in full if one[k] == three[k]} == {k for k in full if k[0] <= -32 and k[1] <= -32 and k[2] == 352}
            refused(go, "/four", micron=9.8, says="2.5 mm")
            refused(go, "/four", micron=2.4, says="too small")
            refused(go, "/four", volume="/nothing_9.36um.zarr", says="no Zarr array")
            refused(go, "/four", umbilicus=d + "/nothing.json", says="no such umbilicus file")
            for text in ("100, 200, 300", "[[1, 2, 3]]", '{"control_points": []}', '{"control_points": [{"z": 1, "y": 2}]}'):
                open(d + "/other.json", "w").write(text)
                refused(go, "/four", umbilicus=d + "/other.json", says="not an umbilicus file")

            # by default the cubes go once they are averaged: same result, no cube left, nothing to read again
            assert go("/five", keep=False) == len(full) and go("/five", keep=False) == 0
            assert {k: v for k, v in files("/five").items() if k != "/.zattrs"} == {k: v for k, v in files("/one").items() if k != "/.zattrs"}
            assert all(os.path.getsize(f"{d}/five.cubes/{f}") <= 4 for f in os.listdir(d + "/five.cubes") if f.endswith(".ink"))

            # a scan that is empty from voxel 400 on, alone and with a small level that says so: fewer cubes are opened, the result is the same.
            # With a small level that is wrong nothing is lost: every cube is opened
            c = a.copy()
            c[:, :, 400:] = 0
            small = c.reshape(8, 32, 8, 32, 32, 32).mean((1, 3, 5)).astype(np.uint8)
            scan(d + "/alone_9.36um.zarr", c)
            scan(d + "/small_9.36um.zarr", c, small)
            scan(d + "/wrong_9.36um.zarr", c, 0 * small)
            read = [go(out, volume) for out, volume in (("/six", "/alone_9.36um.zarr"), ("/seven", "/small_9.36um.zarr"), ("/eight", "/wrong_9.36um.zarr"))]
            opened = [sum(f.endswith(".ink") for f in os.listdir(d + out + ".cubes")) for out in ("/six", "/seven", "/eight")]
            assert read[0] == read[1] == read[2] > 0 and opened[1] < opened[0] == opened[2] == len(cubes)
            six, seven, eight = (np.concatenate([ink3d.Volume(d + out).cube((0, 0, x), N) for x in range(0, 1024, N)], 2) for out in ("/six", "/seven", "/eight"))
            assert six.any() and (six == seven).all() and (six == eight).all()
            refused(go, "/nine", volume="/small_9.36um.zarr", roi=[0, 256, 0, 256, 900, 1024], says="nothing was scanned")
    finally:
        for k, v in saved.items():
            setattr(ink3d, k, v)


def test_papyrus():
    """Sheets, written side and place of the ink on synthetic papyrus, with the axis of the scroll on one side and then on the other."""
    ink3d.selftest()
    ink3d.selftest(mirror=True)


def network_argus(argus, villa):
    """argus-v3 as written out in ink3d.py against the code it comes from: same weights, full precision, synthetic papyrus."""
    sys.path.insert(0, villa + "/vesuvius/src")
    m = sys.modules["vesuvius"] = types.ModuleType("vesuvius")           # the package without its start-up, which wants many libraries
    m.__path__ = [villa + "/vesuvius/src/vesuvius"]
    from vesuvius.ink_detection.models.checkpoint import config_from_checkpoint, load_model_state
    from vesuvius.ink_detection.models.model import make_model
    ck = torch.load(argus, map_location="cpu", weights_only=True)
    known = json.load(open(villa + "/vesuvius/src/vesuvius/ink_detection/configs/aligned21_hybrid_3d2d.json"))
    net = make_model(config_from_checkpoint(dict(config={**known, **{k: v for k, v in ck["config"].items() if k in (
        "model_config", "model_type", "patch_size", "image_normalization", "in_channels", "targets", "mode")}}))).eval()
    load_model_state(net, ck["model"])
    x = ink3d.papyrus()[0][100:117, 60:188, 60:188].float()[None]
    x = ink3d.normalise(x, torch.ones_like(x[:, 0], dtype=torch.bool))
    assert torch.allclose(torch.sigmoid(net(x[:, None])["ink"][:, 0]), ink3d.SheetReader(argus, torch.device("cpu"))(x), atol=1e-5)


def network_dinovol(dino, villa):
    """The same for DINOvol, on both grids of points."""
    sys.path.insert(0, villa + "/dinovol")
    from dinovol_2.model.backbone import build_backbone
    from dinovol_2.model.model import PointDenseHead
    w = torch.load(dino, map_location="cpu", weights_only=True, mmap=True)["teacher"]
    net = build_backbone(DINOVOL).eval()
    net.load_state_dict({k[9:]: v for k, v in w.items() if k.startswith("backbone.")}, strict=True)
    net.return_embed_skips = True
    head = PointDenseHead(288, (16, 48, 128), 256, 64, 32, 64).eval()
    head.load_state_dict({k[11:]: v for k, v in w.items() if k.startswith("dense_head.")}, strict=True)
    x = ink3d.DinoVol.normal(ink3d.papyrus()[0][:128, :128, :128].float())[None, None]
    f = net.forward_features(x, masks=None, view_kind="global")
    ours = ink3d.DinoVol(dino, torch.device("cpu"))
    *maps, y = ours.cnn(x)
    tok = ours.tokens(y)
    for n, part in ((64, [slice(0, 12), slice(20, 36), slice(52, 64)]), (32, [slice(0, 32)] * 3)):
        want = head.forward_points(f["x_norm_patchtokens"].view(1, 16, 16, 16, -1), f["embed_skips"], grid(part, n)[None], (128,) * 3)
        assert torch.allclose(ours.head(tok, maps, part, n).view(-1, 64), want["dense"][0], atol=1e-5), n


# the settings that the checkpoint (teacher_305k.pt) carries with it
DINOVOL = dict(global_crops_size=(128,) * 3, local_crops_size=(64,) * 3, embed_dim=288, patch_size=(8,) * 3, embedding_type="deeper",
               deeper_embed_batch_chunk_size=None, deeper_embed_stage_channels=(16, 48, 128, 192), deeper_embed_stage_strides=(1, 2, 2, 2),
               deeper_embed_stem_channels=16, deeper_embed_stem_type="conv", deeper_embed_depth_per_level=(1, 2, 2, 1),
               deeper_embed_channels_last=True, depth=10, num_heads=6, qkv_bias=False, qkv_fused=True, mlp_ratio=64 / 9, scale_mlp=False,
               init_values=1e-5, untie_global_and_local_cls_norm=True, rope_type="mixed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights")
    p.add_argument("--villa")
    a = p.parse_args()
    for f in (test_points, test_crops, test_norm, test_lattice, test_download, test_output, test_run, test_papyrus):
        f()
        print("ok", f.__name__, flush=True)
    if a.weights and a.villa:
        torch.set_grad_enabled(False)
        for f, path in zip((network_argus, network_dinovol), ink3d.download(a.weights)[:2]):
            f(path, a.villa)
            print("ok", f.__name__, flush=True)
