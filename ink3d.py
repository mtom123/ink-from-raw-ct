"""ink3d.py : the ink of a Herculaneum scroll straight from the CT, one cube of 256 voxels at a time. No mesh, no segmentation.

    python ink3d.py --download --weights weights                         # three public weight files, 1.6 GB, checked by SHA-256
    python ink3d.py --volume URL_OR_FOLDER --umbilicus axis.json --roi z0 z1 --out ink.zarr --weights weights
    python ink3d.py --selftest                                           # no weights, no card, two minutes

The volume is an address (https:// or s3://) or a folder. --roi z0 z1 is a range of z, z0 z1 y0 y1 x0 x1 a box; without it the whole volume is
read. A run that stops goes on from where it was when the same command is given again.

One cube goes in (2.40 mm at 9.36 um, under the 2.5 mm of the rules), one cube of ink comes out:
  1. DINOvol, the 3D network of the Vesuvius Challenge, looks at the cube and gives every point of it a fingerprint: 64 numbers that stay the same
     along a sheet of papyrus and change on the next one. These are the official weights, as they are.
  2. Sheets are laid across the cube by staying where the fingerprint does not change, also where two sheets touch and the CT shows no gap.
  3. argus-v3, a public 2.5D ink network, reads every sheet: 17 layers of CT, the written face last. Studio, a public 3D network that errs in other places, reads the
     same layers. The mean of their logits is written back in 3D.

Nothing was trained for this program. Weights and settings (CFG) are the same for every scroll. Nothing from outside the cube is used, with the
two exceptions of the rules: the umbilicus file, which only says which side of a sheet is the written one, and the weighted average of the cubes
that overlap.

The result is an OME-Zarr on the grid of the scan, uint8. 0/ is the ink: 0 = nothing was read here, 1 to 255 = ink from 0 to 1.
confidence/ says how surely each voxel was read. At the end the program says how much of the papyrus no cube has read."""
import argparse, collections, functools, hashlib, itertools, json, math, os, re, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from volume import Volume, fetch

torch.backends.cudnn.deterministic = True                                # the same card gives the same bytes twice
torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False

N = 256                                                                  # side of a cube, voxels
MID = (N - 1) / 2                                                        # its middle
CFG = dict(
    step=128,                               # distance between cubes; 192 has 3.4 times fewer cubes, reads worse and bleeds a little less
    scanned=.03,                            # a cube with less scanned material than this is skipped
    # fingerprints, one for every 4 voxels
    crops=27,                               # crops of 128 voxels that DINOvol sees in a cube: 27, half over each other, or 8, side by side
    points=1,                               # a fingerprint is the mean of 8 points inside its 4 voxels, or 1 point in their middle
    # sheets, followed by their fingerprint (lengths in voxels)
    node=8, nodes=15,                       # a sheet is a height on a grid of nodes 8 voxels apart, 15 on each side of its middle
    parts=16,                               # main components of the fingerprint that are kept
    seeds=56,                               # starting points, on the line that crosses the sheets in the middle of the cube
    guide=26., guide_s=11.,                 # a new node follows the nodes laid within this distance, with Gaussian weights of this sigma
    reach=7., pull=.0025,                   # how far it may move from where they point, and what each voxel^2 of that costs in likeness
    sweeps=6, sweep_s=12., sweep_reach=5.,  # then every node listens to all its neighbours, this many times
    apart=2.5,                              # sheets closer than this (median) are the same sheet
    # reading them
    shifts=(-2, 0, 2),                      # depths at which a sheet is read; the answers are averaged
    border=.02,                             # weight of the border of a sheet, beside 1 in its middle
    thick=2., far=7.,                       # the ink goes around the sheet with a Gaussian weight of this sigma, no farther than this
    seen=.03, sure=.25,                     # weight from which a voxel counts as read, and weight that means full confidence
    slope=2.,                               # the logit of the ink is multiplied by this: more contrast, before the cubes are averaged
    solid=.02,                              # a voxel stays only if cubes with this share of the blending weight really read it
    core=72,                                # with --step 128: only what lies within 72 voxels of the middle of a cube is read and written, twice as fast and as good; 0: all of the cube, as with --step 192
    margin=16,                              # papyrus shown to the second reader around that core, voxels
    group=2,                                # pages that go through the second reader together
    every=0.,                               # 0: the second reader reads every page; 6: one page every 6 voxels of depth, and the pages between take its answer from the two nearest
    # the second reader, Studio, added to argus-v3 as logits
    second=(0,),                            # depths at which it reads a sheet; () leaves it out
    second_scale=.434, second_share=.5,     # its logits are 2.3 times wider than those of argus-v3 (measured on PHerc0846B); then half and half
)
WEIGHTS = {
    "argus-v3.pth": ("https://huggingface.co/ruiconte/argus-v3/resolve/main/argus-v3.pth",
                     "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3"),
    "teacher_305k.pt": ("https://huggingface.co/scrollprize/dinovol_ps8_9.6um_101626/resolve/main/teacher_305k.pt",
                        "875306424046f69ac2767b1447ea99f9dbc6a9c7d28147d8a03ce0346e00dd77"),
    "studio-ema.safetensors": ("https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/download/studio-multiscroll-cpt-20261023/"
                               "studio-multiscroll-cpt-20261023-ema.safetensors",
                               "ec1f239a9764a6f5d5ed8ec5c217db07cc6c524ededa2467adbc4afd0c0606f5"),
}


def download(folder):
    """The weight files, from the pages of their authors. A file that is not, byte for byte, the one we tested is refused."""
    os.makedirs(folder, exist_ok=True)
    for name, (url, sha) in WEIGHTS.items():
        p = f"{folder}/{name}"
        if not os.path.exists(p):
            print("downloading", name, flush=True)
            urllib.request.urlretrieve(url, p + ".tmp")
            os.replace(p + ".tmp", p)
        with open(p, "rb") as f:
            total = hashlib.sha256()
            for piece in iter(lambda: f.read(1 << 22), b""):
                total.update(piece)
        if total.hexdigest() != sha:
            os.replace(p, p + ".wrong")                                                     # out of the way: the same command then downloads it again
            raise SystemExit(f"{p}: this is not the file we tested (checksum): broken download? It is now {name}.wrong; give the command again")
    return [f"{folder}/{name}" for name in WEIGHTS]


# ---------------------------------------------------------------------------------------------------------------------- the two networks
# Written out here, forward pass only, so that nothing of their training code has to be installed. test_ink3d.py compares them with the originals.
# These parts follow code of others and keep its licences (DINOv3 License for the rotary positions, Apache 2.0, MIT): see THIRD_PARTY.md.

def load(path, part, dev, only=("",)):
    """The weights of a checkpoint by name, those that begin with one of `only`. The originals store each convolution twice, under two names: one
    is enough."""
    w = torch.load(path, map_location="cpu", weights_only=True, mmap=True)[part]
    return {k: v.float().to(dev) for k, v in w.items() if ".all_modules." not in k and k.startswith(only)}


def half(dev):
    """Half precision on a card, as both networks were trained; full precision on a processor."""
    return torch.autocast(dev.type, torch.float16, enabled=dev.type == "cuda")


def channel_norm(x, w, b):
    """F.layer_norm over the channels of x (B,C,D,H,W), step by step as its authors do: with few channels and millions of voxels the one of torch
    takes twice as long. The data stay in half precision, the arithmetic is in full."""
    with torch.autocast(x.device.type, enabled=False):
        y = x - x.mean(1, True, dtype=torch.float32)
        y /= (y.square().mean(1, True) + 1e-5).sqrt()
        return torch.addcmul(b[:, None, None, None], y, w[:, None, None, None], out=torch.empty_like(x))


class SheetReader:
    """argus-v3 (ruiconte, MIT): 17 layers of CT along a sheet -> ink of the sheet. A small 3D stem, then a residual 2D U-Net."""
    BLOCKS = (1, 3, 4, 6, 6, 6)                                          # residual blocks at each size, from 256 to 8 pixels

    def __init__(self, path, dev):
        self.dev, self.w = dev, load(path, "model", dev)

    def conv(self, x, k, stride=1, last=False):
        """Convolution, instance norm and, unless it is the last of a residual block, leaky ReLU."""
        w = self.w[k + ".conv.weight"]
        x = F.conv2d(x, w, self.w.get(k + ".conv.bias"), stride, w.shape[-1] // 2)
        x = F.instance_norm(x, weight=self.w[k + ".norm.weight"], bias=self.w[k + ".norm.bias"])
        return x if last else F.leaky_relu_(x, .01)

    def stem(self, x):
        """(B,17,H,W) -> (B,32,H,W): 3D convolutions, then the 17 layers become one, by a learned mean and by their maximum."""
        x, k, w = x[:, None], "depth_fusion.", self.w
        for i in (0, 3):
            x = F.conv3d(x, w[f"{k}features.{i}.weight"], padding=1)
            x = F.instance_norm(x, weight=w[f"{k}features.{i + 1}.weight"], bias=w[f"{k}features.{i + 1}.bias"])
            x = F.leaky_relu_(x, .01)
        a = F.conv3d(x, w[k + "attention_logits.weight"], w[k + "attention_logits.bias"]).float().softmax(2)
        return torch.cat([(x * a.to(x.dtype)).sum(2), x.amax(2)], 1)

    def __call__(self, x):
        """(B,17,H,W), normalised, the written face last -> (B,H,W), 0 to 1."""
        maps, w = [], self.w
        with half(self.dev):
            x = self.conv(self.stem(x), "network.shared_encoder.stem.convs.0")
            for i, blocks in enumerate(self.BLOCKS):
                for b in range(blocks):
                    k = f"network.shared_encoder.stages.{i}.blocks.{b}."
                    stride = 2 if i > 0 and b == 0 else 1
                    y = F.avg_pool2d(x, 2) if stride == 2 else x
                    if k + "skip.1.conv.weight" in w:
                        y = self.conv(y, k + "skip.1", last=True)
                    x = self.conv(self.conv(x, k + "conv1", stride), k + "conv2", last=True)
                    x = F.leaky_relu_(x + y, .01)
                maps.append(x)
            for i, y in enumerate(maps[-2::-1]):
                k = f"network.shared_decoder.transpconvs.{i}."
                x = F.conv_transpose2d(x, w[k + "weight"], w[k + "bias"], stride=2)
                x = self.conv(torch.cat([x, y], 1), f"network.shared_decoder.stages.{i}.convs.0")
            x = F.conv2d(x, w["network.task_heads.ink.weight"], w["network.task_heads.ink.bias"])
        return torch.sigmoid(x.float())[:, 0]


class DinoVol:
    """DINOvol with its point head: the official checkpoint of the Vesuvius Challenge (scrollprize/dinovol_ps8_9.6um_101626, step 305000), unchanged.
    It works on crops of 128 voxels: a small CNN, then a transformer on tokens of 8 voxels. The head answers at any point, from the token, the maps
    of the CNN and a mix of both. Only its "dense" answer is used, the one its authors trained to be alike along a sheet."""
    STAGES = ((1, 1), (2, 2), (2, 2), (1, 2))                            # the CNN: residual blocks and stride of each stage
    CROPS = {27: ((0, 16, 32), (0, 24, 40, 64)), 8: ((0, 32), (0, 32, 64))}    # crops along an axis, in steps of 4 voxels: where each one begins,
    ATTENTION = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]    # as in the original

    def __init__(self, path, dev):
        self.dev = dev
        self.w = w = {k.replace("backbone.", ""): v for k, v in load(path, "teacher", dev, ("backbone.", "dense_head.")).items()}
        for k, v in w.items():
            if k.startswith("down_projection.") and v.dim() == 5:
                w[k] = v.contiguous(memory_format=torch.channels_last_3d)
        self.depth = sum(k.endswith("attn.qkv.weight") for k in w)
        self.extra = w["cls_token"].shape[1] + w["reg_token"].shape[1]   # tokens without a place
        t = torch.arange(.5, 16, device=dev) / 16 * 2 - 1
        place = torch.stack(torch.meshgrid(t, t, t, indexing="ij"), -1).view(-1, 3)
        self.turns = []                                                  # rotary positions: one table for each block
        for b in range(self.depth):
            a = 2 * math.pi * torch.einsum("td,hpd->htp", place, w[f"blocks.{b}.rope_embed.mix_frequencies"]).tile(2)
            self.turns.append((F.pad(a.cos(), (0, 0, self.extra, 0), value=1.), F.pad(a.sin(), (0, 0, self.extra, 0))))

    def linear(self, x, k):
        return F.linear(x, self.w[k + ".weight"], self.w.get(k + ".bias"))

    def norm(self, x, k):
        return F.layer_norm(x.float(), x.shape[-1:], self.w[k + ".weight"], self.w[k + ".bias"], 1e-5)

    def conv(self, x, k, stride=1):
        """3D convolution, then layer norm over the channels."""
        w = self.w[k + ".conv.weight"]
        x = F.conv3d(x, w, self.w.get(k + ".conv.bias"), stride, w.shape[-1] // 2)
        return channel_norm(x, self.w[k + ".norm.weight"], self.w[k + ".norm.bias"])

    def cnn(self, x):
        """(B,1,128,128,128) -> maps of 16 channels at full size, 48 at a half, 128 at a quarter, 192 at an eighth."""
        maps = []
        x = F.relu_(self.conv(x.contiguous(memory_format=torch.channels_last_3d), "down_projection.stem.convs.0"))
        for i, (blocks, stride) in enumerate(self.STAGES):
            for b in range(blocks):
                k = f"down_projection.stages.{i}.blocks.{b}."
                y = self.conv(F.avg_pool3d(x, 2), k + "skip.1") if k + "skip.1.conv.weight" in self.w else x
                x = F.relu_(self.conv(x, k + "conv1", 1 if b else stride))
                x = F.relu_(self.conv(x, k + "conv2").add_(y))
            maps.append(x)
        return maps

    def tokens(self, x):
        """The transformer, on the last map of the CNN -> (B,288,16,16,16)."""
        w, B = self.w, len(x)
        x = F.conv3d(x, w["down_projection.final_proj.weight"], w["down_projection.final_proj.bias"]).flatten(2).transpose(1, 2)
        x = torch.cat([w["cls_token"].expand(B, -1, -1), w["reg_token"].expand(B, -1, -1), x.float()], 1)

        def turn(q, cos, sin):
            a, b = q.float().chunk(2, -1)
            return q * cos + torch.cat([-b, a], -1) * sin
        for i, table in enumerate(self.turns):
            k, (heads, _, size) = f"blocks.{i}.", table[0].shape
            q, key, v = self.linear(self.norm(x, k + "norm1"), k + "attn.qkv").view(B, -1, 3, heads, size).permute(2, 0, 3, 1, 4)
            y = F.scaled_dot_product_attention(turn(q, *table), turn(key, *table), v).transpose(1, 2).flatten(2)
            x = x + w[k + "gamma_1"] * self.linear(y, k + "attn.proj")
            gate, y = self.linear(self.norm(x, k + "norm2"), k + "mlp.fc1").chunk(2, -1)
            x = x + w[k + "gamma_2"] * self.linear(F.silu(gate) * y, k + "mlp.fc2")
        return self.norm(x[:, self.extra:], "norm").transpose(1, 2).reshape(B, -1, 16, 16, 16)

    def head(self, tok, maps, part, n):
        """Fingerprints of one crop at n points along each axis, only in the part asked for (slices of these points). n = 64: the points .5, 2.5 ..
        126.5; n = 32: 1.5, 5.5 .. 125.5."""
        w, h = self.w, "dense_head."
        mix = F.conv3d(tok, w[h + "fpn_in.weight"], w[h + "fpn_in.bias"])
        mix = F.interpolate(mix, scale_factor=2, mode="trilinear", align_corners=False)
        mix = mix + F.conv3d(maps[2], w[h + "fpn_laterals.0.weight"], w[h + "fpn_laterals.0.bias"])
        y = F.conv3d(mix, w[h + "fpn_refines.0.0.weight"], w[h + "fpn_refines.0.0.bias"], padding=1, groups=mix.shape[1] // 8)
        mix = mix + F.conv3d(F.gelu(y), w[h + "fpn_refines.0.2.weight"], w[h + "fpn_refines.0.2.bias"])

        points = zip((*maps[:3], mix), ("skip_norms.0", "skip_norms.1", "skip_norms.2", "fpn_norm"))
        points = [self.norm(at_points(v, n, part)[0].movedim(0, -1), h + k).to(mix.dtype) for v, k in points]
        tok = at_points(tok, n, part)[0].movedim(0, -1).to(mix.dtype)
        y = F.gelu(self.linear(torch.cat([tok, *points], -1), h + "mlp.0"))
        y = F.gelu(self.linear(y, h + "mlp.2")) + self.linear(tok, h + "token_shortcut")
        return F.normalize(self.linear(self.norm(y, h + "trunk_norm"), h + "obj_proj").float(), dim=-1)

    @staticmethod
    def normal(x):
        """A crop as DINOvol wants it: clipped at .5 and 99.5 % of the scanned voxels, zero mean, unit spread. None if it is almost empty."""
        z = x[x > 0]
        if len(z) < 128:
            return None
        z = z[::max(1, len(z) // 131072)]
        a, b = torch.quantile(z, .005), torch.quantile(z, .995)
        z = z.clamp(a, b)
        return torch.where(x > 0, (x.clamp(a, b) - z.mean()) / z.std().clamp_min(1e-5), 0.)

    @torch.no_grad()
    def __call__(self, ct, batch=1):
        """uint8 cube of 256 -> fingerprints (64,64,64,64): number i is centred on voxel 1.5 + 4 i. Where crops overlap, a place is answered by the
        crop in which it is most central."""
        ct = ct.float()
        prints = torch.zeros((N // 4,) * 3 + (64,), device=self.dev)
        (corners, limits), fine = self.CROPS[CFG["crops"]], {8: 2, 1: 1}[CFG["points"]]
        places = list(itertools.product(range(len(corners)), repeat=3))
        for i in range(0, len(places), batch):
            crops = {q: self.normal(ct[tuple(slice(4 * corners[a], 4 * corners[a] + 128) for a in q)]) for q in places[i:i + batch]}
            crops = {q: x for q, x in crops.items() if x is not None}
            if not crops:
                continue
            with half(self.dev), sdpa_kernel(self.ATTENTION, set_priority=True):
                *maps, x = self.cnn(torch.stack(list(crops.values()))[:, None])
                tok = self.tokens(x)
                for j, q in enumerate(crops):
                    to = tuple(slice(limits[a], limits[a + 1]) for a in q)
                    part = [slice(fine * (s.start - corners[a]), fine * (s.stop - corners[a])) for s, a in zip(to, q)]
                    sheet = self.head(tok[j:j + 1], [m[j:j + 1] for m in maps], part, 32 * fine)
                    a, b, c = (n // fine for n in sheet.shape[:3])
                    prints[to] = sheet.view(a, fine, b, fine, c, fine, -1).mean((1, 3, 5))
        return prints


def gauss(s, cut, dev):
    """Weights of a Gaussian of sigma s, from -r to r = cut * s, and r."""
    r = int(cut * s + .5)
    g = torch.exp(-torch.arange(-r, r + 1, device=dev).float() ** 2 / (2 * s * s))
    return g / g.sum(), r


def enlarge(x, k, part):
    """x (1,C,n,n,n) made k times larger (trilinear, centres aligned), only the part asked for: three slices of the large grid."""
    a = [max(0, p.start // k - 1) for p in part]                         # one more on each side, for the interpolation
    x = x[(..., *(slice(i, p.stop // k + 1) for i, p in zip(a, part)))]
    x = F.interpolate(x.float(), scale_factor=k, mode="trilinear", align_corners=False)
    return x[(..., *(slice(p.start - k * i, p.stop - k * i) for i, p in zip(a, part)))]


def at_points(x, n, part):
    """The map x of a crop (1,C,m,m,m) at n points along each axis, evenly spread, only the part asked for. On such a grid the interpolation between
    8 corners of the original is an even enlargement, a copy, or a mean of 2 x 2 x 2: with 4 voxels a point, of the two in the middle."""
    k = x.shape[-1] // n
    if k == 0:
        return enlarge(x, n // x.shape[-1], part)
    x = x[(..., *(slice(k * p.start + k // 4, k * p.stop) for p in part))]
    return x if k == 1 else F.avg_pool3d(x.float(), 2, k)


# ---------------------------------------------------------------------------------------------------------- sheets, by their fingerprint
def unit(a):
    return a / a.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def smooth(v, s, cut=3.):
    """Gaussian of sigma s over the nodes of v (S,L,L) or (S,L,L,K), edges mirrored."""
    g, r = gauss(s, cut, v.device)
    S, L = v.shape[:2]
    x = v.reshape(S, L, L, -1).permute(0, 3, 1, 2)
    y = x.reshape(-1, 1, L, L)
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), g.view(1, 1, -1, 1))
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), g.view(1, 1, 1, -1))
    return y.view(x.shape).permute(0, 2, 3, 1).reshape(v.shape)


@functools.lru_cache(maxsize=None)
def rings(dev):
    """The order in which the nodes of a sheet are laid, from the middle outwards. For each ring: its nodes, the nodes already laid that guide
    them, their weights, and the terms (and their products) of a plane through them. The same for every sheet of every cube: made once."""
    c, out = CFG, []
    u = torch.arange(-c["nodes"], c["nodes"] + 1, device=dev).float() * c["node"]
    a, b = torch.meshgrid(u, u, indexing="ij")
    r = torch.sqrt(a ** 2 + b ** 2)
    ring = (r / c["node"] * 100).round()
    for q in torch.unique(ring)[1:].tolist():
        new = (ring == q).nonzero(as_tuple=True)
        old = ((ring < q) & ((r - q / 100 * c["node"]).abs() <= c["guide"] + 1)).nonzero(as_tuple=True)
        da, db = a[old][None] - a[new][:, None], b[old][None] - b[new][:, None]
        d = torch.sqrt(da ** 2 + db ** 2)
        w = torch.where(d <= c["guide"], torch.exp(-d ** 2 / (2 * c["guide_s"] ** 2)), 0.)
        A = torch.stack([torch.ones_like(da), da / 10, db / 10], -1).double()
        out.append((new, old, w, A, (A[..., None] * A[..., None, :]).flatten(2)))
    return out


def directions(E):
    """n: the direction in which the fingerprints change most, across the sheets. e1, e2: along the sheets. Unit vectors (z,y,x)."""
    M, i = len(E), slice(1, -1)
    g = torch.stack([E[2:, i, i] - E[:-2, i, i], E[i, 2:, i] - E[i, :-2, i], E[i, i, 2:] - E[i, i, :-2]], -2)
    g = g[(slice(M * 7 // 32, M * 3 // 4),) * 3].reshape(-1, 3, E.shape[-1])                # the inner half of the cube decides
    n = torch.linalg.eigh(torch.einsum("iak,ibk->ab", g, g).double().cpu())[1][:, 2]
    n = n if n[n.abs().argmax()] > 0 else -n
    e1 = torch.linalg.cross(n, torch.tensor([1., 0, 0] if abs(float(n[0])) < .9 else [0, 1., 0]).double())
    e1 = e1 / e1.norm()
    return n.to(E), e1.to(E), torch.linalg.cross(n, e1).to(E)


@torch.no_grad()
def lay_sheets(E):
    """Sheets of a cube from its fingerprints E (64,64,64,64). A sheet is a height along n over the plane of e1 and e2. It starts from a point of
    the line through the middle of the cube. Each new node takes the depth at which the fingerprint is most like the mean of the nodes laid
    around it; then come a few sweeps in which every node listens to all its neighbours.
    Returns the heights (S,31,31), in voxels from the middle of the cube, and n, e1, e2."""
    c, dev, M = CFG, E.device, len(E)
    X = E.reshape(-1, E.shape[-1])
    X = X - X.mean(0)
    main = torch.linalg.eigh((X.T @ X).double().cpu())[1][:, -c["parts"]:].to(X)
    E = unit((X @ main).view(M, M, M, -1))
    n, e1, e2 = directions(E)

    # column: the fingerprint at every depth above and below each node. ok: that point is inside the cube
    m, r = c["nodes"], int(N * .645)
    u = torch.arange(-m, m + 1, device=dev).float() * c["node"]
    w = torch.arange(-r, r + 1, device=dev).float()
    a, b = torch.meshgrid(u, u, indexing="ij")
    P = MID + a[..., None, None] * e1 + b[..., None, None] * e2 + w[:, None] * n
    ok = ((P > 1.5) & (P < N - 2.5)).all(-1)
    P = ((P - 1.5) / 4).flip(-1) / (M - 1) * 2 - 1
    column = F.grid_sample(E.permute(3, 0, 1, 2)[None], P[None], mode="bilinear", padding_mode="border", align_corners=True)
    column = unit(column[0].permute(1, 2, 3, 0))
    depth, beside = torch.arange(len(w), device=dev).float(), torch.tensor([-1, 0, 1], device=dev)

    def place(node, T, expected, reach, pull):
        """The depth near the expected one where the fingerprint is most like T. Returns it, the fingerprint there and the likeness."""
        d = depth - expected[..., None]
        s = torch.einsum("smk,mwk->smw", T, column[node]) - pull * d ** 2
        s = torch.where((d.abs() <= reach) & ok[node], s, -9.)
        i = s.argmax(-1).clamp(1, len(w) - 2)
        x, y, z = s.gather(-1, i[..., None] + beside).unbind(-1)
        top = (.5 * (x - z) / (x - 2 * y + z).clamp_max(-1e-6)).clamp(-1, 1)                # between two voxels: the top of a parabola
        h = i + torch.where((x > -8) & (z > -8), top, 0.)
        good = y > -8                                                                       # otherwise the node is outside the cube
        return torch.where(good, h, expected), column[node[0], node[1], i], torch.where(good, y.clamp(0, 1), 0.)

    line = ok[m, m].nonzero()[:, 0]
    start = torch.linspace(float(line[0] + 4), float(line[-1] - 4), c["seeds"], device=dev)
    S, L = len(start), 2 * m + 1
    h, like, T = (torch.zeros((S, L, L, *k), device=dev) for k in ((), (), (c["parts"],)))
    h[:, m, m], like[:, m, m], T[:, m, m] = start, 1., column[m, m, start.round().long()]
    flat = torch.diag(torch.tensor([1e-6, .02, .02], device=dev).double())                  # a slight preference for flat
    tiny = torch.eye(3, device=dev).double() * 1e-9
    for new, (i, j), near, A, AA in rings(dev):
        k = near * (like[:, i, j][:, None] ** 2 + 1e-4)
        t = unit(torch.einsum("snp,spk->snk", k, T[:, i, j]))
        k = k.double()                                                                      # the plane through the nodes laid, read at the new one
        Q = torch.einsum("snp,npq->snq", k, AA).unflatten(-1, (3, 3))
        Q = Q + flat * Q[..., :1, :1] + tiny
        q = torch.einsum("snp,npa->sna", k * h[:, i, j][:, None], A)
        cross = torch.linalg.cross(Q[..., 1], Q[..., 2])
        expected = ((q * cross).sum(-1) / (Q[..., 0] * cross).sum(-1)).float()
        i, j = new
        h[:, i, j], T[:, i, j], like[:, i, j] = place(new, t, expected, c["reach"], c["pull"])

    every = tuple(v.reshape(-1) for v in torch.meshgrid(torch.arange(L, device=dev), torch.arange(L, device=dev), indexing="ij"))
    s = c["sweep_s"] / c["node"]
    for _ in range(c["sweeps"]):
        k = like ** 2 + 1e-4
        total = smooth(k, s)
        t = unit(smooth(k[..., None] * T, s) / total[..., None])
        expected = smooth(k * h, s) / total
        new = place(every, t.view(S, L * L, -1), expected.view(S, -1), c["sweep_reach"], 2 * c["pull"])
        h, T, like = (a.view(b.shape) for a, b in zip(new, (h, T, like)))
    k = like ** 2 + 1e-4
    return smooth(k * h, .7, 4.) / smooth(k, .7, 4.) - r, n, e1, e2


# ----------------------------------------------------------------------------------------------------------------------- reading a cube
class SecondReader:
    """Studio, multi-scroll (paranke, weights CC BY-NC 4.0, code MIT): 16 layers of CT along a sheet -> logit of the ink. A 3D U-Net that keeps all its layers to the
    end, where a learned mean makes them one: another family than argus-v3, and it errs in other places."""
    DOWN, UP = (2, 3, 4, 5, 6), (3, 3, 2, 2)                             # residual blocks at each size

    def __init__(self, path, dev):
        """The file is read tensor by tensor (safetensors: a header of JSON, then the numbers). On a card the convolutions stay in half precision."""
        self.dev, self.w = dev, {}
        with open(path, "rb") as f:
            size = int.from_bytes(f.read(8), "little")
            for k, v in json.loads(f.read(size)).items():
                if k != "__metadata__":
                    assert v["dtype"] == "F32", k
                    f.seek(8 + size + v["data_offsets"][0])
                    x = torch.frombuffer(bytearray(f.read(v["data_offsets"][1] - v["data_offsets"][0])), dtype=torch.float32).view(v["shape"])
                    self.w[k] = x.to(dev, torch.float16 if dev.type == "cuda" and x.dim() == 5 else torch.float32)

    def conv(self, x, k, stride=1):
        w, b = self.w[k + ".weight"], self.w.get(k + ".bias")
        return F.conv3d(x, w, None if b is None else b.to(w.dtype), stride, w.shape[-1] // 2)

    def norm(self, x, k):
        """Group norm, its sums in full precision, and SiLU."""
        c = x.shape[1]
        return F.silu(F.group_norm(x.float(), math.gcd(32, c), self.w[k + ".weight"], self.w[k + ".bias"])).to(x.dtype)

    def blocks(self, x, k, n):
        for i in range(n):
            b = f"{k}.{i}.branch."
            x = x + self.conv(self.norm(self.conv(self.norm(x, b + "0"), b + "2"), b + "3"), b + "6")
        return x

    def __call__(self, x):
        """(B,16,H,W), 0 to 1, in the order of argus-v3 without its last layer -> (B,H,W), logit."""
        x, maps = self.conv(x[:, None].to(self.w["stem.weight"].dtype), "stem"), []
        for i, n in enumerate(self.DOWN):
            x = self.blocks(x, f"enc.{i}", n)
            if i < 4:
                maps.append(x)
                x = self.conv(self.norm(x, f"down.{i}.0"), f"down.{i}.2", (1 if i == 0 else 2, 2, 2))
        for i, n in enumerate(self.UP):
            y = maps.pop()
            x = self.conv(F.interpolate(x, size=y.shape[2:], mode="trilinear", align_corners=False), f"up.{i}")
            x = self.blocks(self.conv(self.norm(torch.cat([x, y], 1), f"fuse.{i}.0"), f"fuse.{i}.2"), f"dec.{i}", n)
        x = self.conv(self.norm(x, "head.0"), "head.2").float()[:, 0]
        return (x * self.w["depth_logits"].softmax(0)[None, :, None, None]).sum(1)


def normalise(Z, ok):
    """Patches (B,17,H,W) as argus-v3 was trained: whole grey levels, clipped at 1 and 99 %, minus the median, over 1.4826 times the median
    distance from it. Only the pixels of ok (B,H,W) count; the others become 0."""
    B, dev = len(Z), Z.device
    v = torch.where(ok[:, None], Z.round().clamp(0, 255), 256.)
    i = v.long() + 257 * torch.arange(B, device=dev)[:, None, None, None]
    hist = torch.bincount(i.flatten(), minlength=257 * B).view(B, 257)[:, :256].double()

    def quantile(value, hist, p):
        c = hist.cumsum(1)
        return value.gather(1, (c < p * c[:, -1:]).sum(1).clamp(max=255)[:, None])
    grey = torch.arange(256, device=dev).double().expand(B, 256)
    lo, hi, mid = (quantile(grey, hist, p) for p in (.01, .99, .5))
    d, order = (torch.minimum(torch.maximum(grey, lo), hi) - mid).abs().sort(1)
    s = quantile(d, hist.gather(1, order), .5) * 1.4826
    s = torch.where(s > 1e-6, s, 20.)
    lo, hi, mid, s = (t.float()[:, :, None, None] for t in (lo, hi, mid, s))
    return torch.where(ok[:, None], (torch.minimum(torch.maximum(v, lo), hi) - mid) / s, 0.)


@torch.no_grad()
def window(line):
    """Where a row of yes and no is yes, with the margin around it, as a slice whose length is a multiple of 16 (the second reader halves four times)."""
    q = line.nonzero()
    lo, hi = int(q.min()) - CFG["margin"], int(q.max()) + 1 + CFG["margin"]
    size = min(N, -(-(hi - lo) // 16) * 16)
    lo = min(max(0, (lo + hi - size) // 2), N - size)
    return slice(lo, lo + size)


def pages_for_second(h, box):
    """Which pages the second reader reads: all of them, or a thinner set, at least CFG['every'] voxels apart (median distance in the part that is kept)."""
    if not CFG["every"]:
        return [True] * len(h)
    if box:
        rows, cols = (slice(min(b[q].start for b in box), max(b[q].stop for b in box), 8) for q in (0, 1))
        h = h[:, rows, cols]
    else:
        h = h[:, ::8, ::8]
    h, taken = h.flatten(1), []
    for j in h.median(1).values.argsort().tolist():
        if all(float((h[k] - h[j]).abs().median()) >= CFG["every"] for k in taken[-6:]):
            taken.append(j)
    return [j in taken for j in range(len(h))]


def borrowed(H, read):
    """What the second reader would say on a page it did not read: the mean of the pages it read, point by point, weighted by closeness in depth, none farther than 14 voxels."""
    top, low = torch.zeros_like(H), torch.zeros_like(H)
    for Q, ok, Y in read:
        d = (Q - H).abs()
        w = torch.where(ok & torch.isfinite(Y) & (d < 14), 1 / (d + .5) ** 2, 0.)
        top += w * torch.nan_to_num(Y)
        low += w
    return torch.where(low > 0, top / low.clamp_min(1e-9), float("nan"))


def read_sheets(ct, prints, axis, reader, batch=4, second=None):
    """Lay the sheets of a cube, read them, write their ink back in 3D. axis: the umbilicus (y,x) on the middle slice, from the corner of the cube.
    Returns the ink (0 to 1) and its weight at every voxel, and how many sheets were read."""
    c, dev, m, r = CFG, ct.device, CFG["nodes"], int(N * .645)
    h, n, e1, e2 = lay_sheets(prints)
    inwards = float((n[1:] * (torch.as_tensor(axis, device=dev).float() - MID)).sum()) > 0   # the written face looks at the axis of the scroll
    core, keep = h[:, m - 7:m + 8, m - 7:m + 8].cpu().numpy(), []
    for j in np.argsort(core[:, 7, 7]).tolist():                                            # starts that ended on the same sheet: one is enough
        if all(np.median(np.abs(core[k] - core[j])) >= c["apart"] for k in keep):
            keep.append(j)

    # from nodes to pixels: each sheet becomes a page of 256 x 256
    s = torch.arange(N, device=dev).float() - MID
    a, b = torch.meshgrid(s, s, indexing="ij")
    g = torch.stack([b, a], -1) / (m * c["node"])
    h = F.grid_sample(h[keep][:, None], g.expand(len(keep), -1, -1, -1), mode="bilinear", padding_mode="border", align_corners=True)[:, 0]
    box = None
    if c["core"]:                                                                           # only the pages that cross the core, and of each the part that does
        inside = torch.stack([((a[..., None] * e1 + b[..., None] * e2 + H[..., None] * n).abs() <= c["core"] + c["far"]).all(-1) for H in h])
        use = inside.flatten(1).sum(1) > 60
        h, inside = h[use], inside[use]
        if not len(h):
            return torch.zeros((N,) * 3, device=dev), torch.zeros((N,) * 3, device=dev), 0
        box = [tuple(window(line) for line in (p.any(1), p.any(0))) for p in inside]
        order = sorted(range(len(h)), key=lambda j: [q.stop - q.start for q in box[j]])     # pages of the same size go through the network together
        h, box = h[order], [box[j] for j in order]
    R = 8 + max(abs(v) for v in c["shifts"])
    layers = torch.arange(-R, R + 1, device=dev).float()[:, None, None, None]
    edge = torch.hann_window(N, periodic=False, device=dev).clamp_min(.02)
    edge = edge[:, None] * edge + c["border"]                                                       # the middle of a page is read better than its border
    M = torch.zeros((2, N, N, 2 * r + 1), device=dev)                                       # ink * weight and weight, in the frame of the sheets
    scan = ct.float()[None, None]
    chosen, done = pages_for_second(h, box), []
    for i in range(0, len(h), batch):
        H = h[i:i + batch]
        P = MID + a[..., None] * e1 + b[..., None] * e2 + H[..., None] * n
        across = torch.linalg.cross(P[:, 2:, 1:-1] - P[:, :-2, 1:-1], P[:, 1:-1, 2:] - P[:, 1:-1, :-2])
        across = F.pad(unit(across).permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate").permute(0, 2, 3, 1)
        across = across * torch.sign((across @ n).mean((1, 2)))[:, None, None, None]
        V = torch.stack([F.grid_sample(scan, ((p + layers * q).flip(-1) / MID - 1)[None], mode="bilinear", align_corners=True)[0, 0]
                         for p, q in zip(P, across)])
        ok = ((P > 1) & (P < N - 2)).all(-1) & (V[:, R] > 0)
        Z = torch.stack([V[:, R + v - 8:R + v + 9] for v in c["shifts"]], 1).flatten(0, 1)  # 17 layers around each depth
        Z = Z if inwards else Z.flip(1)
        k = len(c["shifts"])
        Z = normalise(Z, ok.repeat_interleave(k, 0))
        ink = (reader(Z).view(-1, k, N, N) / k).sum(1)
        Y = None
        if second is not None and c["second"]:                                              # the same layers, on the grey scale that Studio learned
            k2 = len(c["second"])
            mine = [j for j in range(len(H)) if chosen[i + j]]
            Y = ink.new_full((len(H), N, N), float("nan"))
            if mine:
                y = Z.view(-1, k, 17, N, N)[mine][:, [c["shifts"].index(v) for v in c["second"]], :16].flatten(0, 1)
                y, where = (105 + 30 * y).clamp(0, 200) / 255, [box[i + j] if box else (slice(0, N),) * 2 for j in mine for _ in range(k2)]
                full = y.new_full((len(y), N, N), float("nan"))
                for size, js in itertools.groupby(range(len(y)), key=lambda j: [q.stop - q.start for q in where[j]]):
                    js = list(js)
                    for u in range(0, len(js), c["group"]):
                        part = js[u:u + c["group"]]
                        for j, x in zip(part, second(torch.stack([y[(j, slice(None), *where[j])] for j in part]))):
                            full[(j, *where[j])] = x
                Y[mine] = full.view(len(mine), k2, N, N).mean(1)
        lean = (across @ n).abs()                                                           # 1 where the page is flat, less where it is steep
        done += [(H[t], ink[t], lean[t], ok[t], None if Y is None else Y[t]) for t in range(len(H))]
    read = [(H, ok, Y) for H, _, _, ok, Y in done if Y is not None and bool(torch.isfinite(Y).any())]
    for t, (H, ink, lean, ok, Y) in enumerate(done):
        if Y is not None:
            if not chosen[t]:
                Y = borrowed(H, read)
            p = ink.clamp(1e-3, .999)
            p = torch.log(p / (1 - p))
            both = torch.sigmoid((1 - c["second_share"]) * p + c["second_share"] * c["second_scale"] * Y)
            ink = torch.where(torch.isfinite(Y), both, ink)                                 # nothing near to borrow from: argus-v3 alone
        near = int(c["far"] / float(torch.where(ok, lean, 1.).min().clamp_min(.04))) + 2    # no depth farther than this from a page gets its ink
        near = torch.arange(-near, near + 1, device=dev)
        i = H.round().long()[..., None] + near                                              # the depths around each pixel
        d = (i - H[..., None]) * lean[..., None]
        d = torch.exp(-d ** 2 / (2 * c["thick"] ** 2)) * (d.abs() <= c["far"]) * (i.abs() <= r) * (edge * ok)[..., None]
        i = (i + r).clamp(0, 2 * r)
        M[0].scatter_add_(-1, i, d * ink[..., None])
        M[1].scatter_add_(-1, i, d)

    out = torch.empty((2, N, N, N), device=dev)
    for z in range(0, N, 32):                                                               # from the frame of the sheets back to the voxels
        Q = torch.stack(torch.meshgrid(s[z:z + 32], s, s, indexing="ij"), -1)
        Q = torch.stack([Q @ n / r, Q @ e2 / MID, Q @ e1 / MID], -1)
        out[:, z:z + 32] = F.grid_sample(M[None], Q[None], mode="bilinear", padding_mode="zeros", align_corners=True)[0]
    if c["core"]:
        near = (s.abs() <= c["core"]).float()
        out *= near[:, None, None] * near[None, :, None] * near[None, None, :]
    return out[0] / out[1].clamp_min(1e-6), out[1], len(h)


@torch.no_grad()
def read_cube(ct, axis, dino, reader, batch=(1, 4), second=None):
    """The whole method on one cube: uint8 (256,256,256) -> uint8 (3,256,256,256): ink (0 = not read, 1 to 255 = 0 to 1), confidence, and where
    the papyrus is, one voxel in 64, only to count what stays unread. Also returns the number of sheets.
    The cube, two numbers for the axis of the scroll and the networks: nothing else enters.
    batch: how many crops, and how many sheets, go through the networks together. It changes the speed, not the method."""
    c = CFG
    ink, weight, sheets = read_sheets(ct, dino(ct, batch[0]), axis, reader, batch[1], second)
    p = ink.clamp(1e-3, .999)
    p = torch.sigmoid(c["slope"] * torch.log(p / (1 - p)))
    ink, sure = (1 + 254 * p).round().clamp(1, 255), (255 * (weight / c["sure"]).clamp(0, 1)).round()
    out = torch.zeros((3, N, N, N), dtype=torch.uint8, device=ct.device)
    out[:2] = torch.where((weight > c["seen"]) & (ct > 0), torch.stack([ink, sure]), 0.)
    out[2, ::4, ::4, ::4] = ct[::4, ::4, ::4] > ct.sum() / (ct > 0).sum()                   # papyrus: brighter than the mean of what was scanned
    return out, sheets


# --------------------------------------------------------------------------------------------------------- the whole volume, cube by cube
def umbilicus(path):
    """Centre of the scroll (y,x) at a given z, from a VC3D umbilicus file: straight lines between its control points."""
    data = fetch(path)
    if data is None:
        raise SystemExit(f"{path}: there is no such umbilicus file")
    try:
        p = np.array(sorted((q["z"], q["y"], q["x"]) for q in json.loads(data)["control_points"]), float)
        if not len(p):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise SystemExit(f"{path}: this is not an umbilicus file as VC3D writes it. It must be a JSON like "
                         '{"control_points": [{"z": 0, "y": 3900, "x": 4100}, {"z": 9000, "y": 4000, "x": 4050}]}, in voxels of this scan') from None
    return lambda z: np.array([np.interp(z, p[:, 0], p[:, 1]), np.interp(z, p[:, 0], p[:, 2])])


def lattice(roi, step, shape, points=None):
    """Corners of the cubes that touch the region, on a lattice fixed to the volume: the result does not depend on where the region starts.
    With points (n,3), only the cubes that hold at least one of them."""
    off, axes = (N - step) // 2, []
    for lo, hi, size in zip(roi[::2], roi[1::2], shape):
        lo, hi = max(0, lo), min(size, hi)
        axes.append([k for k in range((lo + off - N) // step * step - off, hi, step) if k + N > lo])
    cubes = list(itertools.product(*axes))
    if points is not None:
        near = set()
        for d in itertools.product((0, 1), repeat=3):
            q = ((points + off) // step - d).astype(int) * step - off
            near |= set(map(tuple, q[((points >= q) & (points < q + N)).all(1)].tolist()))
        cubes = [o for o in cubes if o in near]
    return cubes


def occupied(vol, cubes):
    """The cubes in which something was scanned, as the smallest level of the pyramid shows it (all of them, if there is no pyramid). Around the
    scroll a scan is empty: most cubes need not be downloaded. Cubes are only left out here, and only where that level is zero in the whole cube and
    around it; nothing of it is read as papyrus. Some of those left out are opened, to be sure that the level belongs to this scan."""
    small, k = vol.smallest() or (None, None)
    if small is None or not cubes:
        return cubes
    lo = [max(0, min(v) // q - 1) for v, q in zip(zip(*cubes), k)]
    hi = [min(size, (max(v) + N - 1) // q + 2) for v, q, size in zip(zip(*cubes), k, small.sh)]
    if math.prod(b - a for a, b in zip(lo, hi)) > 2 ** 30:                                  # a pyramid of few levels: too much to look at
        return cubes
    seen = small.cube(lo, [b - a for a, b in zip(lo, hi)]) > 0
    full = [o for o in cubes if seen[tuple(slice(max(0, v // q - 1 - a), (v + N - 1) // q + 2 - a) for v, q, a in zip(o, k, lo))].any()]
    out = sorted(set(cubes) - set(full))
    if any((vol.cube(o, N) > 0).mean() >= CFG["scanned"] for o in out[::len(out) // 24 + 1]):
        print("the smallest level of the pyramid does not agree with the scan: every cube will be opened", flush=True)
        return cubes
    print(f"{len(cubes)} cubes in the region; the smallest level of the pyramid is empty in {len(out)} of them: left out", flush=True)
    return full


def write(path, data):
    """Bytes to a file that is there whole or not at all."""
    t = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(t, "wb") as f:
        f.write(data)
    os.replace(t, path)


class Output:
    """The result on disk. OUT.cubes holds one file per cube: that is what a stopped run starts again from. OUT is the Zarr: each block of 128
    voxels is the weighted average of the cubes that touch it, and is written when all of them are done."""
    BLOCK = 128

    def __init__(self, path, shape, roi, um, cubes, settings, part=0):
        import numcodecs
        self.path, self.shape, self.roi, self.cubes, self.done = path, shape, roi, cubes, set()
        self.count, self.lock = f"{path}.cubes/papyrus{part}.txt", threading.Lock()         # each machine counts in a file of its own
        self.zip = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)
        settings = dict(settings, roi=roi, cubes=hashlib.sha256(json.dumps(cubes).encode()).hexdigest()[:16])
        mine, f = json.dumps(settings, sort_keys=True), path + ".cubes/settings.json"
        if not os.path.exists(f):
            write(f, mine.encode())
        elif open(f).read() != mine:
            raise SystemExit(f"{path} was started with another volume, region or settings: give another --out")

        array = dict(shape=shape, chunks=[self.BLOCK] * 3, dtype="|u1", fill_value=0, order="C", filters=None, dimension_separator="/",
                     compressor=self.zip.get_config(), zarr_format=2)
        level = dict(path="0", coordinateTransformations=[dict(type="scale", scale=[um] * 3)])
        about = dict(values="0 = not read, 1..255 = ink 0..1", slab_voxels=5, settings=settings)
        image = dict(version="0.4", name="ink", axes=[dict(name=a, type="space", unit="micrometer") for a in "zyx"], datasets=[level])
        for name, data in ((".zgroup", dict(zarr_format=2)), (".zattrs", dict(multiscales=[image], ink3d=about)),
                           ("0/.zarray", array), ("confidence/.zarray", array)):
            write(f"{path}/{name}", json.dumps(data, indent=1).encode())

        t = (torch.arange(N).float() + .5) / N
        self.weight = (torch.sin(math.pi * t) ** 2).clamp_min(1e-3).numpy()                 # raised cosine, never zero
        self.touch = collections.defaultdict(list)                                          # the cubes of every block
        for o in cubes:
            for b in self.blocks(o):
                self.touch[b].append(o)

    def file(self, o):
        return f"{self.path}.cubes/{o[0]}_{o[1]}_{o[2]}.ink"

    def blocks(self, o):
        """The blocks that cube o touches."""
        k = self.BLOCK
        return itertools.product(*(range(max(0, a) // k, (min(a + N, size) - 1) // k + 1) for a, size in zip(o, self.shape)))

    def share(self, o, b):
        """What cube o and block b have in common: slices of the cube and slices of the block."""
        k = self.BLOCK
        lo, hi = [max(q * k, a) for q, a in zip(b, o)], [min(q * k + k, a + N) for q, a in zip(b, o)]
        return tuple(tuple(slice(i - c, j - c) for i, j, c in zip(lo, hi, corner)) for corner in (o, [q * k for q in b]))

    def save(self, o, a):
        """A cube in one file, packed block by block, so that the averaging opens only the piece it needs. None, an empty cube, is an empty file."""
        if a is None:
            return write(self.file(o), b"")
        index, data = {}, b""
        for b in self.blocks(o):
            piece = self.zip.encode(np.ascontiguousarray(a[(slice(None), *self.share(o, b)[0])]))
            index["%d_%d_%d" % b] = (len(data), len(piece))
            data += piece
        head = json.dumps(index).encode()
        write(self.file(o), len(head).to_bytes(4, "little") + head + data)

    def piece(self, o, b):
        """The part of cube o that falls into block b, uint8 (3,..), or None if the cube is empty."""
        with open(self.file(o), "rb") as f:
            n = f.read(4)
            if not n:
                return None
            if n == b"gone":
                raise LookupError(f"{self.path}: a block is missing and its cubes are already deleted (see --keep). Start again with another --out")
            n = int.from_bytes(n, "little")
            start, size = json.loads(f.read(n))["%d_%d_%d" % b]
            f.seek(4 + n + start)
            return np.frombuffer(self.zip.decode(f.read(size)), np.uint8).reshape(3, *(s.stop - s.start for s in self.share(o, b)[0]))

    def average(self, b):
        """Write one block: the mean of its cubes, weighted by position and confidence; 0 where too little of the weight was really read.
        The voxels of papyrus in it, and those that stayed unread, are counted in a file."""
        ink, read, total = (np.zeros((self.BLOCK,) * 3, np.float32) for _ in range(3))
        papyrus = np.zeros((self.BLOCK,) * 3, bool)
        for o in self.touch[b]:
            try:
                a, (s, to) = self.piece(o, b), self.share(o, b)
            except LookupError:
                if self.written(b):                                                         # by another machine, a moment ago
                    return
                raise
            if a is not None:
                w = self.weight[s[0]][:, None, None] * self.weight[s[1]][None, :, None] * self.weight[s[2]][None, None]
                total[to] += w
                w = w * (a[1] / np.float32(255))
                ink[to] += w * a[0]
                read[to] += w
                papyrus[to] |= a[2] > 0
        share = read / np.maximum(total, 1e-12)
        ok = share >= CFG["solid"]
        for i in range(3):                                                                  # nothing outside the region asked for
            r = np.arange(self.BLOCK) + b[i] * self.BLOCK
            r = ((r >= self.roi[2 * i]) & (r < self.roi[2 * i + 1])).reshape([-1 if j == i else 1 for j in range(3)])
            ok, papyrus = ok & r, papyrus & r
        with self.lock, open(self.count, "a") as f:
            f.write("%d %d %d %d %d\n" % (*b, papyrus.sum(), (papyrus & ~ok).sum()))
        for name, v in (("confidence", 255 * share), ("0", ink / np.maximum(read, 1e-12))):  # the ink last: it says that the block is done
            write("%s/%s/%d/%d/%d" % (self.path, name, *b), self.zip.encode(np.where(ok, np.rint(v), 0).astype(np.uint8)))

    def written(self, b):
        return os.path.exists("%s/0/%d/%d/%d" % (self.path, *b))

    def blend(self, clean=False):
        """Average every block that is ready and not on disk yet. With clean, free the cubes that no other block needs. Returns the cubes missing."""
        names = set(os.listdir(self.path + ".cubes"))
        here = {o for o in self.cubes if os.path.basename(self.file(o)) in names}
        ready = sorted(b for b, v in self.touch.items() if b not in self.done and all(o in here for o in v))
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(self.average, [b for b in ready if not self.written(b)]))
        self.done |= set(ready)
        for o in {o for b in ready for o in self.touch[b]} if clean else ():
            if os.path.getsize(self.file(o)) > 4 and all(b in self.done for b in self.blocks(o)):
                write(self.file(o), b"gone")
        return len(self.cubes) - len(here)

    def report(self, clean=False):
        """Average what is ready; say what is missing, and how much of the papyrus no cube has read."""
        missing, blocks = self.blend(clean), {}
        for f in os.listdir(self.path + ".cubes"):
            if f.startswith("papyrus"):
                blocks.update({tuple(v[:3]): v[3:] for v in np.loadtxt(f"{self.path}.cubes/{f}", int, ndmin=2).tolist()})
        papyrus, unread = (sum(v[i] for v in blocks.values()) for i in (0, 1))
        print(f"{missing} cubes missing, {len(blocks)} blocks written; {unread / max(1, papyrus):.2%} of the papyrus in them was read by no cube", flush=True)


def run(a):
    """Read a volume, or a region of it, cube by cube."""
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    said = re.findall(r"(\d+(?:\.\d+)?)um", a.volume)                                       # the name of the scan is the last to say it, after its folders
    if not a.micron and (not said or re.search(r"\.zarr/+0*[1-9]\d*/*$", a.volume)):         # and it speaks of level 0
        raise SystemExit("the address of the volume does not say how large a voxel is (of this level): give --micron")
    um = a.micron or float(said[-1])
    if um * N > 2500:
        raise SystemExit(f"{N} voxels of {um} um are more than the 2.5 mm that the rules allow")
    if um < 7:
        raise SystemExit(f"voxels of {um} um are too small: both networks learned on scans of 8 to 9.6 um and would answer nonsense. Give the 8-9 um "
                         "volume of this scroll, or the level of the pyramid that has such voxels, with their size, and an umbilicus in the voxels of that level: --volume SCAN.zarr/2 --micron 9.6")
    axis, vol = umbilicus(a.umbilicus), Volume(a.volume, threads=48)
    vol.keep = 2 ** 29 // int(np.prod(vol.ch))                                              # half a gigabyte of the scan stays in memory
    roi = list(a.roi or ()) + [v for size in vol.sh for v in (0, size)][len(a.roi or ()):]
    cubes = occupied(vol, lattice(roi, CFG["step"], vol.sh, np.load(a.points)["zyx"] if a.points else None))
    if not cubes:
        raise SystemExit("nothing was scanned in this region: check --roi")
    out = Output(a.out, vol.sh, roi, um, cubes, dict(CFG, volume=a.volume, umbilicus=a.umbilicus, micron=um), a.part)
    if a.processes > 1 and a.copy is None:
        return team(a, out)
    mine = sorted(cubes, key=lambda o: ([(v + N) // 768 for v in o], o))                    # neighbours together: they share the chunks of the scan
    for i, n in ((a.part, a.parts), (a.copy or 0, a.processes)):                            # the share of this machine, then of this copy
        mine = mine[len(mine) * i // n:len(mine) * (i + 1) // n]
    todo = [o for o in mine if not os.path.exists(out.file(o))]
    print(f"{len(cubes)} cubes, {len(mine)} for this run, {len(mine) - len(todo)} of them already done; {dev}", flush=True)
    if todo:
        argus, dino, studio = download(a.weights)
        reader, dino, second = SheetReader(argus, dev), DinoVol(dino, dev), SecondReader(studio, dev) if CFG["second"] else None
    fetching, saving = ThreadPoolExecutor(1), ThreadPoolExecutor(2)                         # one cube is fetched at a time, by 48 threads
    coming, leaving, blending, t0, read, sheets = collections.deque(), collections.deque(), None, time.time(), 0, 0
    for i, o in enumerate(todo):
        while len(coming) < min(3, len(todo) - i):                                          # the next cubes are fetched while this one is read
            coming.append(fetching.submit(vol.cube, todo[i + len(coming)], N))
        ct, cube = coming.popleft().result(), None
        if (ct > 0).mean() >= CFG["scanned"]:
            cube, n = read_cube(torch.from_numpy(ct).to(dev), axis(o[0] + N // 2) - o[1:], dino, reader, a.batch, second)
            cube, read, sheets = cube.cpu().numpy(), read + 1, sheets + n
        leaving.append(saving.submit(out.save, o, cube))
        if len(leaving) > 2:
            leaving.popleft().result()
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            card = f", card {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB" if dev.type == "cuda" else ""
            print(f"{i + 1}/{len(todo)}  {(time.time() - t0) / max(1, read):.1f} s a cube, {i + 1 - read} empty, "
                  f"{sheets / max(1, read):.0f} sheets a cube{card}", flush=True)
        if (i + 1) % 200 == 0 and a.copy is None and (blending is None or blending.done()):
            blending = saving.submit(out.blend, not a.keep)
    for job in [*leaving, *([blending] if blending else [])]:
        job.result()
    if a.copy is None:
        out.report(not a.keep)


def team(a, out):
    """Several copies of this program share the cubes on one card; this one only averages what they finish."""
    download(a.weights)
    copies, last = [], time.time()
    for i in range(a.processes):
        log = open(f"{a.out}.cubes/part{a.part}_copy{i}.log", "a")
        command = [sys.executable, "-u", os.path.abspath(__file__), *sys.argv[1:], "--copy", str(i)]
        copies.append(subprocess.Popen(command, stdout=log, stderr=log))
    try:
        while any(c.poll() is None for c in copies) and not any(c.poll() for c in copies):
            time.sleep(5)
            if time.time() - last > 60:
                out.report(not a.keep)
                last = time.time()
    finally:
        for c in copies:
            if c.poll() is None:
                c.terminate()
    if any(c.returncode for c in copies):
        raise SystemExit(f"a copy stopped with an error: see {a.out}.cubes/part{a.part}_copy*.log")
    out.report(not a.keep)


# --------------------------------------------------------------------------------------------------------------- a test without weights
def papyrus():
    """A piece of rolled papyrus, 17 voxels from sheet to sheet, with letters painted on the inner face of every sheet. Returns the CT, the axis of
    the roll, a perfect fingerprint, the distance of every voxel from the nearest written face, and where the letters are."""
    rng, gap, axis = np.random.default_rng(0), 17., np.array([148., -230.])

    def winding(at):                                                                        # whole numbers are the written faces; length along the sheet
        z, y, x = (at.astype(np.float32).reshape(shape) for shape in ((-1, 1, 1), (1, -1, 1), (1, 1, -1)))
        r, t = np.hypot(y - axis[0], x - axis[1]).astype(np.float32), np.arctan2(y - axis[0], x - axis[1]).astype(np.float32)
        return (r + 4 * np.sin(z / 40) + 3 * np.sin(t * 14) + 2 * np.sin(z / 23 + t * 9)) / gap - t / (2 * np.pi), t * r
    f, along = winding(np.arange(N))
    sheet = np.rint(f)
    d = (f - sheet) * gap
    a, b = (along - 9 * sheet) % 60, (np.arange(N)[:, None, None] + 13 * sheet) % 50
    letter = (a > 12) & (b > 8) & (((a < 19) & (b < 42)) | ((a < 40) & (b < 15)))           # like a gamma, elsewhere on every sheet
    ct = np.where((d > -1) & (d < 5), 120, 25) + rng.normal(0, 6, d.shape).astype(np.float32)
    ct = np.where(letter & (np.abs(d) < 1.5), 215, ct).clip(1, 255).astype(np.uint8)

    f = torch.from_numpy(winding(1.5 + 4 * np.arange(N // 4))[0])                           # one random vector a winding, and a smooth way from one to the next
    f = f - f.min()
    k, t = f.long(), (f % 1)[..., None]
    t = t * t * (3 - 2 * t)
    code = unit(torch.from_numpy(rng.normal(size=(int(k.max()) + 2, 64)).astype(np.float32)))
    return torch.from_numpy(ct), axis, unit(code[k] * (1 - t) + code[k + 1] * t), d, letter


def selftest(mirror=False):
    """The geometry on synthetic papyrus, with a reader that only sees paint in the middle layers if the papyrus is in the layers it reads first:
    are the sheets followed, is the written side the right one, does the ink land where the paint is? Once on the whole cube and once on its core
    alone, which must give the same ink there. mirror: the axis on the other side."""
    ct, axis, prints, d, letter = papyrus()
    turn = (lambda v: v.flip(2)) if mirror else (lambda v: v)
    axis = [axis[0], N - 1 - axis[1]] if mirror else axis

    def reader(Z):
        return ((Z[:, 4:13].amax(1) > .75 * Z.amax((1, 2, 3))[:, None, None]) & (Z[:, :8].mean(1) > Z[:, 9:].mean(1))).float()
    core, whole = CFG["core"] or 72, None
    keep = CFG["core"]
    try:
        for CFG["core"], m in ((0, (slice(16, -16),) * 3), (core, (slice(N // 2 - 64, N // 2 + 64),) * 3)):     # near the border of a cube its neighbours do better
            t = time.time()
            cube, sheets = read_cube(turn(ct), axis, lambda ct, batch: turn(prints), reader)
            ink, face, paint = turn(cube[0]).numpy()[m], (np.abs(d) < .6)[m], letter[m]
            seen, on, off = (ink[face] > 0).mean(), ink[face & paint & (ink > 0)].mean() / 255, ink[face & ~paint & (ink > 0)].mean() / 255
            print(f"{'core' if CFG['core'] else 'whole cube'}: {sheets} sheets, {time.time() - t:.0f} s: {seen:.1%} of the written faces were read; ink {on:.2f} on the letters, {off:.2f} beside them")
            if not (seen > .9 and on > .55 and off < .05):
                raise SystemExit("SELFTEST FAILED")
            if whole is not None and np.abs(turn(whole).numpy()[m].astype(int) - ink).max() > 1:
                raise SystemExit("SELFTEST FAILED: the core differs from the whole cube")
            whole = cube[0]
    finally:
        CFG["core"] = keep
    print("SELFTEST PASSED")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--volume", help="OME-Zarr of the scan, voxels of 8-9 um: an address (https:// or s3://) or a folder")
    p.add_argument("--umbilicus", help="JSON with the centre of the scroll (control_points with z, y, x), as VC3D writes it")
    p.add_argument("--out", help="the Zarr to write; OUT.cubes beside it holds the cubes that still wait for their neighbours")
    p.add_argument("--weights", default="weights", help="folder of the three weight files")
    p.add_argument("--roi", type=int, nargs="+", help="z0 z1, or z0 z1 y0 y1 x0 x1, voxels, end excluded (default: everything)")
    p.add_argument("--micron", type=float, help="size of a voxel, if the name of the volume does not say it")
    p.add_argument("--step", type=int, choices=(128, 192), default=CFG["step"], help="distance between cubes (default 128)")
    p.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE", help="other settings (CFG) for an experiment, e.g. border=.3")
    p.add_argument("--points", help="npz with zyx (n,3): read only the cubes that hold these points (for evaluation)")
    p.add_argument("--part", type=int, default=0, help="which part of the cubes this machine reads, from 0")
    p.add_argument("--parts", type=int, default=1, help="into how many parts the cubes are split")
    p.add_argument("--processes", type=int, default=1, help="copies of the program on one large card")
    p.add_argument("--batch", type=int, nargs=2, default=(1, 4), metavar=("CROPS", "SHEETS"), help="how many crops go through DINOvol together, and "
                   "how many sheets through argus-v3 (default 1 4): speed and memory, not the result; 1 1 needs the least memory")
    p.add_argument("--keep", action="store_true", help="keep the cubes once averaged, 12 MB each (default: they are deleted)")
    p.add_argument("--device", help="cuda or cpu (default: the card, if there is one)")
    p.add_argument("--download", action="store_true", help="only fetch and check the weights")
    p.add_argument("--selftest", action="store_true", help="test without weights")
    p.add_argument("--copy", type=int, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.selftest:
        selftest()
    elif a.download:
        print("ok:", *download(a.weights))
    elif not (a.volume and a.umbilicus and a.out) or len(a.roi or ()) not in (0, 2, 6) or not 0 <= a.part < a.parts:
        p.error("--volume, --umbilicus and --out are needed; --roi takes 2 or 6 numbers; --part goes from 0 to --parts minus 1")
    else:
        CFG.update(step=a.step, **{k: tuple(int(i) for i in v.split(",") if i) if isinstance(CFG[k], tuple) else type(CFG[k])(v) for k, v in (t.split("=") for t in a.set)})
        if 2 * CFG["core"] < CFG["step"]:                                                     # the cores must cover everything between them
            CFG["core"] = 0
        run(a)


if __name__ == "__main__":
    main()
