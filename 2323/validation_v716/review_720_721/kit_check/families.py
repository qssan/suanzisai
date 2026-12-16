"""Deterministic synthetic CTD replay inputs. No measured timings or assumed routes.

make(family_id, seed, count=128) returns concrete shape attributes and independent
GM byte biases. For reshape-before the permutation applies to shape_attr; for
reshape-after it applies to x_shape. Names identify generation parameters only.
"""
from math import prod
from random import Random

FAMILIES = dict(enumerate((
    'tiny_swap', 'tiny_batch', 'descriptor_cliff', 'gather_cliff',
    'subblock_rows', 'padded_rows', 'byte_odd', 'byte_grid',
    'wide_grid', 'dense_tails', 'short_batches', 'batch_cutover',
    'attention', 'nhwc_to_nchw', 'nhwc_swap', 'wide_runs',
    'odd_runs', 'mixed_rank', 'reverse_rank', 'interleaved_axes',
    'singleton_axes', 'reshape_before', 'reshape_after', 'identity',
), 1))
_WIDTH = {2: 1, 4: 1, 1: 2, 27: 2, 6: 2, 7: 2, 0: 4, 3: 4, 8: 4, 9: 8, 10: 8}
_DT = tuple(_WIDTH)
_BYTE = (2, 4)
_HALF = (1, 27, 6, 7)
_WORD = (0, 3, 8)
_I64 = (9, 10)
_BIASES = (0, 0, 0, 1, 15, 31, 32, 32, 33, 63, 127, 255, 256, 480, 508, 510, 511, 511)
_LIMIT = 1 << 20


def _geometry(k, r):
    """Return dtype, logical source at permutation, and output axes."""
    pick, n = r.choice, r.randint
    dt = pick(_DT)
    swap = [1, 0]
    batch = [0, 2, 1]
    if k == 1:
        return dt, [n(2, 11), n(2, 12)], swap
    if k == 2:
        return dt, [n(2, 12), n(2, 8), n(2, 9)], batch
    if k in (3, 4):
        # Vary full runs near 4095 or payload words near 8192. These are
        # hypotheses to replay, not assertions about the selected DMA or LUT.
        h = pick((3, 4, 5, 7, 8, 9, 11, 13, 16, 17, 31, 32, 33, 64))
        if k == 4:
            dt = pick(_HALF + _WORD + _I64)
        target = 4095 if k == 3 else 8192 // max(1, _WIDTH[dt] // 4)
        w = target // h + pick((-2, -1, 0, 0, 1, 1, 2, 3))
        return dt, [h, w], swap
    if k == 5:
        dt = pick(_HALF + _WORD)
        h = n(5, 31 // _WIDTH[dt])
        return dt, [h, pick((255, 256, 257, 4095 // h, n(250, 840))) + n(-2, 2)], swap
    if k == 6:
        dt = pick(_HALF + _WORD + _I64)
        h = pick((1, 2, 3, 4)) * (32 // _WIDTH[dt]) + pick((-1, 1, 3))
        return dt, [h, pick((63, 64, 65, 126, 127, 128, 129, 255, n(41, 267)))], swap
    if k == 7:
        h = pick((31, 63, 127, 255, 257)) + 2 * n(-3, 3)
        w = pick((33, 65, 129, 131)) + 2 * n(-3, 3)
        return pick(_BYTE), [h, w], swap
    if k == 8:
        h, w = 32 * n(2, 16), 32 * n(2, 16)
        return pick(_BYTE), [h, w], swap
    if k == 9:
        dt = pick(_HALF + _WORD + _I64)
        return dt, [32 * n(2, 8), 16 * n(4, 16)], swap
    if k == 10:
        dt = pick(_HALF + _WORD + _I64)
        return dt, [pick((32, 64, 128)) + n(-2, 2), pick((64, 128, 256)) + n(-3, 3)], swap
    if k == 11:
        return dt, [n(2, 11), n(15, 32), pick((32, 48, 63, 64, 65, 80, 96, 128))], batch
    if k == 12:
        # Choose 512-byte-multiple batch sizes close to the two dispatch cuts.
        dt = pick(_HALF + _WORD + _I64)
        h = pick((16, 18, 20, 22, 24, 26, 28, 30))
        w = pick((64, 128, 192, 256))
        bsize = h * w * _WIDTH[dt]
        if bsize < 2048 or bsize > 16384 or bsize % 512:
            return None
        b = max(2, pick((71680, 81920)) // bsize + n(-1, 2))
        return dt, [b, h, w], batch
    if k == 13:
        return dt, [n(2, 5), n(7, 39), pick((3, 4, 8, 12)), pick((8, 16, 32, 40, 64))], [0, 2, 1, 3]
    if k in (14, 15):
        c = pick((3, 5, 6, 12, 24, 31, 48, 63, 64, 65, 80, 96, 100, 127))
        return pick(_BYTE + _BYTE + _HALF), [n(2, 5), n(3, 12), n(3, 13), c], (
            [0, 3, 1, 2] if k == 14 else [0, 2, 1, 3])
    if k in (16, 17):
        if k == 16:
            width = pick((32, 64, 96, 128, 160, 192, 256, 384, 512, 1024))
        else:
            dt = pick(_BYTE)
            width = pick((3, 5, 7, 9, 15, 17, 31, 33, 63, 65, 127, 129, 255, 257, 511, 513))
        return dt, [n(2, 5), n(3, 11), n(3, 12), width // _WIDTH[dt]], [0, 2, 1, 3]
    if k == 18:
        rank = n(5, 8)
        d = [n(2, 4) for _ in range(rank)]
        p = r.sample(range(rank), rank)
        return dt, d, p if p != list(range(rank)) else p[::-1]
    if k in (19, 20):
        rank = n(7, 16) if k == 19 else n(5, 12)
        d = [2] * rank
        if r.randrange(3):
            d[n(0, rank - 1)] = pick((3, 4, 5))
        axes = list(range(rank))
        return dt, d, axes[::-1] if k == 19 else axes[::2] + axes[1::2]
    if k == 21:
        d = [n(3, 15), n(2, 9), n(2, 7), n(2, 12)]
        for _ in range(n(1, 5)):
            d.insert(n(0, len(d)), 1)
        return dt, d, list(range(len(d)))[::-1]
    if k in (22, 23):
        d = [n(2, 6), n(3, 12), n(3, 19), n(2, 16)]
        return dt, d, pick(([0, 2, 1, 3], [3, 0, 2, 1], [2, 0, 3, 1]))
    d = [n(2, 7), n(2, 16), n(4, 48), n(2, 12)]
    return dt, d, list(range(len(d)))


def make(family, seed, count=128):
    """Return distinct replay rows. The same family and seed preserve prefixes."""
    if family not in FAMILIES or not isinstance(seed, int) or not isinstance(count, int) or count < 0:
        raise ValueError("family must be 1..24, seed an integer and count a nonnegative integer")
    r = Random(f'ctd719-{family}-{seed}')
    rows, seen, geom = [], set(), set()
    for _ in range(200 * count):
        if len(rows) == count:
            break
        sample = _geometry(family, r)
        if sample is None:
            continue
        dt, d, p = sample
        size = prod(d) * _WIDTH[dt]
        if not 0 < size <= _LIMIT:
            continue
        first = family != 22 and (family == 23 or bool(r.getrandbits(1)))
        out = [d[i] for i in p]
        x = d[:] if first else [prod(d[:2]), *d[2:]]
        y = [out[0], prod(out[1:])] if family == 23 else out
        attr = y[:] if first else d[:]
        xb, yb = r.choice(_BIASES), r.choice(_BIASES)
        shape = (dt, tuple(d), tuple(p), first)
        ident = (shape, xb, yb)
        if ident in seen or (len(rows) < 128 and shape in geom):
            continue
        seen.add(ident)
        geom.add(shape)
        rows.append(dict(name=f'syn{family:02d}_s{seed}_{len(rows):06d}', dtype_id=dt,
                         x_shape=x, perm=p, shape_attr=attr, transpose_first=first, y_shape=y,
                         total_bytes=size, x_bias=xb, y_bias=yb))
    if len(rows) != count:
        raise ValueError('Requested count exceeds available distinct replay configurations')
    return rows


if __name__ == '__main__':
    for k, name in FAMILIES.items():
        samples = make(k, 719)
        assert samples == make(k, 719, len(samples))
        for a in samples:
            x, y, attr = a['x_shape'], a['y_shape'], a['shape_attr']
            d = x if a['transpose_first'] else attr
            assert sorted(a['perm']) == list(range(len(d)))
            assert min(x + y + attr) >= 1 and prod(x) == prod(y) == prod(attr)
            assert (attr if a['transpose_first'] else [d[i] for i in a['perm']]) == y
            assert prod(x) * _WIDTH[a['dtype_id']] == a['total_bytes'] <= _LIMIT
        print(k, name, len(samples), max(a['total_bytes'] for a in samples))
