"""Supplemental shapes; report families separately, not as Judge weights."""
def cases():
    types = [(4, 'u1', 1), (1, 'u2', 2), (27, 'u2', 2), (0, 'u4', 4), (9, 'u8', 8)]
    for dt, storage, eb in types:
        for run in [56, 64, 72, 80, 96, 100, 112, 120, 126, 128]:
            if run % eb:
                continue
            for batch, h, w in [(1, 7, 11), (2, 17, 19), (2, 31, 37)]:
                dims = [batch, h, w, run // eb]
                perm = [0, 2, 1, 3]
                for bias in [0, 32]:
                    yield (f'feature_r{run}_b{batch}_h{h}_w{w}_dt{dt}_off{bias}',
                           dims, perm, [dims[i] for i in perm], True, dt, storage, bias)
        for rows, cols in [(17, 256), (20, 256), (31, 256), (33, 257), (64, 64),
                           (128, 128), (129, 131), (200, 100), (257, 131), (512, 512)]:
            for bias in [0, 32, 512-eb]:
                yield (f'rect_r{rows}_c{cols}_dt{dt}_off{bias}', [rows, cols],
                       [1, 0], [cols, rows], True, dt, storage, bias)
    for dt, storage, eb in types[1:]:
        for batches in [7, 16, 21, 48]:
            for rows, cols in [(16, 128), (20, 64), (31, 256)]:
                for bias in [0, 32]:
                    yield (f'batch_b{batches}_r{rows}_c{cols}_dt{dt}_off{bias}',
                           [batches, rows, cols], [0, 2, 1], [batches, cols, rows],
                           True, dt, storage, bias)


if __name__ == '__main__':
    import sys
    sys.path.insert(0, '/workspace/ctd_v78_hw')
    import hardware77 as hw
    hw.cases = cases
    hw.main()
