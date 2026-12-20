"""Arithmetic checks for audited kernel branches; no device execution."""
from __future__ import annotations


def a32(n: int) -> int:
    return (n + 31) & ~31


def main() -> None:
    half_cases = 0
    for width in list(range(16, 513, 16)) + [1024, 2048, 4096]:
        active_values = set(range(1, min(width, 128) + 1))
        active_values.update((width - 1, width, max(1, width // 2 + 1)))
        for active in sorted(active_values):
            for c in range(0, active, 16):
                assert c + 15 < width
                assert a32(active * 2) >= (c + 16) * 2
                half_cases += 1
    print(f"2323 HalfGrid bounds and padded read: PASS {half_cases} arithmetic cases")

    max_a = (0, None)
    for n in range(1, 2049):
        for c in range(1, 16):
            if n * c > 2048:
                break
            for size in (2, 4):
                # labelCount <= classes; max is labelCount == classes.
                total = a32(n * c * 4) + a32(n * c * size) + a32(n * c * 4) + a32(n * size)
                if total > max_a[0]:
                    max_a = (total, (n, c, size))

    max_b = (0, None)
    count = 0
    for n in range(1, 65):
        for c in range(16, 257):
            if n * c > 2048:
                continue
            for size in (2, 4):
                unit = 32 // size
                stride = ((c + unit - 1) // unit * unit) if c <= 64 else ((c + 63) // 64 * 64)
                total_stride = n * stride
                pad = (total_stride + 7) & ~7
                rows_pad = (n + 7) & ~7
                chunks = (stride >> 6) if stride > 64 else 1
                row_sum = (n * chunks + 63) & ~63
                parts = [a32(n * c * 4), a32(total_stride * size), pad * 4 if size == 2 else 0,
                         a32(n * c * 4), (pad * 4 + row_sum * 2) * 4,
                         (rows_pad * 16 + 64 * rows_pad * 2) * 4 if n > 1 and stride <= 64 else 0,
                         a32(n * size)]
                assert all(x % 32 == 0 for x in parts)
                assert pad * 4 + 2 * row_sum <= parts[4] // 4
                total = sum(parts)
                if total > max_b[0]:
                    max_b = (total, (n, c, size, stride))
                count += 1
    assert max_a[0] < 140 * 1024 and max_b[0] < 140 * 1024
    print(f"2327 SmallTiny A max UB {max_a[0]} B, shape={max_a[1]}")
    print(f"2327 SmallTiny B max UB {max_b[0]} B, shape={max_b[1]}, {count} shape/dtype checks: PASS")

    for width in (768,):
        full = width // 64
        cols = width // 8
        rem = cols - 64
        raw_step = min(255 // full, 1024 // (cols + 1))
        step = raw_step // 8 * 8
        assert step >= 8 and step * cols + step <= 1024
        assert step * full <= 255
        assert all((r * cols * 4) % 32 == 0 for r in range(0, 513, step))
        assert rem > 0
        print(f"2326 V61C width={width}, stepR={step}, UB work <=1024 floats, 32B offsets: PASS")


if __name__ == "__main__":
    main()
