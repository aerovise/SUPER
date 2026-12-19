#!/usr/bin/env python3
"""Compare two render_equiv outputs: same pose count, same point count per pose, points equal within a tolerance
(default 0: bit-identical). Exit status 0 only when identical; a truncated or corrupt file exits with a message.
usage: compare_clouds.py a.bin b.bin [tol]"""
import struct
import sys


def read(path):
    data = open(path, "rb").read()
    off, poses = 0, []
    while off < len(data):
        if off + 4 > len(data):
            sys.exit("%s: truncated (count header cut at byte %d of %d)" % (path, off, len(data)))
        (n,) = struct.unpack_from("<i", data, off)
        off += 4
        if n < 0 or off + 16 * n > len(data):
            sys.exit("%s: truncated or corrupt (pose %d claims %d points, %d bytes left)"
                     % (path, len(poses), n, len(data) - off))
        poses.append(struct.unpack_from("<%df" % (4 * n), data, off))
        off += 16 * n
    return poses


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    a, b = read(sys.argv[1]), read(sys.argv[2])
    tol = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    ok = len(a) == len(b)
    if not ok:
        print("pose count differs: %d vs %d" % (len(a), len(b)))
    for i, (pa, pb) in enumerate(zip(a, b)):
        na, nb = len(pa) // 4, len(pb) // 4
        if na != nb:
            print("pose %d: count differs %d vs %d" % (i, na, nb))
            ok = False
            continue
        worst = max((abs(x - y) for x, y in zip(pa, pb)), default=0.0)
        print("pose %d: %d points, max abs diff %.3g" % (i, na, worst))
        if worst > tol:
            ok = False
    print("IDENTICAL within %g" % tol if ok else "DIFFERENT")
    sys.exit(0 if ok else 1)


main()
