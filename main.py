#!/usr/bin/env python3
"""Shortest Path Blitz solver.

Reads one case from /input/<id>.in (the only file in /input) and writes one
answer per query to /output/<id>.out.

Input:  N M Q, then M lines "u v w" (directed edge u -> v, weight w),
then Q lines "s t" (query). Nodes are 0..N-1, weights are non-negative
integers (0 allowed, parallel edges allowed, self-loops allowed).

Output: Q lines, the least total weight of a directed path from s to t,
or -1 when t is unreachable; 0 when s == t.

Method: Dijkstra with a binary heap, once per distinct query source, with
early stop as soon as every target asked from that source is settled.
Queries sharing a source (and repeated pairs) reuse the same run. Distances
live in one version-stamped array, so starting a new source costs O(1)
instead of a fresh O(N) list. All arithmetic is exact Python integers
(weights reach 1e12 and path totals pass 2**53, so floats are never used).

For local runs the input/output directories can be overridden with the
MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR environment variables; when the
input directory does not exist, the case is read from standard input and
the answers are written to standard output.
"""

import os
import sys
from heapq import heappop, heappush


def solve_case(data):
    """Solve one case given as a flat list of ints. Returns answer lines."""
    n_nums = len(data)
    if n_nums < 3:
        return []
    n, m, q = data[0], data[1], data[2]

    # Build the adjacency list: adj[u] is a list of (v, w).
    adj = [[] for _ in range(n)]
    k = 3
    for _ in range(m):
        u = data[k]
        v = data[k + 1]
        w = data[k + 2]
        k += 3
        adj[u].append((v, w))

    # Group queries by source, then by target (repeated pairs share one slot).
    by_source = {}
    for qi in range(q):
        s = data[k]
        t = data[k + 1]
        k += 2
        targets = by_source.get(s)
        if targets is None:
            by_source[s] = {t: [qi]}
        else:
            slots = targets.get(t)
            if slots is None:
                targets[t] = [qi]
            else:
                slots.append(qi)

    answers = [-1] * q

    # Fast path: with no edges, only s == t is reachable (distance 0).
    if m == 0:
        for qi in range(q):
            s = data[3 + 2 * qi]
            t = data[3 + 2 * qi + 1]
            if s == t:
                answers[qi] = 0
        return [str(a) for a in answers]

    dist = [0] * n          # valid only where seen[node] == mark
    seen = [0] * n          # version stamp per node
    mark = 0

    heappush_local = heappush
    heappop_local = heappop

    for src, targets in by_source.items():
        mark += 1
        remaining = len(targets)
        dist[src] = 0
        seen[src] = mark
        # A query from a source to itself is 0 without any search.
        own = targets.get(src)
        if own is not None:
            for qi in own:
                answers[qi] = 0
            remaining -= 1
            # Drop it from the target map so popping the source later
            # does not count it a second time and stop the search early.
            del targets[src]
            if remaining == 0:
                continue
        heap = [(0, src)]
        while heap and remaining:
            d, u = heappop_local(heap)
            if seen[u] != mark or d != dist[u]:
                continue
            slots = targets.get(u)
            if slots is not None:
                for qi in slots:
                    answers[qi] = d
                remaining -= 1
                if remaining == 0:
                    break
            du = d
            for v, w in adj[u]:
                nd = du + w
                if seen[v] != mark or nd < dist[v]:
                    seen[v] = mark
                    dist[v] = nd
                    heappush_local(heap, (nd, v))

    return [str(a) for a in answers]


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

    in_path = None
    case_id = None
    if os.path.isdir(input_dir):
        names = sorted(os.listdir(input_dir))
        for name in names:
            if name.endswith(".in"):
                in_path = os.path.join(input_dir, name)
                case_id = name[:-3]
                break
        if in_path is None and names:
            in_path = os.path.join(input_dir, names[0])
            case_id = os.path.splitext(names[0])[0]

    if in_path is not None:
        with open(in_path, "rb") as f:
            raw = f.read()
    else:
        raw = sys.stdin.buffer.read()

    data = list(map(int, raw.split()))
    lines = solve_case(data)

    text = "\n".join(lines)
    if text:
        text += "\n"

    if in_path is not None:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, case_id + ".out")
        with open(out_path, "w", encoding="ascii") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
