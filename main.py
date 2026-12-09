"""0/1 Knapsack Blitz: fastest exact Python solver.

Reads a batch of cases from /input/<id>.in (the only file in /input,
or stdin when run outside the grader) and writes one maximum total
value per case to /output/<id>.out (or stdout).

Per case the solver picks the cheapest exact method the case's shape
allows: everything fits (sum the values), meet in the middle for few
items, a DP over capacities when the capacity is the small side, or a
DP over values when the total value is the small side. Both DPs run as
list comprehensions over the previous row, which CPython executes
faster than an explicit reversed loop. Stdlib only; no network, no
randomness, no clock: two runs on the same input write the same bytes.
"""

import os
import sys
from bisect import bisect_right


def _dp_capacity(items, cap):
    """Max value with capacity cap; items are (weight, value)."""
    dp = [0] * (cap + 1)
    for wt, val in items:
        # new[c] = max(dp[c], dp[c - wt] + val); read from the old row.
        dp[wt:] = [a if a >= b + val else b + val
                   for a, b in zip(dp[wt:], dp)]
    return dp[cap]


def _dp_value(items, total_value, cap):
    """Max value; dp[v] is the lightest weight reaching value v."""
    inf = float("inf")
    dp = [inf] * (total_value + 1)
    dp[0] = 0
    for wt, val in items:
        if val == 0:
            continue
        dp[val:] = [a if a <= b + wt else b + wt
                    for a, b in zip(dp[val:], dp)]
    for v in range(total_value, -1, -1):
        if dp[v] <= cap:
            return v
    return 0


def _meet_in_middle(items, cap):
    """Exact solver for at most ~30 items: split, enumerate, combine."""
    n = len(items)
    half = n // 2
    left = items[:half]
    right = items[half:]

    def subsets(part):
        sums = [(0, 0)]
        for wt, val in part:
            sums += [(w + wt, v + val) for w, v in sums
                     if w + wt <= cap]
        return sums

    # Right half: sort by weight, keep the best value so far.
    r_sums = subsets(right)
    r_sums.sort()
    r_w = []
    r_best = []
    best = -1
    for w, v in r_sums:
        if v > best:
            best = v
            r_w.append(w)
            r_best.append(v)
    ans = 0
    for w, v in subsets(left):
        if w > cap:
            continue
        i = bisect_right(r_w, cap - w) - 1
        if i >= 0:
            tot = v + r_best[i]
            if tot > ans:
                ans = tot
        elif v > ans:
            ans = v
    return ans


def _solve_case(n, cap, pairs):
    """pairs: flat list of 2*n ints, weight then value per item."""
    items = []
    total_w = 0
    total_v = 0
    it = iter(pairs)
    for w, v in zip(it, it):
        if w <= cap and v > 0:
            items.append((w, v))
            total_w += w
            total_v += v
    if not items:
        return 0
    if total_w <= cap:
        return total_v
    m = len(items)
    # Cost estimates: MITM ~ 2**(m/2), capacity DP ~ m * cap,
    # value DP ~ m * total_v. Pick the cheapest exact method.
    if m <= 30:
        mitm_cost = 1 << (m // 2 + 1)
        if mitm_cost <= m * cap and mitm_cost <= m * total_v:
            return _meet_in_middle(items, cap)
    if m * cap <= m * total_v:
        return _dp_capacity(items, cap)
    return _dp_value(items, total_v, cap)


def solve_batch(data):
    """data: raw input bytes. Returns the answers as one string."""
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    pos = 1
    out = []
    for _ in range(t):
        n = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        pairs = nums[pos:pos + 2 * n]
        pos += 2 * n
        out.append(str(_solve_case(n, cap, pairs)))
    return "\n".join(out) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_path = None
    case_id = None
    try:
        names = os.listdir(in_dir)
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            in_path = os.path.join(in_dir, name)
            case_id = name[:-3]
            break
    if in_path is None:
        # Outside the grader (e.g. the listing's sample check): stdin/stdout.
        sys.stdout.write(solve_batch(sys.stdin.buffer.read()))
        return
    with open(in_path, "rb") as fh:
        data = fh.read()
    result = solve_batch(data)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w") as fh:
        fh.write(result)


if __name__ == "__main__":
    main()
