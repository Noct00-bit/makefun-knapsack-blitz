import os
from bisect import bisect_right
from itertools import accumulate


def _cap_slice(dp, W, w, v):
    src = dp[:W + 1 - w]
    dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], src)]


def _cap_group_dc(dp, W, w, pref):
    # ndp[c] = max_{k<=cnt} dp[c-k*w] + pref[k]; pref concave (marginals
    # decreasing), so the argmin is monotone and divide-and-conquer applies.
    cnt = len(pref) - 1
    ndp = [0] * (W + 1)
    for r in range(w):
        if r > W:
            break
        J = (W - r) // w
        stack = [(0, J, 0, J)]
        while stack:
            jl, jr, ol, orr = stack.pop()
            if jl > jr:
                continue
            j = (jl + jr) // 2
            lo = ol if ol > j - cnt else j - cnt
            if lo < 0:
                lo = 0
            hi = orr if orr < j else j
            best_i = lo
            best_val = -1
            base = r
            for i in range(lo, hi + 1):
                val = dp[base + i * w] + pref[j - i]
                if val > best_val:
                    best_val = val
                    best_i = i
            ndp[base + j * w] = best_val
            stack.append((j + 1, jr, best_i, orr))
            stack.append((jl, j - 1, ol, best_i))
    return ndp


def solve_capacity(items, W):
    groups = {}
    for w, v in items:
        g = groups.get(w)
        if g is None:
            groups[w] = [v]
        else:
            g.append(v)
    dp = [0] * (W + 1)
    for w, vs in groups.items():
        k = W // w
        if len(vs) > k:
            vs.sort(reverse=True)
            vs = vs[:k]
        if len(vs) >= 4:
            vs.sort(reverse=True)
            pref = [0]
            s = 0
            for v in vs:
                s += v
                pref.append(s)
            dp = _cap_group_dc(dp, W, w, pref)
        else:
            for v in vs:
                _cap_slice(dp, W, w, v)
    return dp[W]


def _val_slice(dp, V, w, v):
    src = dp[:V + 1 - v]
    dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], src)]


def _val_group_dc(dp, V, v0, pref, INF):
    # ndp[t] = min_{k<=cnt} dp[t-k*v0] + pref[k]; pref convex (marginals
    # increasing), so the argmin is monotone and divide-and-conquer applies.
    cnt = len(pref) - 1
    ndp = [INF] * (V + 1)
    for r in range(v0):
        if r > V:
            break
        J = (V - r) // v0
        stack = [(0, J, 0, J)]
        while stack:
            jl, jr, ol, orr = stack.pop()
            if jl > jr:
                continue
            j = (jl + jr) // 2
            lo = ol if ol > j - cnt else j - cnt
            if lo < 0:
                lo = 0
            hi = orr if orr < j else j
            best_i = lo
            best_val = None
            for i in range(lo, hi + 1):
                val = dp[r + i * v0] + pref[j - i]
                if best_val is None or val < best_val:
                    best_val = val
                    best_i = i
            ndp[r + j * v0] = best_val if best_val < INF else INF
            stack.append((j + 1, jr, best_i, orr))
            stack.append((jl, j - 1, ol, best_i))
    return ndp


def solve_value(items, W, total_v):
    # Exact sentinel above any reachable weight (max total weight is
    # 20000 * 10^12 = 2e16), so D&C argmins stay monotone.
    INF = 4000000000000000000
    groups = {}
    for w, v in items:
        g = groups.get(v)
        if g is None:
            groups[v] = [w]
        else:
            g.append(w)
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for v0, ws in groups.items():
        if len(ws) >= 4:
            ws.sort()
            pref = [0]
            s = 0
            for w in ws:
                s += w
                pref.append(s)
            dp = _val_group_dc(dp, total_v, v0, pref, INF)
        else:
            for w in ws:
                _val_slice(dp, total_v, w, v0)
    for val in range(total_v, -1, -1):
        if dp[val] <= W:
            return val
    return 0


def solve_frontier(items, W, budget, hard_cap):
    # Pareto frontier of nondominated (weight, value) pairs. Returns None
    # when the projected work exceeds budget (caller falls back to a DP).
    # Heaviest items first keeps the frontier smaller for longer.
    items = sorted(items, key=lambda x: -x[0])
    ws = [0]
    vs = [0]
    n = len(items)
    spent = 0
    for idx in range(n):
        w, v = items[idx]
        cw = []
        cv = []
        ca_w = cw.append
        ca_v = cv.append
        for wi, vi in zip(ws, vs):
            nw = wi + w
            if nw <= W:
                ca_w(nw)
                ca_v(vi + v)
            else:
                break
        m = len(cw)
        nn = len(ws)
        nws = []
        nvs = []
        aw = nws.append
        av = nvs.append
        i = 0
        j = 0
        best = -1
        while i < nn and j < m:
            if ws[i] < cw[j]:
                if vs[i] > best:
                    aw(ws[i]); av(vs[i]); best = vs[i]
                i += 1
            elif cw[j] < ws[i]:
                if cv[j] > best:
                    aw(cw[j]); av(cv[j]); best = cv[j]
                j += 1
            else:
                val = vs[i] if vs[i] >= cv[j] else cv[j]
                if val > best:
                    aw(ws[i]); av(val); best = val
                i += 1; j += 1
        while i < nn:
            if vs[i] > best:
                aw(ws[i]); av(vs[i]); best = vs[i]
            i += 1
        while j < m:
            if cv[j] > best:
                aw(cw[j]); av(cv[j]); best = cv[j]
            j += 1
        ws = nws
        vs = nvs
        f = len(ws)
        if f > hard_cap:
            return None
        spent += nn + m
        remaining = n - idx - 1
        if remaining and spent + remaining * (f + f) > budget:
            return None
    return vs[-1]


_MASK40 = (1 << 40) - 1


def _enum_half(items, W):
    # Subsets encoded as one int: (weight << 40) | value. A half holds at
    # most 18 items (n <= 36), so its value sum stays below 2^40 and the
    # value field never carries into the weight field.
    subs = [0]
    for w, v in items:
        d = (w << 40) + v
        T = (W - w + 1) << 40
        subs += [x + d for x in subs if x < T]
    return subs


def solve_mitm(items, W):
    n = len(items)
    h = n // 2
    right = _enum_half(items[h:], W)
    right.sort()
    vals = [x & _MASK40 for x in right]
    runmax = list(accumulate(vals, max))
    keep = [x for x, prm in zip(right, [-1] + runmax[:-1]) if (x & _MASK40) > prm]
    pw = [x >> 40 for x in keep]
    pv = [x & _MASK40 for x in keep]
    left = _enum_half(items[:h], W)
    br = bisect_right
    return max((x & _MASK40) + pv[br(pw, W - (x >> 40)) - 1] for x in left)


def solve_core_bnb(items, W, node_cap, dp_ops=0):
    # Branch and bound on the LP core: items sorted by value density, the
    # break item b splits the LP fill; reduced-cost fixing (exact integer
    # form) decides every item whose flip loss exceeds the LP gap, and the
    # search branches only on the remaining core with the fractional bound.
    # Returns None when the node budget runs out (caller falls back).
    its = sorted(items, key=lambda x: x[1] / x[0], reverse=True)
    n = len(its)
    ws = [w for w, v in its]
    vs = [v for w, v in its]
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + ws[i]
        pv[i + 1] = pv[i] + vs[i]
    best = 0
    cap = W
    for i in range(n):
        if ws[i] <= cap:
            cap -= ws[i]
            best += vs[i]
    b = bisect_right(pw, W, 1, n + 1) - 1
    if b >= n:
        return best
    rem = W - pw[b]
    wb = ws[b]
    vb = vs[b]
    gap_wb = (pv[b] - best) * wb + vb * rem
    core_w = []
    core_v = []
    fixed_val = 0
    fixed_w = 0
    for i in range(n):
        rc = vs[i] * wb - vb * ws[i]
        if rc < 0:
            rc = -rc
        if rc <= gap_wb:
            core_w.append(ws[i])
            core_v.append(vs[i])
        elif i < b:
            fixed_val += vs[i]
            fixed_w += ws[i]
    m = len(core_w)
    if m > 30 and dp_ops <= 4000000:
        # A core spanning only a few density classes (spanner-like) makes
        # the fractional bound too weak to prune; when the DP fallback is
        # affordable, skip the search instead of burning the node budget.
        # A single density class (subset-sum-like) keeps an exact bound.
        from math import gcd
        dens = set()
        for i in range(m):
            g = gcd(core_v[i], core_w[i])
            dens.add((core_v[i] // g, core_w[i] // g))
            if len(dens) > 12:
                break
        if 2 <= len(dens) <= 12:
            return None
    Wc = W - fixed_w
    cpw = [0] * (m + 1)
    cpv = [0] * (m + 1)
    for i in range(m):
        cpw[i + 1] = cpw[i] + core_w[i]
        cpv[i + 1] = cpv[i] + core_v[i]
    cbest = 0
    cap = Wc
    for i in range(m):
        if core_w[i] <= cap:
            cap -= core_w[i]
            cbest += core_v[i]
    need = best - fixed_val
    if cbest < need:
        cbest = need
    nodes = 0
    stack = [(0, Wc, 0)]
    br = bisect_right
    while stack:
        i, cap, val = stack.pop()
        nodes += 1
        if nodes > node_cap:
            return None
        if i == m:
            if val > cbest:
                cbest = val
            continue
        j = br(cpw, cpw[i] + cap, i + 1, m + 1) - 1
        base = val + (cpv[j] - cpv[i])
        if j < m:
            remc = cap - (cpw[j] - cpw[i])
            if base * core_w[j] + core_v[j] * remc <= cbest * core_w[j]:
                continue
        elif base <= cbest:
            continue
        if core_w[i] <= cap:
            stack.append((i + 1, cap, val))
            stack.append((i + 1, cap - core_w[i], val + core_v[i]))
        else:
            stack.append((i + 1, cap, val))
    return fixed_val + cbest


def solve_case(items, W):
    # items already filtered: w <= W, v > 0
    n = len(items)
    if n == 0 or W == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    if n == 1:
        return items[0][1]

    # Cost estimates in rough "operations" for each exact method.
    cap_groups = {}
    for w, v in items:
        cap_groups[w] = cap_groups.get(w, 0) + 1
    cap_ops = 0
    for w, c in cap_groups.items():
        k = W // w
        if c > k:
            c = k
        cap_ops += c * W if c < 4 else W * 24
    val_groups = {}
    for w, v in items:
        val_groups[v] = val_groups.get(v, 0) + 1
    val_ops = 0
    for v, c in val_groups.items():
        val_ops += c * total_v if c < 4 else total_v * 24
    mitm_ops = None
    if n <= 36:
        mitm_ops = (1 << ((n + 1) // 2)) * 30
    best_ops = cap_ops if cap_ops < val_ops else val_ops
    if mitm_ops is not None and mitm_ops < best_ops:
        best_ops = mitm_ops

    # Core branch-and-bound first when the DP estimate is large enough for
    # it to win; its node budget scales with that estimate so a hard core
    # costs at most a bounded fraction of the DP it replaces. Skipped when
    # grouped value DP is already cheap. Measured (v3 spike): p1 practice
    # cases ~11x faster, correlated ~27x, strongcorr neutral via fallback.
    if n > 36 and best_ops > 30000 and not (val_ops <= 60000 and val_ops < cap_ops):
        cap_nodes = best_ops // 25
        if cap_nodes < 20000:
            cap_nodes = 20000
        if cap_nodes > 100000:
            cap_nodes = 100000
        ans = solve_core_bnb(items, W, cap_nodes, best_ops)
        if ans is not None:
            return ans

    # Frontier next when it is projected to beat the best DP; it aborts
    # to that DP (or meet-in-the-middle) if its frontier grows too large.
    # Measured: random cases use ~0.1*n*W frontier visits, correlated
    # v~w cases ~1.15*n*W (frontier saturates near W states). The v2
    # budget caps the projection at n*W//3 for W<=2000 (and best_ops//3
    # above that) so correlated cases abort early instead of burning
    # most of the time cap in a doomed frontier run, while random
    # cases still finish in the frontier.
    frontier_aborted = False
    if best_ops > 8000:
        hard_cap = 6000 if n <= 36 else 1 << 62
        budget = (min(best_ops // 2, n * W // 3) if W <= 2000
                  else best_ops // 3)
        ans = solve_frontier(items, W, budget, hard_cap)
        if ans is not None:
            return ans
        frontier_aborted = True
    # Plain slice DP after a frontier abort, only when it is not
    # clearly beaten by grouped capacity DP (cap_ops) or value DP
    # (val_ops); otherwise those paths below are faster.
    if (frontier_aborted and n * W <= 600000
            and cap_ops * 2 >= n * W and n * W <= val_ops * 3):
        dp = [0] * (W + 1)
        for w, v in items:
            _cap_slice(dp, W, w, v)
        return dp[W]
    if mitm_ops is not None and mitm_ops <= cap_ops and mitm_ops <= val_ops:
        return solve_mitm(items, W)
    if cap_ops <= val_ops:
        return solve_capacity(items, W)
    return solve_value(items, W, total_v)


def main():
    # The harness mounts the case at /input and collects /output; its
    # drivers name those mounts MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
    # (set to /input and /output in a container).
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    names = os.listdir(in_dir)
    name = names[0]
    for nm in names:
        if nm.endswith('.in'):
            name = nm
            break
    with open(os.path.join(in_dir, name), 'rb') as f:
        data = f.read()
    nums = list(map(int, data.split()))
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + '.out' if name.endswith('.in') else name + '.out'
    if not nums:
        with open(os.path.join(out_dir, out_name), 'w') as f:
            f.write('')
        return
    t = nums[0]
    p = 1
    out_lines = []
    append = out_lines.append
    for _ in range(t):
        n = nums[p]; W = nums[p + 1]; p += 2
        items = []
        ia = items.append
        for _i in range(n):
            w = nums[p]; v = nums[p + 1]; p += 2
            if w <= W and v:
                ia((w, v))
        append(str(solve_case(items, W)))
    with open(os.path.join(out_dir, out_name), 'w') as f:
        f.write('\n'.join(out_lines))
        if out_lines:
            f.write('\n')


if __name__ == '__main__':
    main()
