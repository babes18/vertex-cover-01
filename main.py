import os


def matching_size(adj, left):
    # Kuhn augmenting paths; left is a list of vertices on one side.
    match_r = {}

    def augment(u, seen):
        m = adj[u]
        while m:
            b = m & -m
            m ^= b
            if b in seen:
                continue
            seen.add(b)
            if b not in match_r or augment(match_r[b], seen):
                match_r[b] = u
                return True
        return False

    size = 0
    for u in left:
        if augment(u, set()):
            size += 1
    return size


def bipartite_cover(adj, comp):
    # Return min vertex cover size if the component is bipartite, else -1.
    start = comp & -comp
    side_a = start
    side_b = 0
    frontier = start
    seen = start
    turn_a = True
    while frontier:
        nbrs = 0
        m = frontier
        while m:
            b = m & -m
            m ^= b
            nbrs |= adj[b.bit_length() - 1]
        nbrs &= comp
        if turn_a:
            if nbrs & side_a:
                return -1
            new = nbrs & ~seen
            side_b |= new
        else:
            if nbrs & side_b:
                return -1
            new = nbrs & ~seen
            side_a |= new
        seen |= new
        frontier = new
        turn_a = not turn_a
    # Koenig: min cover = max matching. Match from the smaller side.
    if side_a.bit_count() <= side_b.bit_count():
        left_mask = side_a
    else:
        left_mask = side_b
    left = []
    m = left_mask
    while m:
        b = m & -m
        m ^= b
        left.append(b.bit_length() - 1)
    return matching_size(adj, left)


def alpha_bb(adj, comp):
    # Maximum independent set size inside comp, branch and bound on bitmasks.
    # Greedy min-degree seed for the incumbent.
    rem = comp
    best = 0
    while rem:
        m = rem
        pick = -1
        pick_d = 99
        while m:
            b = m & -m
            m ^= b
            v = b.bit_length() - 1
            d = (adj[v] & rem).bit_count()
            if d < pick_d:
                pick_d = d
                pick = v
                if d == 0:
                    break
        best += 1
        rem &= ~(adj[pick] | (1 << pick))

    def search(adj, rem, cur):
        nonlocal best
        maxv = -1
        while rem:
            m = rem
            leaf = -1
            two = -1
            maxd = -1
            maxv = -1
            while m:
                b = m & -m
                m ^= b
                v = b.bit_length() - 1
                d = (adj[v] & rem).bit_count()
                if d <= 1:
                    leaf = v
                    break
                if d == 2 and two < 0:
                    two = v
                if d > maxd:
                    maxd = d
                    maxv = v
            if leaf >= 0:
                cur += 1
                rem &= ~(adj[leaf] | (1 << leaf))
                continue
            if two >= 0:
                # Degree-2 vertex: fold it with its two neighbours.
                nbrs = adj[two] & rem
                ba = nbrs & -nbrs
                bb = nbrs ^ ba
                a = ba.bit_length() - 1
                if adj[a] & bb:
                    # Neighbours adjacent: taking `two` is always safe.
                    cur += 1
                    rem &= ~(nbrs | (1 << two))
                    continue
                folded = adj.copy()
                merged = (adj[a] | adj[bb.bit_length() - 1]) & rem
                merged &= ~(nbrs | (1 << two))
                folded[two] = merged
                bit = 1 << two
                m = merged
                while m:
                    b = m & -m
                    m ^= b
                    folded[b.bit_length() - 1] |= bit
                search(folded, rem & ~nbrs, cur + 1)
                return
            break
        if not rem:
            if cur > best:
                best = cur
            return
        if cur + rem.bit_count() <= best:
            return
        # Greedy clique cover of rem bounds alpha; stop early past the limit.
        limit = best - cur
        cnt = 0
        rest = rem
        while rest:
            cnt += 1
            if cnt > limit:
                break
            b = rest & -rest
            cand = rest & adj[b.bit_length() - 1]
            rest ^= b
            while cand:
                b = cand & -cand
                cand &= adj[b.bit_length() - 1]
                rest &= ~b
        if cnt <= limit:
            return
        bit = 1 << maxv
        search(adj, rem & ~(adj[maxv] | bit), cur + 1)
        search(adj, rem ^ bit, cur)

    search(adj, comp, 0)
    return best


def cover_size(n, adj):
    total = 0
    rest = 0
    for v in range(n):
        if adj[v]:
            rest |= 1 << v
    while rest:
        comp = rest & -rest
        while True:
            nbrs = 0
            m = comp
            while m:
                b = m & -m
                m ^= b
                nbrs |= adj[b.bit_length() - 1]
            grown = comp | (nbrs & rest)
            if grown == comp:
                break
            comp = grown
        rest &= ~comp
        size = comp.bit_count()
        if size >= 16:
            cov = bipartite_cover(adj, comp)
            if cov >= 0:
                total += cov
                continue
        total += size - alpha_bb(adj, comp)
    return total


def main():
    name = None
    for entry in os.listdir("/input"):
        if entry.endswith(".in"):
            name = entry
            break
    with open("/input/" + name, "rb") as fh:
        nums = list(map(int, fh.read().split()))
    out = []
    pos = 1
    for _ in range(nums[0]):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[pos]
            v = nums[pos + 1]
            pos += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        out.append(str(cover_size(n, adj)))
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + name[:-3] + ".out", "w") as fh:
        fh.write("\n".join(out) + "\n")


main()
