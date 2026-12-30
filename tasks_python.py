# SPDX-License-Identifier: LicenseRef-rhY-1.0 OR GPL-3.0-or-later
"""Python tasks. T(category, name, prompt, reference, tests, given=code shown to the model)."""
TASKS = []
def T(cat, name, prompt, ref, tests, given=None):
    TASKS.append(dict(cat=cat, name=name, lang="python", prompt=prompt, ref=ref.strip(), tests=tests.strip(), given=given.strip() if given else None))

# ---------------------------------------------------------------- algorithms (15)
A = "algorithms"
T(A, "merge_intervals", "Write merge(intervals): given a list of [start, end] lists in any order, return the merged intervals as [start, end] lists sorted by start. Intervals that touch (one ends where the next starts) are merged. Do not modify the input.",
'''
def merge(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out
''', '''
x = [[5, 8], [1, 3], [3, 4], [6, 7]]
assert merge(x) == [[1, 4], [5, 8]]
assert x == [[5, 8], [1, 3], [3, 4], [6, 7]]
assert merge([]) == []
assert merge([[1, 2], [4, 5]]) == [[1, 2], [4, 5]]
assert merge([[1, 10], [2, 3], [9, 12]]) == [[1, 12]]
''')
T(A, "grid_shortest_path", "Write shortest(grid): grid is a list of equal-length strings where '#' is a wall, '.' is open, 'S' is the start and 'E' the end. Return the fewest up/down/left/right moves from S to E, or -1 if unreachable.",
'''
from collections import deque
def shortest(grid):
    h, w = len(grid), len(grid[0])
    s = next((r, c) for r in range(h) for c in range(w) if grid[r][c] == 'S')
    q, seen = deque([(s, 0)]), {s}
    while q:
        (r, c), d = q.popleft()
        if grid[r][c] == 'E':
            return d
        for a, b in ((r+1, c), (r-1, c), (r, c+1), (r, c-1)):
            if 0 <= a < h and 0 <= b < w and grid[a][b] != '#' and (a, b) not in seen:
                seen.add((a, b)); q.append(((a, b), d + 1))
    return -1
''', '''
assert shortest(["SE"]) == 1
assert shortest(["S#E", ".#.", "..."]) == 6
assert shortest(["S#E", "##.", "..."]) == -1
assert shortest(["....", ".S..", "...E"]) == 3
assert shortest(["E..", "##.", "S.."]) == 6
assert shortest(["." * 60] * 59 + ["S" + "." * 58 + "E"]) == 59
''')
T(A, "topological_order", "Write order(deps): deps maps a task name to a list of tasks that must come before it. Tasks appearing only as dependencies count too. Return the order that always picks the alphabetically smallest available task next, or None if there is a cycle.",
'''
import heapq
def order(deps):
    nodes = set(deps) | {d for v in deps.values() for d in v}
    need = {n: set(deps.get(n, ())) for n in nodes}
    ready = [n for n in nodes if not need[n]]
    heapq.heapify(ready)
    out = []
    while ready:
        n = heapq.heappop(ready); out.append(n)
        for m in nodes:
            if n in need[m]:
                need[m].remove(n)
                if not need[m]:
                    heapq.heappush(ready, m)
    return out if len(out) == len(nodes) else None
''', '''
assert order({"c": ["a", "b"], "b": ["a"]}) == ["a", "b", "c"]
assert order({"a": ["z"], "b": []}) == ["b", "z", "a"]
assert order({"a": ["b"], "b": ["a"]}) is None
assert order({}) == []
assert order({"x": ["y", "y"]}) == ["y", "x"]
assert order({"a": [], "b": ["c"], "c": ["b"]}) is None
''')
T(A, "coin_change_ways", "Write ways(coins, total): the number of different combinations (order does not matter) of the given distinct positive coin values, each usable any number of times, that sum to total. ways(coins, 0) is 1.",
'''
def ways(coins, total):
    dp = [1] + [0] * total
    for c in coins:
        for t in range(c, total + 1):
            dp[t] += dp[t - c]
    return dp[total]
''', '''
assert ways([1, 2, 5], 5) == 4
assert ways([2], 3) == 0
assert ways([], 0) == 1
assert ways([], 4) == 0
assert ways([5, 2, 1], 100) == 541
assert ways([1, 5, 10, 25, 50], 1000) == 801451
''')
T(A, "longest_increasing", "Write lis(nums): return the length of the longest strictly increasing subsequence. It must handle 100000 numbers in under two seconds.",
'''
from bisect import bisect_left
def lis(nums):
    t = []
    for x in nums:
        i = bisect_left(t, x)
        if i == len(t): t.append(x)
        else: t[i] = x
    return len(t)
''', '''
assert lis([]) == 0
assert lis([10, 9, 2, 5, 3, 7, 101, 18]) == 4
assert lis([7, 7, 7]) == 1
assert lis([1, 3, 2, 2, 4]) == 3
assert lis(list(range(100000))) == 100000
''')
T(A, "dijkstra_with_path", "Write route(edges, a, b): edges is a list of (u, v, cost) for an undirected graph with non-negative costs. Return (total_cost, [a, ..., b]) for the cheapest path, or None if b cannot be reached. Tests have a unique cheapest path. route(edges, a, a) is (0, [a]).",
'''
import heapq
def route(edges, a, b):
    g = {}
    for u, v, c in edges:
        g.setdefault(u, []).append((v, c)); g.setdefault(v, []).append((u, c))
    q, seen = [(0, [a])], set()
    while q:
        d, p = heapq.heappop(q)
        n = p[-1]
        if n == b: return (d, p)
        if n in seen: continue
        seen.add(n)
        for m, c in g.get(n, ()):
            if m not in seen: heapq.heappush(q, (d + c, p + [m]))
    return None
''', '''
e = [("a", "b", 7), ("a", "c", 2), ("c", "b", 3), ("b", "d", 1), ("c", "d", 9), ("x", "y", 1)]
assert route(e, "a", "d") == (6, ["a", "c", "b", "d"])
assert route(e, "d", "a") == (6, ["d", "b", "c", "a"])
assert route(e, "a", "x") is None
assert route(e, "a", "a") == (0, ["a"])
assert route([("a", "b", 5), ("a", "b", 2)], "a", "b") == (2, ["a", "b"])
''')
T(A, "window_minimum", "Write mins(nums, k): return a list with the minimum of every contiguous window of length k, left to right. Return [] if k > len(nums). It must run in O(n).",
'''
from collections import deque
def mins(nums, k):
    q, out = deque(), []
    for i, x in enumerate(nums):
        while q and nums[q[-1]] >= x: q.pop()
        q.append(i)
        if q[0] <= i - k: q.popleft()
        if i >= k - 1: out.append(nums[q[0]])
    return out
''', '''
assert mins([4, 2, 12, 3, 8, 1], 3) == [2, 2, 3, 1]
assert mins([1, 2, 3], 1) == [1, 2, 3]
assert mins([1, 2], 3) == []
assert mins([5, 5, 5], 2) == [5, 5]
assert mins([1, 2, 3, 4, 5], 5) == [1]
assert mins(list(range(200000)), 100000) == list(range(100001))
''')
T(A, "island_sizes", "Write islands(rows): rows is a list of strings of '0' and '1'. Groups of '1' cells connected horizontally or vertically (not diagonally) form islands. Return the island sizes, largest first. Islands can contain 50000 cells, so avoid deep recursion.",
'''
def islands(rows):
    left = {(r, c) for r, row in enumerate(rows) for c, x in enumerate(row) if x == '1'}
    out = []
    while left:
        st, n = [left.pop()], 0
        while st:
            r, c = st.pop(); n += 1
            for p in ((r+1, c), (r-1, c), (r, c+1), (r, c-1)):
                if p in left: left.remove(p); st.append(p)
        out.append(n)
    return sorted(out, reverse=True)
''', '''
assert islands(["1100", "0100", "0011"]) == [3, 2]
assert islands(["10", "01"]) == [1, 1]
assert islands(["01", "11", "10", "00", "10"]) == [4, 1] and islands(["1", "0", "1"]) == [1, 1]
assert islands(["000"]) == []
assert islands([]) == []
assert islands(["1" * 250] * 200) == [50000]
''')
T(A, "minimum_swaps", "Write min_swaps(a): a is a permutation of 0..n-1. Return the minimum number of swaps of any two elements needed to sort it. Do not modify the input.",
'''
def min_swaps(a):
    seen, cycles = set(), 0
    for i in range(len(a)):
        if i not in seen:
            cycles += 1
            while i not in seen:
                seen.add(i); i = a[i]
    return len(a) - cycles
''', '''
assert min_swaps([0, 1, 2]) == 0
assert min_swaps([1, 0]) == 1
assert min_swaps([1, 2, 0]) == 2
assert min_swaps([3, 2, 1, 0]) == 2
assert min_swaps([]) == 0
a = [4, 3, 0, 1, 2]; min_swaps(a); assert a == [4, 3, 0, 1, 2]
assert min_swaps([1, 2, 3, 4, 0, 6, 5]) == 5
''')
T(A, "rotated_search", "Write find(a, x): a is a sorted list of distinct integers that was rotated by an unknown amount. Return the index of x or -1. Use O(log n) element reads; the tests count them.",
'''
def find(a, x):
    lo, hi = 0, len(a) - 1
    while lo <= hi:
        m = (lo + hi) // 2
        v, l = a[m], a[lo]
        if v == x: return m
        if l <= v:
            if l <= x < v: hi = m - 1
            else: lo = m + 1
        else:
            if v < x <= a[hi]: lo = m + 1
            else: hi = m - 1
    return -1
''', '''
class L(list):
    n = 0
    def __getitem__(s, i): L.n += 1; return list.__getitem__(s, i)
for n in (0, 1, 2, 3, 7, 8):
    for r in range(max(n, 1)):
        b = [2 * i for i in range(n)]; b = b[r:] + b[:r]
        for x in range(-1, 2 * n + 1):
            assert find(L(b), x) == (b.index(x) if x in b else -1)
b = L(list(range(50000, 100000)) + list(range(50000))); L.n = 0
assert find(b, 49999) == 99999 and L.n < 200
''')
T(A, "word_break_all", "Write splits(s, words): return a sorted list of every way to split s into words from the list (words can be reused), each written as the words joined by single spaces. splits('', words) is [''].",
'''
from functools import lru_cache
def splits(s, words):
    ws = set(words) - {''}
    @lru_cache(None)
    def go(i):
        if i == len(s): return ['']
        return [w + (' ' + r if r else '') for w in ws if s.startswith(w, i) for r in go(i + len(w))]
    return sorted(go(0))
''', '''
assert splits("catsanddog", ["cat", "cats", "and", "sand", "dog"]) == ["cat sand dog", "cats and dog"]
assert splits("aaa", ["a", "aa"]) == ["a a a", "a aa", "aa a"]
assert splits("abc", ["ab"]) == []
assert splits("", ["a"]) == [""]
''')
T(A, "weighted_schedule", "Write best(jobs): jobs is a list of (start, end, pay) with start < end. Return the greatest total pay from jobs that do not overlap. A job may start exactly when another ends. Must handle 100000 jobs in a few seconds.",
'''
from bisect import bisect_right
def best(jobs):
    jobs = sorted(jobs, key=lambda j: j[1])
    ends = [j[1] for j in jobs]
    dp = [0]
    for i, (s, e, p) in enumerate(jobs):
        dp.append(max(dp[-1], dp[bisect_right(ends, s, 0, i)] + p))
    return dp[-1]
''', '''
assert best([]) == 0
assert best([(1, 3, 50), (2, 5, 20), (3, 10, 100)]) == 150
assert best([(1, 10, 100), (1, 4, 60), (4, 10, 50)]) == 110
assert best([(1, 10, 120), (1, 4, 60), (4, 10, 50)]) == 120
assert best([(0, 2, 5), (0, 2, 9), (1, 3, 8)]) == 9
assert best([(i, i + 2, 1) for i in range(100000)]) == 50000
''')
T(A, "matrix_spiral", "Write spiral(m): return the elements of a rectangular matrix (list of rows) in clockwise spiral order starting at the top left. An empty matrix gives [].",
'''
def spiral(m):
    m, out = [list(r) for r in m], []
    while m:
        out += m.pop(0)
        m = [list(r) for r in zip(*m)][::-1]
    return out
''', '''
assert spiral([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]
assert spiral([[1, 2, 3, 4], [5, 6, 7, 8]]) == [1, 2, 3, 4, 8, 7, 6, 5]
assert spiral([[1], [2], [3]]) == [1, 2, 3]
assert spiral([[1, 2, 3]]) == [1, 2, 3]
assert spiral([]) == []
''')
T(A, "bipartite_teams", "Write teams(n, rivals): people are 0..n-1 and rivals is a list of pairs. Split everyone into two teams with no rivals together. Return a list of 0/1 team numbers in which the lowest-numbered person of each connected group is on team 0, or None if impossible.",
'''
def teams(n, rivals):
    g = [[] for _ in range(n)]
    for a, b in rivals: g[a].append(b); g[b].append(a)
    t = [None] * n
    for s in range(n):
        if t[s] is not None: continue
        t[s] = 0; st = [s]
        while st:
            u = st.pop()
            for v in g[u]:
                if t[v] is None: t[v] = 1 - t[u]; st.append(v)
                elif t[v] == t[u]: return None
    return t
''', '''
assert teams(4, [(0, 1), (1, 2), (2, 3)]) == [0, 1, 0, 1]
assert teams(3, [(0, 1), (1, 2), (0, 2)]) is None
assert teams(3, []) == [0, 0, 0]
assert teams(5, [(4, 2), (3, 1)]) == [0, 0, 0, 1, 1]
assert teams(4, [(0, 3), (3, 1), (1, 2)]) == [0, 0, 1, 1]
assert teams(0, []) == []
''')
T(A, "kth_smallest_pairsum", "Write kth(a, b, k): a and b are sorted integer lists. Return the k-th smallest (1-based) of all sums a[i] + b[j], counting duplicates. k is always valid. The lists can have 20000 items each and k can be in the hundreds of millions, so do not build every sum.",
'''
from bisect import bisect_right
def kth(a, b, k):
    lo, hi = a[0] + b[0], a[-1] + b[-1]
    while lo < hi:
        m = (lo + hi) // 2
        if sum(bisect_right(b, m - x) for x in a) >= k: hi = m
        else: lo = m + 1
    return lo
''', '''
a, b = [1, 4, 4, 9], [-3, 0, 2, 2]
s = sorted(x + y for x in a for y in b)
for k in range(1, 17): assert kth(a, b, k) == s[k - 1]
assert kth([5], [6], 1) == 11
assert kth(list(range(20000)), [20000 * i for i in range(20000)], 200000001) == 200000000
''')

# ---------------------------------------------------------------- data structures (10)
D = "data_structures"
T(D, "lru_cache", "Write class LRU(capacity) with get(key), returning the value or None, and put(key, value). When over capacity, drop the least recently used key. Both a successful get and any put count as use. Capacity is at least 1.",
'''
class LRU:
    def __init__(self, capacity): self.c, self.d = capacity, {}
    def get(self, k):
        if k not in self.d: return None
        self.d[k] = self.d.pop(k); return self.d[k]
    def put(self, k, v):
        self.d.pop(k, None); self.d[k] = v
        if len(self.d) > self.c: del self.d[next(iter(self.d))]
''', '''
c = LRU(2); c.put(1, "a"); c.put(2, "b"); assert c.get(1) == "a"
c.put(3, "c"); assert c.get(2) is None and c.get(1) == "a" and c.get(3) == "c"
c.put(1, "z"); c.put(4, "d"); assert c.get(3) is None and c.get(1) == "z" and c.get(4) == "d"
''')
T(D, "undo_stack", "Write class Editor with methods text(), which returns the current text, type(s) which appends s, delete(n) which removes the last n characters (or all if fewer), undo() and redo(). Each type or delete is one step. undo/redo with nothing to do is ignored. A new type or delete clears redo history. An operation that does not change the text is not recorded and clears nothing.",
'''
class Editor:
    def __init__(self): self.h, self.i = [""], 0
    def text(self): return self.h[self.i]
    def _set(self, t):
        if t != self.text():
            self.h = self.h[:self.i + 1] + [t]; self.i += 1
    def type(self, s): self._set(self.text() + s)
    def delete(self, n):
        t = self.text(); self._set(t[:max(0, len(t) - n)])
    def undo(self): self.i = max(0, self.i - 1)
    def redo(self): self.i = min(len(self.h) - 1, self.i + 1)
''', '''
e = Editor(); e.undo(); e.redo(); assert e.text() == ""
e.type("hello"); e.type(" world"); e.delete(3); assert e.text() == "hello wo"
e.undo(); assert e.text() == "hello world"
e.undo(); assert e.text() == "hello"
e.delete(0); e.type(""); e.redo(); assert e.text() == "hello world"
e.undo(); e.type("!"); e.redo(); assert e.text() == "hello!"
e.delete(99); assert e.text() == ""; e.delete(1); e.undo(); assert e.text() == "hello!"
''')
T(D, "interval_map", "Write class RangeMap with set(lo, hi, value), assigning value to every integer lo <= x < hi and overwriting what was there, get(x) returning the value or None, and items() returning sorted (lo, hi, value) tuples in which adjacent ranges with equal values are joined. Ranges may be huge (10**12 wide). Ignore set calls where lo >= hi.",
'''
class RangeMap:
    def __init__(self): self.r = []
    def set(self, lo, hi, value):
        if lo >= hi: return
        n = [(lo, hi, value)]
        for a, b, v in self.r:
            if a < lo: n.append((a, min(b, lo), v))
            if b > hi: n.append((max(a, hi), b, v))
        out = []
        for a, b, v in sorted(n, key=lambda t: t[0]):
            if out and out[-1][1] == a and out[-1][2] == v: out[-1] = (out[-1][0], b, v)
            else: out.append((a, b, v))
        self.r = out
    def get(self, x):
        return next((v for a, b, v in self.r if a <= x < b), None)
    def items(self): return list(self.r)
''', '''
m = RangeMap(); m.set(0, 10**12, "a"); m.set(5, 10, "b")
assert m.items() == [(0, 5, "a"), (5, 10, "b"), (10, 10**12, "a")]
assert m.get(5) == "b" and m.get(10) == "a" and m.get(-1) is None and m.get(10**12) is None
m.set(5, 10, "a"); assert m.items() == [(0, 10**12, "a")]
m.set(3, 3, "z"); m.set(9, 2, "z"); assert m.items() == [(0, 10**12, "a")]
m.set(-5, 2 * 10**12, "c"); assert m.items() == [(-5, 2 * 10**12, "c")]
m.set(3 * 10**12, 4 * 10**12, "c"); assert len(m.items()) == 2
''')
T(D, "trie_autocomplete", "Write class Words with add(word), which may be called repeatedly for the same word, and suggest(prefix, k), returning up to k words starting with prefix, the most often added first and ties alphabetical.",
'''
class Words:
    def __init__(self): self.c = {}
    def add(self, w): self.c[w] = self.c.get(w, 0) + 1
    def suggest(self, p, k):
        return sorted((w for w in self.c if w.startswith(p)), key=lambda w: (-self.c[w], w))[:k]
''', '''
w = Words()
for x in "car cat car dog cart cat car cow".split(): w.add(x)
assert w.suggest("ca", 2) == ["car", "cat"]
assert w.suggest("c", 10) == ["car", "cat", "cart", "cow"]
assert w.suggest("car", 5) == ["car", "cart"]
assert w.suggest("z", 3) == [] and w.suggest("c", 0) == []
assert w.suggest("", 3) == ["car", "cat", "cart"]
w.add("cow"); w.add("cow"); assert w.suggest("c", 2) == ["car", "cow"]
''')
T(D, "median_stream", "Write class Median with add(x) and median(). median() returns the middle value, or the mean of the two middle values, or None when empty. 100000 adds, each followed by median(), must finish in under three seconds.",
'''
import heapq
class Median:
    def __init__(self): self.lo, self.hi = [], []
    def add(self, x):
        heapq.heappush(self.hi, -heapq.heappushpop(self.lo, -x))
        if len(self.hi) > len(self.lo): heapq.heappush(self.lo, -heapq.heappop(self.hi))
    def median(self):
        if not self.lo: return None
        if len(self.lo) > len(self.hi): return -self.lo[0]
        return (self.hi[0] - self.lo[0]) / 2
''', '''
m = Median(); assert m.median() is None
r = []
for x in [5, 1, 9, 9, -4, 2]: m.add(x); r.append(m.median())
assert r == [5, 3, 5, 7, 5, 3.5]
m = Median()
for i in range(100000): m.add((i * 7919) % 100003); m.median()
assert m.median() == sorted((i * 7919) % 100003 for i in range(100000))[49999] / 2 + sorted((i * 7919) % 100003 for i in range(100000))[50000] / 2
''')
T(D, "union_find_groups", "Write class Groups(n) for items 0..n-1, each starting alone, with join(a, b) returning True if it merged two groups and False if already together, same(a, b), size(a) giving the size of a's group, and count() giving the number of groups. It must handle a chain of 200000 joins without hitting recursion limits.",
'''
class Groups:
    def __init__(self, n): self.p, self.s, self.n = list(range(n)), [1] * n, n
    def _f(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a
    def join(self, a, b):
        a, b = self._f(a), self._f(b)
        if a == b: return False
        if self.s[a] < self.s[b]: a, b = b, a
        self.p[b] = a; self.s[a] += self.s[b]; self.n -= 1
        return True
    def same(self, a, b): return self._f(a) == self._f(b)
    def size(self, a): return self.s[self._f(a)]
    def count(self): return self.n
''', '''
g = Groups(5)
assert g.join(0, 1) is True and g.join(1, 0) is False
assert g.join(2, 3) is True and g.join(3, 1) is True
assert g.same(0, 2) is True and g.same(0, 4) is False
assert g.size(2) == 4 and g.size(4) == 1 and g.count() == 2
g = Groups(200001)
for i in range(200000): g.join(i + 1, i)
assert g.count() == 1 and g.size(0) == 200001 and g.same(0, 200000)
''')
T(D, "expiring_cache", "Write class Expiring(ttl) with put(key, value, now), get(key, now), returning the value or None, and live(now), the number of unexpired keys. An entry put at time t is valid while now < t + ttl. put refreshes the entry; get does not. Times never go backwards.",
'''
class Expiring:
    def __init__(self, ttl): self.t, self.d = ttl, {}
    def put(self, k, v, now): self.d[k] = (v, now + self.t)
    def get(self, k, now):
        v, e = self.d.get(k, (None, now))
        return v if now < e else None
    def live(self, now): return sum(now < e for _, e in self.d.values())
''', '''
c = Expiring(10); c.put("a", 1, 0); c.put("b", 2, 5)
assert c.get("a", 9) == 1 and c.get("a", 10) is None and c.live(10) == 1
assert c.get("b", 14) == 2 and c.get("b", 15) is None and c.live(15) == 0
c.put("a", 3, 20); c.put("a", 4, 25); assert c.get("a", 34) == 4 and c.live(34) == 1 and c.get("zz", 34) is None
''')
T(D, "sparse_matrix", "Write class Sparse(rows, cols) storing only non-zero cells. Support m[r, c] (0 if unset; IndexError if outside the matrix, including negative indexes), m[r, c] = v (storing 0 removes the cell), len(m) for the number of non-zero cells, and a @ b for matrix multiplication returning a Sparse (ValueError if the shapes do not fit). Expose rows and cols attributes. Matrices may be 10**6 by 10**6.",
'''
class Sparse:
    def __init__(self, rows, cols): self.rows, self.cols, self.d = rows, cols, {}
    def _c(self, k):
        if not (0 <= k[0] < self.rows and 0 <= k[1] < self.cols): raise IndexError(k)
    def __getitem__(self, k): self._c(k); return self.d.get(k, 0)
    def __setitem__(self, k, v):
        self._c(k)
        if v: self.d[k] = v
        else: self.d.pop(k, None)
    def __len__(self): return len(self.d)
    def __matmul__(self, o):
        if self.cols != o.rows: raise ValueError("shape")
        by = {}
        for (r, c), v in o.d.items(): by.setdefault(r, []).append((c, v))
        out = Sparse(self.rows, o.cols)
        for (r, c), v in self.d.items():
            for c2, v2 in by.get(c, ()): out[r, c2] = out[r, c2] + v * v2
        return out
''', '''
def fails(f, e):
    try: f()
    except e: return True
    return False
a = Sparse(2, 3); a[0, 0] = 1; a[0, 2] = 2; a[1, 1] = 3
b = Sparse(3, 2); b[0, 1] = 4; b[2, 1] = -2; b[1, 0] = 5
c = a @ b
assert (c.rows, c.cols, c[0, 1], c[1, 0], len(c)) == (2, 2, 0, 15, 1)
a[0, 0] = 0; assert len(a) == 2 and a[0, 0] == 0
assert fails(lambda: a[2, 0], IndexError) and fails(lambda: a[0, -1], IndexError) and fails(lambda: a[0, 3], IndexError)
assert fails(lambda: a @ a, ValueError)
n = 10**6; h = Sparse(n, n); h[n - 1, 0] = 2; k = Sparse(n, n); k[0, n - 1] = 3
assert (h @ k)[n - 1, n - 1] == 6
''')
T(D, "ring_buffer", "Write class Ring(size) with push(x), which overwrites the oldest item when full, len(r), r[i] where 0 is the oldest item and negative indexes work like a list (IndexError when out of range), and iteration from oldest to newest.",
'''
class Ring:
    def __init__(self, size): self.n, self.b, self.s = size, [], 0
    def push(self, x):
        if len(self.b) < self.n: self.b.append(x)
        else: self.b[self.s] = x; self.s = (self.s + 1) % self.n
    def __len__(self): return len(self.b)
    def __getitem__(self, i):
        n = len(self.b)
        if i < 0: i += n
        if not 0 <= i < n: raise IndexError(i)
        return self.b[(self.s + i) % n]
    def __iter__(self): return (self[i] for i in range(len(self)))
''', '''
r = Ring(3); assert list(r) == [] and len(r) == 0
for x in "abcde": r.push(x)
assert list(r) == ["c", "d", "e"] and len(r) == 3
assert r[0] == "c" and r[-1] == "e" and r[-3] == "c"
for i in (3, -4):
    try: r[i]; assert False, "no IndexError"
    except IndexError: pass
r = Ring(4); r.push(1); r.push(2); assert list(r) == [1, 2] and r[-1] == 2
''')
T(D, "event_bus", "Write class Bus with on(name, fn, priority=0), returning a function that unsubscribes that one registration, and emit(name, *args), which calls handlers by highest priority first (ties in registration order) and returns the list of results. Handlers added or removed during an emit do not affect that emit. Calling an unsubscribe function twice is harmless.",
'''
class Bus:
    def __init__(self): self.h, self.n = {}, 0
    def on(self, name, fn, priority=0):
        self.n += 1; key = (-priority, self.n)
        self.h.setdefault(name, {})[key] = fn
        return lambda: self.h[name].pop(key, None) and None
    def emit(self, name, *args):
        return [f(*args) for _, f in sorted(self.h.get(name, {}).items(), key=lambda t: t[0])]
''', '''
b = Bus(); f = lambda x: x
u1 = b.on("e", f); u2 = b.on("e", f); b.on("e", lambda x: -x, priority=5); b.on("e", lambda x: x * 10, priority=-1)
assert b.emit("e", 3) == [-3, 3, 3, 30]
u1(); u1(); assert b.emit("e", 3) == [-3, 3, 30]
assert b.emit("none") == []
b = Bus()
b.on("a", lambda: b.on("a", lambda: "late") and "one"); us = []
b.on("a", lambda: us[0]()); us.append(b.on("a", lambda: "three"))
r = b.emit("a"); assert len(r) == 3 and r[0] == "one" and r[2] == "three"
assert b.emit("a")[-1] == "late" and "three" not in b.emit("a")
''')

# ---------------------------------------------------------------- parsing and text (12)
P = "parsing"
T(P, "calculator", "Write calc(s): evaluate an arithmetic string with + - * / parentheses, unary minus, decimals and spaces, using normal precedence and left associativity. Return a float. Raise ValueError for malformed input. Do not use eval, exec or ast.",
'''
import re
def calc(s):
    t = re.findall(r"\\d+\\.?\\d*|\\.\\d+|\\S", s) + ["$"]
    i = 0
    def nxt():
        nonlocal i; i += 1; return t[i - 1]
    def atom():
        x = nxt()
        if x == "-": return -atom()
        if x == "(":
            v = add()
            if nxt() != ")": raise ValueError("paren")
            return v
        try: return float(x)
        except ValueError: raise ValueError("bad token " + x)
    def mul():
        v = atom()
        while t[i] in "*/":
            v = v * atom() if nxt() == "*" else v / atom()
        return v
    def add():
        v = mul()
        while t[i] in "+-":
            v = v + mul() if nxt() == "+" else v - mul()
        return v
    v = add()
    if t[i] != "$": raise ValueError("trailing")
    return v
''', '''
for s, v in [("1+2*3", 7), ("(1+2)*3", 9), ("10-4-3", 3), ("16/4/2", 2), ("-3 + 5", 2), ("2*-3", -6), ("-(2+1.5)*2", -7), (" 0.5 * 4 ", 2)]:
    assert abs(calc(s) - v) < 1e-9, s
for s in ["", "1+", "(1", "1 2", "1)", "*3", "a"]:
    try: calc(s); ok = False
    except ValueError: ok = True
    assert ok, s
''')
T(P, "csv_line", "Write parse(line): split one CSV line into fields. Fields may be wrapped in double quotes, inside which commas are literal and two double quotes mean one. Keep spaces. Do not import csv.",
'''
def parse(line):
    out, cur, q, i = [], "", False, 0
    while i < len(line):
        c = line[i]
        if q:
            if c == '"':
                if line[i+1:i+2] == '"': cur += '"'; i += 1
                else: q = False
            else: cur += c
        elif c == '"': q = True
        elif c == ',': out.append(cur); cur = ""
        else: cur += c
        i += 1
    return out + [cur]
''', r'''
assert parse('a,b,c') == ['a', 'b', 'c']
assert parse('a,"b,c",d') == ['a', 'b,c', 'd']
assert parse('"he said ""hi""",x') == ['he said "hi"', 'x']
assert parse('') == ['']
assert parse(',,') == ['', '', '']
assert parse('"",a b ,""\"\"') == ['', 'a b ', '"']
''')
T(P, "duration", "Write seconds(s): convert strings like '1h30m', '45s', '2d 3h' or '90m' to integer seconds, using units d, h, m, s. Units must appear at most once and in the order d, h, m, s. Spaces between parts are allowed. Raise ValueError for anything else, including an empty string.",
'''
import re
def seconds(s):
    m = re.fullmatch(r"\\s*(?:(\\d+)d)?\\s*(?:(\\d+)h)?\\s*(?:(\\d+)m)?\\s*(?:(\\d+)s)?\\s*", s)
    if not m or not any(m.groups()): raise ValueError(s)
    return sum(int(g or 0) * k for g, k in zip(m.groups(), (86400, 3600, 60, 1)))
''', '''
assert seconds("1h30m") == 5400 and seconds("45s") == 45 and seconds("2d 3h") == 183600 and seconds("90m") == 5400
assert seconds("1d1h1m1s") == 90061 and seconds("0s") == 0
for s in ["", "  ", "5", "1m1h", "1h1h", "1.5h", "-1s", "3x"]:
    try: seconds(s); ok = False
    except ValueError: ok = True
    assert ok, s
''')
T(P, "wrap_text", "Write wrap(text, width): split on whitespace and greedily fill lines with words separated by single spaces, each line at most width characters. A word longer than width is cut into width-sized pieces, starting on a new line; its last piece can be followed by more words. Return a list of lines.",
'''
def wrap(text, width):
    lines, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) <= width: cur += " " + w; continue
        if cur: lines.append(cur)
        while len(w) > width: lines.append(w[:width]); w = w[width:]
        cur = w
    return lines + [cur] if cur else lines
''', '''
assert wrap("the quick brown fox", 9) == ["the quick", "brown fox"]
assert wrap("the quick brown fox", 8) == ["the", "quick", "brown", "fox"]
assert wrap("a abcdefgh ij", 3) == ["a", "abc", "def", "gh", "ij"]
assert wrap("abcdefg h", 3) == ["abc", "def", "g h"]
assert wrap("  ", 5) == [] and wrap("abcd", 4) == ["abcd"] and wrap("a\\n b", 5) == ["a b"]
''')
T(P, "ini_config", "Write load(text): parse INI text into {section: {key: value}}. Lines are '[section]', 'key = value', blank, or comments starting with # or ;. Strip whitespace around names and values. A value may contain '='. Keys before any section go in section ''. (Include '' only if it has keys.) Repeated sections merge and later keys win. Raise ValueError naming the 1-based line number for any other line.",
'''
def load(text):
    out, sec = {}, ""
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line[0] in "#;": continue
        if line[0] == "[" and line[-1] == "]":
            sec = line[1:-1].strip(); out.setdefault(sec, {})
        elif "=" in line:
            k, v = line.split("=", 1); out.setdefault(sec, {})[k.strip()] = v.strip()
        else: raise ValueError(f"line {n}")
    return out
''', '''
t = "top = 1\\n[a]\\nx = 1 = 2\\n ; note\\n# c\\n\\n[ b ]\\ny=\\n[a]\\nx=3\\nz = q\\n[empty]"
assert load(t) == {"": {"top": "1"}, "a": {"x": "3", "z": "q"}, "b": {"y": ""}, "empty": {}}
assert load("[a]\\nx = 1 = 2") == {"a": {"x": "1 = 2"}} and load("") == {}
assert load("k = v]\\n[a]") == {"": {"k": "v]"}, "a": {}}
try: load("[a]\\n\\nbroken"); assert False
except ValueError as e: assert "3" in str(e)
''')
T(P, "template_render", "Write render(tpl, data): replace {{name}} with str(data[name]), allowing spaces inside the braces and dotted paths such as {{user.name}} into nested dicts. {{#items}}...{{/items}} repeats its body for each dict in the list data['items'], with names looked up in the item first and then in the outer data. A missing name becomes an empty string. Sections can be nested, but not inside one of the same name.",
'''
import re
def render(tpl, data):
    def look(path):
        cur = data
        for p in path.split("."):
            if not isinstance(cur, dict) or p not in cur: return None
            cur = cur[p]
        return cur
    def sec(m): return "".join(render(m[2], {**data, **it}) for it in look(m[1]) or [])
    def rep(m):
        if m[1]: return sec(m)
        v = look(m[3]); return "" if v is None else str(v)
    return re.sub(r"\\{\\{#\\s*([\\w.]+)\\s*\\}\\}(.*?)\\{\\{/\\s*\\1\\s*\\}\\}|\\{\\{\\s*([\\w.]+)\\s*\\}\\}", rep, tpl, flags=re.S)
''', '''
assert render("Hi {{ name }}!", {"name": "Al"}) == "Hi Al!"
assert render("{{u.n}}-{{u.x}}-{{zz}}", {"u": {"n": 0}}) == "0--"
assert render("{{#xs}}[{{a}}{{b}}]{{/xs}}", {"b": 9, "xs": [{"a": 1}, {"a": 2, "b": 3}]}) == "[19][23]"
assert render("{{#xs}}a{{/xs}}b", {"xs": []}) == "b"
assert render("{{#p}}{{n}}:{{#q}}{{m}}{{n}},{{/q}};{{/p}}", {"p": [{"n": "A", "q": [{"m": 1}, {"m": 2}]}, {"n": "B", "q": []}]}) == "A:1A,2A,;B:;"
assert render("{{a}}", {"a": "{{b}}", "b": 1}) == "{{b}}"
''')
T(P, "json_pointer_diff", "Write diff(a, b): compare two JSON-like values (dict, list, str, int, None). Return a sorted list of (path, old, new) for each difference. Paths look like '/users/0/name' and the root is ''. Dicts are compared by key and lists by index. A missing side is given as the string '<none>'. Values of different types, or unequal leaf values, are one difference at that path.",
'''
def diff(a, b, p=""):
    if type(a) is type(b) and isinstance(a, (dict, list)):
        da, db = (x if isinstance(x, dict) else dict(enumerate(x)) for x in (a, b))
        out = []
        for k in set(da) | set(db):
            q = f"{p}/{k}"
            if k not in da: out.append((q, "<none>", db[k]))
            elif k not in db: out.append((q, da[k], "<none>"))
            else: out += diff(da[k], db[k], q)
        return sorted(out, key=lambda t: t[0])
    return [] if type(a) is type(b) and a == b else [(p, a, b)]
''', '''
assert diff({"a": 1}, {"a": 1}) == []
assert diff({"a": 1, "b": 2}, {"a": 3, "c": 4}) == [("/a", 1, 3), ("/b", 2, "<none>"), ("/c", "<none>", 4)]
assert diff({"u": [{"n": "x"}, 5]}, {"u": [{"n": "y"}]}) == [("/u/0/n", "x", "y"), ("/u/1", 5, "<none>")]
assert diff(1, "1") == [("", 1, "1")] and diff([], {}) == [("", [], {})] and diff(None, None) == []
''')
T(P, "glob_match", "Write match(pattern, name): '?' matches one character, '*' any run of characters (including none), '[abc]' one listed character and '[!abc]' one unlisted character. Everything else is literal and the whole name must match. Do not import fnmatch, glob or re. Patterns may contain many stars, so avoid exponential time.",
'''
def match(pattern, name):
    toks, i = [], 0
    while i < len(pattern):
        if pattern[i] == "[" and "]" in pattern[i+1:]:
            j = pattern.index("]", i + 1); toks.append(pattern[i:j]); i = j + 1
        else: toks.append(pattern[i]); i += 1
    pos = {0}
    for t in toks:
        if t == "*": pos = set(range(min(pos), len(name) + 1)) if pos else pos
        else:
            def ok(c):
                if t == "?": return True
                if t[0] == "[" and len(t) > 1: return (c not in t[2:]) if t[1] == "!" else c in t[1:]
                return c == t
            pos = {p + 1 for p in pos if p < len(name) and ok(name[p])}
    return len(name) in pos
''', '''
for p, n, r in [("*.txt", "a.txt", 1), ("*.txt", "a.txt2", 0), ("a?c", "abc", 1), ("a?c", "ac", 0), ("[ab]*", "bxx", 1), ("[ab]*", "cxx", 0),
                ("[!ab]x", "cx", 1), ("[!ab]x", "ax", 0), ("", "", 1), ("*", "", 1), ("a.c", "abc", 0), ("a*b*c", "a__b_b_c", 1), ("a*b", "ba", 0), ("**a", "bba", 1), ("[a]", "a", 1), ("[a]", "b", 0)]:
    assert bool(match(p, n)) == bool(r), (p, n)
assert not match("*a" * 25 + "b", "a" * 200)
''')
T(P, "log_summary", "Write summarize(lines): each valid line looks like '2024-05-01T10:00:03 ERROR db: connection lost' (timestamp, level, component, colon, space, message). Skip lines that do not fit. Return a dict mapping component to {'count': total lines, 'errors': number at level ERROR, 'last': message of the line with the latest timestamp}. Lines may be out of order; for equal timestamps the later line wins.",
'''
import re
def summarize(lines):
    out, ts = {}, {}
    for l in lines:
        m = re.fullmatch(r"(\\d{4}-\\d\\d-\\d\\dT\\d\\d:\\d\\d:\\d\\d) ([A-Z]+) ([^\\s:]+): (.*)", l.rstrip("\\n"))
        if not m: continue
        t, lev, c, msg = m.groups()
        d = out.setdefault(c, {"count": 0, "errors": 0, "last": ""})
        d["count"] += 1; d["errors"] += lev == "ERROR"
        if t >= ts.get(c, ""): ts[c] = t; d["last"] = msg
    return out
''', '''
r = summarize(["2024-05-01T10:00:03 ERROR db: lost: retry", "junk", "2024-05-01T09:00:00 INFO db: up", "2024-05-01T10:00:00 INFO web: a", "2024-05-01T10:00:00 WARN web: b", ""])
assert r == {"db": {"count": 2, "errors": 1, "last": "lost: retry"}, "web": {"count": 2, "errors": 0, "last": "b"}}
assert summarize([]) == {}
''')
T(P, "run_length", "Write encode(s) and decode(s). encode replaces each run of a repeated character with its count and the character, omitting a count of 1: 'aaab' becomes '3ab'. The text may itself contain digits and backslashes: write a digit or backslash with a backslash before it, so '111' becomes '3\\1' (three characters: 3, backslash, 1). decode reverses it exactly.",
'''
from itertools import groupby
def encode(s):
    out = ""
    for c, g in groupby(s):
        n = len(list(g)); out += (str(n) if n > 1 else "") + ("\\\\" + c if c in "0123456789\\\\" else c)
    return out
def decode(s):
    out, n, i = "", "", 0
    while i < len(s):
        c = s[i]
        if c in "0123456789": n += c
        else:
            if c == "\\\\": i += 1; c = s[i]
            out += c * int(n or 1); n = ""
        i += 1
    return out
''', r'''
assert encode("aaab") == "3ab" and encode("111") == "3\\1" and encode("") == "" and encode("\\") == "\\\\"
assert encode("a" * 12 + "7") == "12a\\7" and decode("12a\\7") == "a" * 12 + "7"
for s in ["", "abc", "112233", "\\\\\\1", "a11b\\", "  x", "z" * 100 + "9" * 11]: assert decode(encode(s)) == s, s
''')
T(P, "markdown_table", "Write table(md): parse a Markdown table (header row, separator row such as '|---|:-:|', data rows, outer pipes always present) into a list of dicts keyed by header. Trim cells. '\\|' inside a cell is a literal pipe. Short rows are filled with '' and extra cells dropped. Ignore blank lines around the table.",
'''
import re
def table(md):
    rows = []
    for l in md.strip().splitlines():
        cells = re.split(r"(?<!\\\\)\\|", l.strip())[1:-1]
        rows.append([c.strip().replace("\\\\|", "|") for c in cells])
    h = rows[0]
    return [dict(zip(h, r + [""] * len(h))) for r in rows[2:]]
''', r'''
t = "\n| a | b |\n|---|:-:|\n| 1 | x \\| y |\n| 2 |\n| 3 | 4 | 5 |\n\n"
assert table(t) == [{"a": "1", "b": "x | y"}, {"a": "2", "b": ""}, {"a": "3", "b": "4"}]
assert table("|h|\n|-|") == []
''')
T(P, "bracket_repair", "Write check(s): s contains any text with brackets ()[]{}. Text inside double quotes is ignored, where a backslash escapes the next character. Return -1 if the brackets are balanced, otherwise the 0-based index of the first closing bracket that does not match, or if there is none, the index of the innermost bracket left open.",
'''
def check(s):
    st, q, i = [], False, 0
    while i < len(s):
        c = s[i]
        if q:
            if c == "\\\\": i += 1
            elif c == '"': q = False
        elif c == '"': q = True
        elif c in "([{": st.append(i)
        elif c in ")]}":
            if not st or "([{".index(s[st[-1]]) != ")]}".index(c): return i
            st.pop()
        i += 1
    return st[-1] if st else -1
''', r'''
for s, v in [("", -1), ("a(b[c]{d})", -1), ("(]", 1), (")", 0), ("([)", 2), ("((a)", 0), ("([", 1), ('("]")', -1), ('("\\")")', -1), ('"("', -1), ("{(})", 2)]:
    assert check(s) == v, (s, check(s))
''')

# ---------------------------------------------------------------- debugging (12): given code is wrong
B = "debugging"
def Bug(name, prompt, bad, ref, tests): T(B, name, prompt + " The code below is buggy. Return the complete corrected code, keeping all names.", ref, tests, given=bad)
Bug("binary_search_bounds", "first_at_least(a, x) should return the first index i with a[i] >= x in sorted list a, or len(a) if none.",
'''
def first_at_least(a, x):
    lo, hi = 0, len(a) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    return lo
''', '''
def first_at_least(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x: lo = mid + 1
        else: hi = mid
    return lo
''', '''
for a in ([], [1], [1, 2, 2, 2, 5], [3, 3]):
    for x in range(0, 7): assert first_at_least(a, x) == next((i for i, v in enumerate(a) if v >= x), len(a))
''')
Bug("shared_default", "Each Cart should have its own items, and total() should be the sum of price * qty after applying the discount as a percentage (10 means 10% off).",
'''
class Cart:
    def __init__(self, items=[], discount=0):
        self.items = items
        self.discount = discount
    def add(self, price, qty=1):
        self.items.append((price, qty))
        return self
    def total(self):
        t = 0
        for price, qty in self.items:
            t = price * qty
        return t - self.discount / 100
''', '''
class Cart:
    def __init__(self, items=None, discount=0):
        self.items = list(items or [])
        self.discount = discount
    def add(self, price, qty=1):
        self.items.append((price, qty))
        return self
    def total(self):
        return sum(p * q for p, q in self.items) * (1 - self.discount / 100)
''', '''
a = Cart().add(10, 2).add(5); b = Cart(discount=10).add(100)
assert abs(a.total() - 25) < 1e-9 and abs(b.total() - 90) < 1e-9 and Cart().total() == 0
src = [(1, 1)]; c = Cart(src); c.add(2); assert src == [(1, 1)] and abs(c.total() - 3) < 1e-9
''')
Bug("late_binding", "make_steps(names, log) should return one function per name; calling a function appends 'index:name' to log, with indexes starting at 1.",
'''
def make_steps(names, log):
    steps = []
    for i, name in enumerate(names):
        steps.append(lambda: log.append(f"{i}:{name}"))
    return steps
''', '''
def make_steps(names, log):
    return [lambda i=i, name=name: log.append(f"{i}:{name}") for i, name in enumerate(names, 1)]
''', '''
log = []; s = make_steps(["a", "b", "c"], log); s[2](); s[0](); s[1](); assert log == ["3:c", "1:a", "2:b"]
''')
Bug("remove_while_iterating", "clean(records) should remove, in place, every record whose 'status' is 'dead' or missing, keep the order of the others, and return the number removed.",
'''
def clean(records):
    removed = 0
    for r in records:
        if r["status"] == "dead":
            records.remove(r)
            removed += 1
    return removed
''', '''
def clean(records):
    n = len(records)
    records[:] = [r for r in records if r.get("status", "dead") != "dead"]
    return n - len(records)
''', '''
r = [{"id": 1, "status": "dead"}, {"id": 2, "status": "dead"}, {"id": 3, "status": "ok"}, {"id": 4}, {"id": 5, "status": "new"}]
k = r; assert clean(r) == 3 and [x["id"] for x in k] == [3, 5]
assert clean([]) == 0
''')
Bug("generator_exhausted", "stats(nums) should return (mean, population variance) for any non-empty iterable, including a generator.",
'''
def stats(nums):
    n = sum(1 for _ in nums)
    mean = sum(nums) // n
    var = sum((x - mean) ** 2 for x in nums) / (n - 1)
    return mean, var
''', '''
def stats(nums):
    nums = list(nums)
    mean = sum(nums) / len(nums)
    return mean, sum((x - mean) ** 2 for x in nums) / len(nums)
''', '''
m, v = stats(x for x in [1, 2, 3, 4]); assert abs(m - 2.5) < 1e-9 and abs(v - 1.25) < 1e-9
assert stats([7]) == (7, 0)
''')
Bug("memo_ignores_argument", "count_paths(grid, k) should count right/down paths from the top left to the bottom right that visit exactly k cells containing 1. The grid is a list of rows of 0/1.",
'''
def count_paths(grid, k, r=0, c=0, seen=0, memo={}):
    if r == len(grid) or c == len(grid[0]):
        return 0
    if (r, c) in memo:
        return memo[(r, c)]
    seen += grid[r][c]
    if r == len(grid) - 1 and c == len(grid[0]) - 1:
        return 1 if seen == k else 0
    memo[(r, c)] = (count_paths(grid, k, r + 1, c, seen, memo)
                    + count_paths(grid, k, r, c + 1, seen, memo))
    return memo[(r, c)]
''', '''
def count_paths(grid, k):
    memo = {}
    def go(r, c, seen):
        if r == len(grid) or c == len(grid[0]): return 0
        seen += grid[r][c]
        if r == len(grid) - 1 and c == len(grid[0]) - 1: return int(seen == k)
        if (r, c, seen) not in memo: memo[r, c, seen] = go(r + 1, c, seen) + go(r, c + 1, seen)
        return memo[r, c, seen]
    return go(0, 0, 0)
''', '''
g = [[0, 1, 0], [1, 0, 1], [0, 1, 0]]
assert [count_paths(g, k) for k in range(4)] == [0, 0, 6, 0]
assert count_paths([[1, 1], [0, 0]], 2) == 1 and count_paths([[1, 1], [0, 0]], 1) == 1
assert sum(count_paths([[i & 1] * 12 for i in range(12)], k) for k in range(30)) == 705432
''')
Bug("float_money", "split_bill(total, n) takes a string such as '10.00' and should return n strings with two decimals that add up exactly to the total. Any spare cents go one each to the first people.",
'''
def split_bill(total, n):
    share = round(float(total) / n, 2)
    return [str(share)] * n
''', '''
def split_bill(total, n):
    w, _, f = total.partition(".")
    q, r = divmod(int(w) * 100 + int((f + "00")[:2]), n)
    return [f"{(q + (i < r)) // 100}.{(q + (i < r)) % 100:02d}" for i in range(n)]
''', '''
assert split_bill("10.00", 3) == ["3.34", "3.33", "3.33"]
assert split_bill("0.05", 2) == ["0.03", "0.02"] and split_bill("9.00", 2) == ["4.50", "4.50"]
assert split_bill("0.02", 3) == ["0.01", "0.01", "0.00"]
assert split_bill("90071992547409.93", 1) == ["90071992547409.93"]
''')
Bug("thread_race", "Counter should be safe when many threads call add() at once, and snapshot() should return a copy that later calls do not change.",
'''
import threading, time
class Counter:
    def __init__(self):
        self.counts = {}
    def add(self, key):
        lock = threading.Lock()
        with lock:
            n = self.counts.get(key, 0)
            time.sleep(0)
            self.counts[key] = n + 1
    def snapshot(self):
        return self.counts
''', '''
import threading, time
class Counter:
    def __init__(self):
        self.counts = {}
        self.lock = threading.Lock()
    def add(self, key):
        with self.lock:
            n = self.counts.get(key, 0)
            time.sleep(0)
            self.counts[key] = n + 1
    def snapshot(self):
        with self.lock: return dict(self.counts)
''', '''
import sys; sys.setswitchinterval(1e-6)
c = Counter(); ts = [threading.Thread(target=lambda: [c.add("x") for _ in range(1500)]) for _ in range(8)]
[t.start() for t in ts]; [t.join() for t in ts]
s = c.snapshot(); assert s == {"x": 12000}; c.add("x"); assert s == {"x": 12000} and c.snapshot() == {"x": 12001}
''')
Bug("linked_list_reverse", "reverse_between(head, i, j) should reverse nodes i to j (1-based, inclusive) of a singly linked list in place and return the head.",
'''
class Node:
    def __init__(self, val, next=None):
        self.val, self.next = val, next
def reverse_between(head, i, j):
    prev = head
    for _ in range(i - 1):
        prev = prev.next
    cur = prev.next
    for _ in range(j - i):
        nxt = cur.next
        nxt.next = prev.next
        cur.next = nxt.next
        prev.next = nxt
    return head
''', '''
class Node:
    def __init__(self, val, next=None):
        self.val, self.next = val, next
def reverse_between(head, i, j):
    dummy = prev = Node(0, head)
    for _ in range(i - 1): prev = prev.next
    cur = prev.next
    for _ in range(j - i):
        nxt = cur.next
        cur.next = nxt.next
        nxt.next = prev.next
        prev.next = nxt
    return dummy.next
''', '''
def mk(xs):
    h = None
    for x in reversed(xs): h = Node(x, h)
    return h
def ls(h):
    o = []
    while h and len(o) < 50: o.append(h.val); h = h.next
    return o
for n in range(1, 6):
    for i in range(1, n + 1):
        for j in range(i, n + 1):
            x = list(range(n)); assert ls(reverse_between(mk(x), i, j)) == x[:i-1] + x[i-1:j][::-1] + x[j:]
''')
Bug("retry_logic", "retry(fn, attempts, wait) should call fn until it succeeds and return its result, making at most `attempts` calls in total. Between calls (not after the last) it calls wait(d) with d = 1, 2, 4, ... If every call fails it re-raises the last exception. KeyboardInterrupt must not be swallowed.",
'''
def retry(fn, attempts, wait):
    delay = 1
    for i in range(attempts + 1):
        try:
            result = fn()
        except:
            delay *= 2
            wait(delay)
    return result
''', '''
def retry(fn, attempts, wait):
    for i in range(attempts):
        try: return fn()
        except Exception:
            if i == attempts - 1: raise
            wait(2 ** i)
''', '''
def flaky(k, exc=ValueError):
    st = {"n": 0}
    def f():
        st["n"] += 1
        if st["n"] <= k: raise exc(str(st["n"]))
        return "ok"
    f.st = st; return f
w = []; f = flaky(3); assert retry(f, 5, w.append) == "ok" and w == [1, 2, 4] and f.st["n"] == 4
w = []; f = flaky(9)
try: retry(f, 3, w.append); assert False, "no raise"
except ValueError as e: assert str(e) == "3" and w == [1, 2] and f.st["n"] == 3
f = flaky(1, KeyboardInterrupt)
try: retry(f, 3, w.append); assert False, "swallowed"
except KeyboardInterrupt: assert f.st["n"] == 1
''')
Bug("pagination", "page(items, number, size) should return a dict with 'items' for that 1-based page, 'pages' (total pages, 0 when empty), 'prev' and 'next' (page numbers or None). Out-of-range pages have no items, prev None and next None.",
'''
def page(items, number, size):
    pages = len(items) // size + 1
    start = number * size
    return {
        "items": items[start:start + size - 1],
        "pages": pages,
        "prev": number - 1,
        "next": number + 1 if number < pages else None,
    }
''', '''
def page(items, number, size):
    pages = (len(items) + size - 1) // size
    if not 1 <= number <= pages: return {"items": [], "pages": pages, "prev": None, "next": None}
    s = (number - 1) * size
    return {"items": items[s:s + size], "pages": pages, "prev": number - 1 or None, "next": number + 1 if number < pages else None}
''', '''
x = list(range(6))
assert page(x, 1, 3) == {"items": [0, 1, 2], "pages": 2, "prev": None, "next": 2}
assert page(x, 2, 3) == {"items": [3, 4, 5], "pages": 2, "prev": 1, "next": None}
assert page(x, 2, 4) == {"items": [4, 5], "pages": 2, "prev": 1, "next": None}
for n in (0, 3, -1): assert page(x, n, 3) == {"items": [], "pages": 2, "prev": None, "next": None}
assert page([], 1, 3) == {"items": [], "pages": 0, "prev": None, "next": None}
''')
Bug("deep_merge", "merge(base, extra) should return a new dict: nested dicts merge recursively, lists are concatenated, a None in extra deletes the key, and anything else in extra replaces the base value. Neither input may change, and the result must not share mutable objects with them.",
'''
def merge(base, extra):
    out = base
    for k, v in extra.items():
        if isinstance(v, dict):
            out[k] = merge(out[k], v)
        elif isinstance(v, list):
            out[k] += v
        elif v is None:
            del out[k]
        else:
            out[k] = v
    return out
''', '''
from copy import deepcopy
def merge(base, extra):
    out = deepcopy(base)
    for k, v in extra.items():
        o = out.get(k)
        if v is None: out.pop(k, None)
        elif isinstance(v, dict): out[k] = merge(o if isinstance(o, dict) else {}, v)
        elif isinstance(v, list) and isinstance(o, list): out[k] = o + deepcopy(v)
        else: out[k] = deepcopy(v)
    return out
''', '''
from copy import deepcopy as dc
a = {"x": {"p": 1, "q": 2}, "l": [1], "z": 0, "s": 5}; b = {"x": {"q": None, "r": [3]}, "l": [2], "z": None, "gone": None, "n": {"m": 1}, "s": {"t": 1}}
a0, b0 = dc(a), dc(b); r = merge(a, b)
assert r == {"x": {"p": 1, "r": [3]}, "l": [1, 2], "n": {"m": 1}, "s": {"t": 1}}
r["x"]["r"].append(9); r["n"]["m"] = 7; r["l"].append(4); assert a == a0 and b == b0
r = merge({"k": {"d": [1]}}, {"y": [2]}); assert r == {"k": {"d": [1]}, "y": [2]}
''')

# ---------------------------------------------------------------- extending existing code (8)
E = "extend_code"
def Ext(name, prompt, given, ref, tests): T(E, name, prompt + " Return the complete updated code. Existing behaviour must not change.", ref, tests, given=given)
Ext("inventory_reserve", "Add reserve(name, qty), which holds stock and returns a new integer id (1, 2, 3...), raising ValueError if there is not enough available; release(id), which gives held stock back; and commit(id), which removes it permanently. Unknown or finished ids raise KeyError. available() must exclude held stock, and remove() must not take held stock.",
'''
class Inventory:
    def __init__(self):
        self.stock = {}
    def add(self, name, qty):
        self.stock[name] = self.stock.get(name, 0) + qty
    def available(self, name):
        return self.stock.get(name, 0)
    def remove(self, name, qty):
        if self.available(name) < qty:
            raise ValueError("not enough stock")
        self.stock[name] -= qty
''', '''
class Inventory:
    def __init__(self):
        self.stock, self.held, self.n = {}, {}, 0
    def add(self, name, qty):
        self.stock[name] = self.stock.get(name, 0) + qty
    def available(self, name):
        return self.stock.get(name, 0) - sum(q for n, q in self.held.values() if n == name)
    def remove(self, name, qty):
        if self.available(name) < qty: raise ValueError("not enough stock")
        self.stock[name] -= qty
    def reserve(self, name, qty):
        if self.available(name) < qty: raise ValueError("not enough stock")
        self.n += 1; self.held[self.n] = (name, qty); return self.n
    def release(self, id): del self.held[id]
    def commit(self, id):
        name, qty = self.held.pop(id); self.stock[name] -= qty
''', '''
def fails(e, f, *a):
    try: f(*a)
    except e: return True
    return False
i = Inventory(); i.add("a", 10); r = i.reserve("a", 4); assert r == 1 and i.available("a") == 6
assert fails(ValueError, i.remove, "a", 7) and fails(ValueError, i.reserve, "a", 7) and fails(ValueError, i.reserve, "zz", 1)
s = i.reserve("a", 6); assert s == 2 and i.available("a") == 0
i.release(r); assert i.available("a") == 4; i.commit(s); assert i.available("a") == 4
assert fails(KeyError, i.release, r) and fails(KeyError, i.commit, s) and fails(KeyError, i.commit, 99)
i.remove("a", 4); assert i.available("a") == 0 and i.available("q") == 0
''')
Ext("router_params", "Add path parameters: a pattern part such as '<id>' matches any one path part and is passed to the handler as a keyword argument, and '<int:id>' matches only digits and passes an int. Exact routes beat parameter routes; otherwise the first registered wins.",
'''
class Router:
    def __init__(self):
        self.routes = {}
    def add(self, path, handler):
        self.routes[path] = handler
    def handle(self, path):
        if path in self.routes:
            return self.routes[path]()
        return "404"
''', '''
class Router:
    def __init__(self):
        self.routes = {}
    def add(self, path, handler):
        self.routes[path] = handler
    def handle(self, path):
        if path in self.routes and "<" not in path: return self.routes[path]()
        parts = path.split("/")
        for pat, h in self.routes.items():
            ps = pat.split("/"); kw = {}
            if "<" not in pat or len(ps) != len(parts): continue
            for p, v in zip(ps, parts):
                if p.startswith("<int:"):
                    if not (v.isascii() and v.isdigit()): break
                    kw[p[5:-1]] = int(v)
                elif p.startswith("<"):
                    if not v: break
                    kw[p[1:-1]] = v
                elif p != v: break
            else: return h(**kw)
        return "404"
''', '''
r = Router(); r.add("/", lambda: "home"); r.add("/u/<int:id>", lambda id: ("int", id)); r.add("/u/<name>", lambda name: ("str", name))
r.add("/u/me", lambda: "me"); r.add("/a/<x>/b/<int:y>", lambda x, y: (x, y))
assert r.handle("/") == "home" and r.handle("/u/12") == ("int", 12) and r.handle("/u/bob") == ("str", "bob") and r.handle("/u/me") == "me"
assert r.handle("/a/q/b/3") == ("q", 3) and r.handle("/a/q/b/z") == "404" and r.handle("/u/1/2") == "404" and r.handle("/nope") == "404"
''')
Ext("tokenizer_strings", "Add string tokens ('str', value) written in double quotes with the escapes \\n, \\\" and \\\\; comments from # to the end of the line, which are skipped; and two-character operators == != <= >= as single 'op' tokens. An unterminated string raises SyntaxError.",
'''
def tokenize(src):
    out, i = [], 0
    while i < len(src):
        c = src[i]
        if c.isspace():
            i += 1
        elif c.isdigit():
            j = i
            while j < len(src) and src[j].isdigit():
                j += 1
            out.append(("num", int(src[i:j]))); i = j
        elif c.isalpha():
            j = i
            while j < len(src) and src[j].isalnum():
                j += 1
            out.append(("name", src[i:j])); i = j
        else:
            out.append(("op", c)); i += 1
    return out
''', '''
def tokenize(src):
    out, i = [], 0
    while i < len(src):
        c = src[i]
        if c.isspace(): i += 1
        elif c == "#":
            while i < len(src) and src[i] != "\\n": i += 1
        elif c == '"':
            v = ""; i += 1
            while True:
                if i >= len(src): raise SyntaxError("unterminated string")
                if src[i] == '"': break
                if src[i] == "\\\\":
                    i += 1
                    if i >= len(src): raise SyntaxError("unterminated string")
                    v += {"n": "\\n"}.get(src[i], src[i])
                else: v += src[i]
                i += 1
            out.append(("str", v)); i += 1
        elif c.isdigit():
            j = i
            while j < len(src) and src[j].isdigit(): j += 1
            out.append(("num", int(src[i:j]))); i = j
        elif c.isalpha():
            j = i
            while j < len(src) and src[j].isalnum(): j += 1
            out.append(("name", src[i:j])); i = j
        elif src[i:i+2] in ("==", "!=", "<=", ">="): out.append(("op", src[i:i+2])); i += 2
        else: out.append(("op", c)); i += 1
    return out
''', r'''
assert tokenize("a1 = 12+b") == [("name", "a1"), ("op", "="), ("num", 12), ("op", "+"), ("name", "b")]
assert tokenize("a<=1 # x \"\n>==!") == [("name", "a"), ("op", "<="), ("num", 1), ("op", ">="), ("op", "="), ("op", "!")]
assert tokenize('"a # \\"b\\" \\\\n\\n"') == [("str", 'a # "b" \\n\n')]
assert tokenize('""!=""') == [("str", ""), ("op", "!="), ("str", "")]
for s in ('"abc', '"a\\"'):
    try: tokenize(s); assert False
    except SyntaxError: pass
''')
Ext("bank_transactions", "Add a context manager method transaction(): with bank.transaction(): ... undoes every balance change made inside the block if an exception leaves it, and lets the exception continue. Transactions can be nested: an inner failure that is caught undoes only the inner changes. Accounts created inside a failed block disappear.",
'''
class Bank:
    def __init__(self):
        self.bal = {}
    def deposit(self, who, n):
        self.bal[who] = self.bal.get(who, 0) + n
    def transfer(self, a, b, n):
        self.deposit(b, n)
        if self.bal.get(a, 0) < n:
            raise ValueError("insufficient funds")
        self.bal[a] -= n
''', '''
from contextlib import contextmanager
class Bank:
    def __init__(self):
        self.bal = {}
    def deposit(self, who, n):
        self.bal[who] = self.bal.get(who, 0) + n
    def transfer(self, a, b, n):
        self.deposit(b, n)
        if self.bal.get(a, 0) < n: raise ValueError("insufficient funds")
        self.bal[a] -= n
    @contextmanager
    def transaction(self):
        old = dict(self.bal)
        try: yield self
        except BaseException:
            self.bal.clear(); self.bal.update(old); raise
''', '''
b = Bank(); b.deposit("a", 10)
with b.transaction(): b.transfer("a", "b", 4)
assert b.bal == {"a": 6, "b": 4}
try:
    with b.transaction(): b.deposit("a", 1); b.transfer("a", "c", 100)
    assert False, "exception lost"
except ValueError: pass
assert b.bal == {"a": 6, "b": 4}
with b.transaction():
    b.deposit("a", 5)
    try:
        with b.transaction(): b.deposit("a", 50); raise KeyError
    except KeyError: pass
    b.deposit("b", 1)
assert b.bal == {"a": 11, "b": 5}
b.transfer("a", "b", 11); assert b.bal == {"a": 0, "b": 16}
try: b.transfer("nobody", "b", 1); assert False
except ValueError: pass
''')
Ext("cli_flags", "Add support for: '--name=value' as well as '--name value'; '--' after which everything is positional; and short boolean flags that can be combined, so '-vx' sets v and x to True. A lone '-' is positional. An option missing its value raises ValueError.",
'''
def parse_args(argv, bools=()):
    """--name value, or --name for names in bools; the rest is positional."""
    opts, pos, i = {}, [], 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--"):
            name = a[2:]
            if name in bools:
                opts[name] = True
            else:
                i += 1
                opts[name] = argv[i]
        else:
            pos.append(a)
        i += 1
    return opts, pos
''', '''
def parse_args(argv, bools=()):
    opts, pos, i = {}, [], 0
    while i < len(argv):
        a = argv[i]
        if a == "--": pos += argv[i + 1:]; break
        if a.startswith("--"):
            name, eq, val = a[2:].partition("=")
            if eq: opts[name] = val
            elif name in bools: opts[name] = True
            else:
                i += 1
                if i >= len(argv): raise ValueError("missing value for " + name)
                opts[name] = argv[i]
        elif a.startswith("-") and len(a) > 1:
            for c in a[1:]: opts[c] = True
        else: pos.append(a)
        i += 1
    return opts, pos
''', '''
assert parse_args(["a", "--out", "f", "--fast", "b"], ["fast"]) == ({"out": "f", "fast": True}, ["a", "b"])
assert parse_args(["--out=x=y", "-vx", "-", "--", "--out", "-q"]) == ({"out": "x=y", "v": True, "x": True}, ["-", "--out", "-q"])
assert parse_args(["--e="]) == ({"e": ""}, []) and parse_args([]) == ({}, [])
assert parse_args(["-q", "z"]) == ({"q": True}, ["z"])
try: parse_args(["--out"]); assert False
except ValueError: pass
''')
Ext("vm_jumps", "Add the instructions ('jmp', target), ('jz', target), which pops a value and jumps if it is zero, ('load', name), which pushes a variable (0 if unset), ('store', name), which pops into a variable, and ('sub',), which pops b then a and pushes a - b. Targets are instruction indexes, and a target equal to the program length ends the program. Raise RuntimeError after 10000 executed instructions.",
'''
def run(program):
    stack = []
    for ins in program:
        op = ins[0]
        if op == "push":
            stack.append(ins[1])
        elif op == "add":
            b, a = stack.pop(), stack.pop()
            stack.append(a + b)
        elif op == "mul":
            b, a = stack.pop(), stack.pop()
            stack.append(a * b)
    return stack
''', '''
def run(program):
    stack, var, pc, n = [], {}, 0, 0
    while pc < len(program):
        n += 1
        if n > 10000: raise RuntimeError("step limit")
        ins = program[pc]; op = ins[0]; pc += 1
        if op == "push": stack.append(ins[1])
        elif op in ("add", "mul", "sub"):
            b, a = stack.pop(), stack.pop()
            stack.append(a + b if op == "add" else a * b if op == "mul" else a - b)
        elif op == "jmp": pc = ins[1]
        elif op == "jz":
            if stack.pop() == 0: pc = ins[1]
        elif op == "load": stack.append(var.get(ins[1], 0))
        elif op == "store": var[ins[1]] = stack.pop()
    return stack
''', '''
assert run([("push", 2), ("push", 3), ("add",), ("push", 4), ("mul",)]) == [20]
assert run([("push", 1), ("jz", 3), ("push", 7), ("push", 8)]) == [7, 8] and run([("push", 0), ("jz", 3), ("push", 7), ("push", 8)]) == [8]
f = [("push", 5), ("store", "n"), ("push", 1), ("store", "r"), ("load", "n"), ("jz", 15), ("load", "r"), ("load", "n"), ("mul",), ("store", "r"),
     ("load", "n"), ("push", 1), ("sub",), ("store", "n"), ("jmp", 4), ("load", "r")]
assert run(f) == [120] and run([("load", "q")]) == [0] and run([("jmp", 2), ("push", 1)]) == []
try: run([("jmp", 0)]); assert False
except RuntimeError: pass
assert run([]) == []
''')
Ext("query_builder", "Add where(field, op, value), callable repeatedly with conditions joined by AND, allowing ops = != < > <= >= and 'in' (value is a list), with any other op raising ValueError; order_by(field, desc=False), where repeated calls add fields; and limit(n). build() must now return (sql, params) with '?' placeholders and never put values in the SQL. An 'in' with an empty list becomes the condition 0 = 1. Clause order is WHERE, ORDER BY, LIMIT, and the limit is also a parameter. Example: ('SELECT a FROM t WHERE x IN (?, ?) AND y > ? ORDER BY a DESC, b LIMIT ?', [1, 2, 3, 10]). This change to build()'s return value is intended.",
'''
class Query:
    def __init__(self, table):
        self.table, self.cols = table, ["*"]
    def select(self, *cols):
        self.cols = list(cols)
        return self
    def build(self):
        return f"SELECT {', '.join(self.cols)} FROM {self.table}"
''', '''
class Query:
    def __init__(self, table):
        self.table, self.cols, self.w, self.p, self.o, self.l = table, ["*"], [], [], [], None
    def select(self, *cols):
        self.cols = list(cols); return self
    def where(self, f, op, v):
        if op == "in":
            v = list(v)
            self.w.append(f"{f} IN ({', '.join('?' * len(v))})" if v else "0 = 1"); self.p += v
        elif op in ("=", "!=", "<", ">", "<=", ">="): self.w.append(f"{f} {op} ?"); self.p.append(v)
        else: raise ValueError(op)
        return self
    def order_by(self, f, desc=False): self.o.append(f + (" DESC" if desc else "")); return self
    def limit(self, n): self.l = n; return self
    def build(self):
        s, p = f"SELECT {', '.join(self.cols)} FROM {self.table}", list(self.p)
        if self.w: s += " WHERE " + " AND ".join(self.w)
        if self.o: s += " ORDER BY " + ", ".join(self.o)
        if self.l is not None: s += " LIMIT ?"; p.append(self.l)
        return s, p
''', '''
assert Query("t").build() == ("SELECT * FROM t", [])
q = Query("t").select("a").limit(10).order_by("a", desc=True).order_by("b").where("x", "in", [1, 2]).where("y", ">", 3)
e = ("SELECT a FROM t WHERE x IN (?, ?) AND y > ? ORDER BY a DESC, b LIMIT ?", [1, 2, 3, 10])
assert q.build() == e and q.build() == e
for op in ("=", "!=", "<", ">", "<=", ">="): assert Query("t").where("x", op, 1).build() == (f"SELECT * FROM t WHERE x {op} ?", [1])
assert Query("t").where("x", "in", []).limit(0).build() == ("SELECT * FROM t WHERE 0 = 1 LIMIT ?", [0])
try: Query("t").where("x", "; DROP", 1); assert False
except ValueError: pass
''')
Ext("lazy_pipeline", "Add map(fn), take(n) and chunk(n) (lists of up to n items; the last may be shorter), all lazy and chainable like filter. The source may be infinite, and take(n) must not pull more than n items from it. A Stream over a list can be iterated more than once.",
'''
class Stream:
    def __init__(self, source):
        self.source = source
    def __iter__(self):
        return iter(self.source)
    def filter(self, fn):
        outer = self
        class Filtered(Stream):
            def __iter__(self):
                return (x for x in outer if fn(x))
        return Filtered(None)
''', '''
class Stream:
    def __init__(self, source): self.source = source
    def __iter__(self): return iter(self.source)
    def _d(self, gen):
        class Derived(Stream):
            def __iter__(self): return gen()
        return Derived(None)
    def filter(self, fn): return self._d(lambda: (x for x in self if fn(x)))
    def map(self, fn): return self._d(lambda: (fn(x) for x in self))
    def take(self, n):
        def g():
            if n <= 0: return
            for i, x in enumerate(self, 1):
                yield x
                if i >= n: return
        return self._d(g)
    def chunk(self, n):
        def g():
            b = []
            for x in self:
                b.append(x)
                if len(b) == n: yield b; b = []
            if b: yield b
        return self._d(g)
''', '''
from itertools import count
s = Stream([1, 2, 3, 4, 5]).filter(lambda x: x != 2).map(lambda x: x * 10).chunk(3)
assert list(s) == [[10, 30, 40], [50]] and list(s) == [[10, 30, 40], [50]]
seen = []
def src():
    for i in count(): seen.append(i); yield i
assert list(Stream(src()).take(3)) == [0, 1, 2] and seen == [0, 1, 2]
assert list(Stream(count()).map(lambda x: x * x).filter(lambda x: x % 2).take(3)) == [1, 9, 25]
assert list(Stream([1, 2]).take(5)) == [1, 2] and list(Stream([1, 2]).take(0)) == [] and list(Stream([]).chunk(2)) == []
assert list(Stream([1, 2]).take(1)) == [1]
''')

# ---------------------------------------------------------------- invented rules (10): nothing here can be memorized
I = "invented_rules"
T(I, "zorb_api", "You are given an object `z` with this invented API, and nothing else:\n- z.open(name) returns an integer handle, or -1 if there is no such box.\n- z.pull(handle) returns the next (tag, amount) tuple, or None when the box is empty.\n- z.seal(handle) must be called exactly once for each handle opened successfully, even if pull raises.\n- z.pull may raise z.Jam. The item is not lost: call z.unjam(handle), then pull again.\nWrite tally(z, names): return a dict of the total amount per tag over all named boxes, skipping boxes that do not exist.",
'''
def tally(z, names):
    out = {}
    for n in names:
        h = z.open(n)
        if h == -1: continue
        try:
            while True:
                try: x = z.pull(h)
                except z.Jam: z.unjam(h); continue
                if x is None: break
                out[x[0]] = out.get(x[0], 0) + x[1]
        finally: z.seal(h)
    return out
''', '''
class Z:
    class Jam(Exception): pass
    def __init__(s, boxes, boom=False): s.b, s.h, s.sealed, s.jam, s.boom = boxes, [], [], {}, boom
    def open(s, n):
        if n not in s.b: return -1
        s.h.append(list(s.b[n])); return len(s.h) - 1
    def pull(s, h):
        assert h not in s.sealed
        if s.boom: raise OSError
        if not s.h[h]: return None
        if s.h[h][0] == "jam":
            s.jam[h] = 1; raise s.Jam
        return s.h[h].pop(0)
    def unjam(s, h): assert s.jam.pop(h); s.h[h].pop(0)
    def seal(s, h): assert h not in s.sealed; s.sealed.append(h)
z = Z({"p": [("a", 1), "jam", ("b", 2), ("a", 3)], "q": ["jam", "jam", ("b", 5)], "e": []})
assert tally(z, ["p", "nope", "q", "e"]) == {"a": 4, "b": 7} and sorted(z.sealed) == [0, 1, 2]
z = Z({"p": []}, boom=True)
try: tally(z, ["p"])
except OSError: pass
assert z.sealed == [0]
''')
T(I, "flim_language", "Write run(src) for the invented language Flim, returning the list of printed integers. One instruction per line; blank lines are ignored. There is one accumulator, starting at 0, and named integer cells, starting at 0.\n- `grab N` sets the accumulator to N; `grab @c` sets it to cell c.\n- `stow c` copies the accumulator to cell c.\n- `glue X` adds X (a number or @cell); `peel X` subtracts X.\n- `yell` prints the accumulator.\n- `loop N` ... `pool` repeats the lines between N times (a number or @cell, read once on entry; zero or negative means skip). Loops nest.",
'''
def run(src):
    L = [l.split() for l in src.splitlines() if l.strip()]
    acc, cell, out = 0, {}, []
    def val(x): return cell.get(x[1:], 0) if x[0] == "@" else int(x)
    def end(i):
        d = 1
        while d:
            i += 1; d += (L[i][0] == "loop") - (L[i][0] == "pool")
        return i
    def go(i, j):
        nonlocal acc
        while i < j:
            op, *a = L[i]
            if op == "grab": acc = val(a[0])
            elif op == "stow": cell[a[0]] = acc
            elif op == "glue": acc += val(a[0])
            elif op == "peel": acc -= val(a[0])
            elif op == "yell": out.append(acc)
            elif op == "loop":
                e = end(i)
                for _ in range(val(a[0])): go(i + 1, e)
                i = e
            i += 1
    go(0, len(L)); return out
''', '''
assert run("grab 5\\nyell\\nglue 3\\n\\npeel 10\\nyell") == [5, -2]
assert run("grab 1\\nstow a\\nloop 4\\ngrab @a\\nglue @a\\nstow a\\nyell\\npool") == [2, 4, 8, 16]
assert run("loop 2\\nloop 3\\nglue 1\\npool\\nyell\\npool\\nyell") == [3, 6, 6]
assert run("loop 0\\nloop 2\\nyell\\npool\\npool\\nyell") == [0]
assert run("grab 2\\nstow n\\nloop @n\\ngrab 9\\nstow n\\nyell\\npool\\ngrab -1\\nstow n\\nloop @n\\nyell\\npool") == [9, 9]
assert run("") == []
''')
T(I, "krell_calendar", "The invented Krell calendar has 7 months of 40 days, then a month 8 with 5 days, or 6 days in a long year. A year is long if it is divisible by 6, unless it is divisible by 30, but years divisible by 210 are long again. Dates are written 'Y.M.D' with no zero padding, from 1.1.1. Write add_days(date, n), where n may be negative, returning the new date. Results never go before 1.1.1, and |n| is at most 200000.",
'''
def _len(y): return 286 if y % 6 == 0 and (y % 30 != 0 or y % 210 == 0) else 285
def add_days(date, n):
    y, m, d = map(int, date.split("."))
    k = (m - 1) * 40 + d - 1 + n
    while k < 0: y -= 1; k += _len(y)
    while k >= _len(y): k -= _len(y); y += 1
    return f"{y}.{k // 40 + 1}.{k % 40 + 1}"
''', '''
for d, n, r in [("1.1.1", 0, "1.1.1"), ("1.1.40", 1, "1.2.1"), ("1.8.5", 1, "2.1.1"), ("6.8.5", 1, "6.8.6"), ("6.8.6", 1, "7.1.1"), ("30.8.5", 1, "31.1.1"),
                ("210.8.5", 1, "210.8.6"), ("2.1.1", -1, "1.8.5"), ("7.1.1", -1, "6.8.6"), ("5.3.7", 285, "6.3.7"), ("6.3.7", 285, "7.3.6")]:
    assert add_days(d, n) == r, (d, n, add_days(d, n))
assert add_days(add_days("3.4.5", 150000), -150000) == "3.4.5"
''')
T(I, "glyph_numbers", "In an invented numeral system, a=1, b=4, c=16, d=64, e=256. A numeral is a string of glyphs. Reading left to right, each glyph's value is added, but a glyph directly followed by a strictly larger glyph is subtracted instead. A glyph followed by an apostrophe (at most one) counts triple (the comparison uses the untripled values). Write value(s), and write smallest(n), which returns the shortest numeral for n (1 <= n <= 60), taking the alphabetically first by Python string order among the shortest. The apostrophe counts toward length.",
'''
V = {"a": 1, "b": 4, "c": 16, "d": 64, "e": 256}
def value(s):
    g = []
    for c in s:
        if c == "'": g[-1][1] = 3
        else: g.append([V[c], 1])
    return sum((-1 if i + 1 < len(g) and g[i + 1][0] > v else 1) * v * k for i, (v, k) in enumerate(g))
def smallest(n):
    from itertools import product
    L = 1
    while True:
        for t in product("'abcde", repeat=L):
            s = "".join(t)
            if s[0] != "'" and "''" not in s and value(s) == n: return s
        L += 1
''', '''
for s, v in [("a", 1), ("ab", 3), ("ba", 5), ("a'", 3), ("a'b", 1), ("aab", 4), ("cb'a", 29), ("ce", 240), ("abc", 11), ("d'e", 64), ("", 0)]:
    assert value(s) == v, (s, value(s))
def brute(n):
    from itertools import product
    for L in range(1, 6):
        for t in product("'abcde", repeat=L):
            s = "".join(t)
            if s[0] != "'" and "''" not in s and value(s) == n: return s
for n in (1, 2, 3, 7, 12, 15, 20, 31, 48, 52, 60): assert smallest(n) == brute(n), n
''')
T(I, "tarn_game", "The invented game Tarn is played on a row of piles. A move picks one pile and removes 1, 2 or 4 stones from it. A player who cannot move loses. Write winner(piles), returning True if the player to move wins with perfect play. There can be 1000 piles of up to 10**9 stones.",
'''
def winner(piles):
    x = 0
    for p in piles: x ^= p % 3
    return x != 0
''', '''
from functools import lru_cache
@lru_cache(None)
def w(t): return any(not w(tuple(sorted(t[:i] + (p - k,) + t[i+1:]))) for i, p in enumerate(t) for k in (1, 2, 4) if p >= k)
for a in range(8):
    for b in range(a, 8):
        for c in range(b, 8): assert bool(winner([a, b, c])) == w((a, b, c)), (a, b, c)
assert not winner([]) and winner([10**9] * 999) and not winner([10**9] * 1000)
''')
T(I, "packet_format", "Write pack(fields) and unpack(data) for an invented binary format. fields is a list of (tag, value) with tag 0..63 and value an int or bytes. Each field starts with one byte: tag * 4 + kind.\n- kind 0: a non-negative int below 256, then 1 byte.\n- kind 1: any other int: 1 length byte n, then n bytes, little-endian two's complement, using the fewest bytes.\n- kind 2: bytes: a 2-byte big-endian length, then the data.\nAfter all fields comes one checksum byte: the XOR of all earlier bytes (0 if none). unpack returns the list of fields and raises ValueError if the checksum is wrong or the data is truncated or empty.",
'''
def pack(fields):
    o = bytearray()
    for t, v in fields:
        if isinstance(v, int):
            if 0 <= v < 256: o += bytes([t * 4, v])
            else:
                n = ((v if v >= 0 else ~v).bit_length() + 8) // 8
                o += bytes([t * 4 + 1, n]) + v.to_bytes(n, "little", signed=True)
        else: o += bytes([t * 4 + 2]) + len(v).to_bytes(2, "big") + v
    x = 0
    for b in o: x ^= b
    return bytes(o) + bytes([x])
def unpack(data):
    x = 0
    for b in data: x ^= b
    if not data or x: raise ValueError("checksum")
    d, i, out = data[:-1], 0, []
    def take(n):
        nonlocal i
        if i + n > len(d): raise ValueError("truncated")
        i += n; return d[i - n:i]
    while i < len(d):
        h = take(1)[0]; t, k = h >> 2, h & 3
        if k == 0: v = take(1)[0]
        elif k == 1: v = int.from_bytes(take(take(1)[0]), "little", signed=True)
        elif k == 2: v = bytes(take(int.from_bytes(take(2), "big")))
        else: raise ValueError("kind")
        out.append((t, v))
    return out
''', '''
assert pack([]) == b"\\0" and pack([(1, 5)]) == bytes([4, 5, 1])
assert pack([(2, 256)]) == bytes([9, 2, 0, 1, 10]) and pack([(0, -1)]) == bytes([1, 1, 255, 255])
assert pack([(63, b"hi")]) == bytes([254, 0, 2, 104, 105, 254 ^ 2 ^ 104 ^ 105])
f = [(1, 0), (2, 255), (3, 32767), (4, 32768), (5, -128), (6, -129), (7, 10**20), (8, b""), (9, b"x" * 300)]
assert unpack(pack(f)) == f and len(pack([(5, -128)])) == 4 and len(pack([(4, 32768)])) == 6
def bad(d):
    try: unpack(d)
    except ValueError: return True
assert bad(b"") and bad(bytes([4, 5, 2])) and bad(bytes([4, 4])) and bad(bytes([10, 0, 9, 1, 10 ^ 9 ^ 1]))
''')
T(I, "door_rules", "A building's door opens by these invented rules, checked in order; the first that applies decides.\n1. If the alarm is on, only role 'warden' may enter.\n2. A person listed in `banned` may not enter.\n3. Role 'courier' may enter only through door 'dock', from hour 6 up to but not including 14.\n4. Between hour 22 and 5 inclusive (across midnight), entry needs level 3 or more, except that a person with an escort needs only level 1 or more.\n5. Otherwise level must be at least the door's level in `doors`; an unknown door never opens.\nWrite may_enter(person, door, hour, state). person has 'name', 'role', 'level' and optionally 'escort' (bool). state has 'alarm' (bool), 'banned' (list) and 'doors' (dict of door to level). Return (allowed, rule_number).",
'''
def may_enter(p, door, hour, s):
    if s["alarm"]: return (p["role"] == "warden", 1)
    if p["name"] in s["banned"]: return (False, 2)
    if p["role"] == "courier": return (door == "dock" and 6 <= hour < 14, 3)
    if hour >= 22 or hour <= 5: return (p["level"] >= (1 if p.get("escort") else 3), 4)
    return (door in s["doors"] and p["level"] >= s["doors"][door], 5)
''', '''
S = lambda al=False: {"alarm": al, "banned": ["Bo"], "doors": {"lab": 2, "dock": 0}}
P = lambda n="Al", r="staff", l=2, **k: dict(name=n, role=r, level=l, **k)
C = [(P(r="warden", n="Bo", l=0), "x", 3, 1, (True, 1)), (P(l=9), "lab", 12, 1, (False, 1)), (P(n="Bo", l=9), "lab", 12, 0, (False, 2)),
 (P(r="courier"), "dock", 6, 0, (True, 3)), (P(r="courier"), "dock", 14, 0, (False, 3)), (P(r="courier"), "dock", 5, 0, (False, 3)), (P(r="courier", l=5), "lab", 9, 0, (False, 3)),
 (P(), "lab", 22, 0, (False, 4)), (P(l=3), "lab", 0, 0, (True, 4)), (P(l=1, escort=True), "lab", 5, 0, (True, 4)), (P(l=0, escort=True), "lab", 23, 0, (False, 4)), (P(l=2, escort=False), "lab", 5, 0, (False, 4)),
 (P(), "lab", 6, 0, (True, 5)), (P(l=1), "lab", 21, 0, (False, 5)), (P(l=9), "roof", 12, 0, (False, 5)), (P(l=0), "dock", 12, 0, (True, 5))]
for p, d, h, a, e in C: assert tuple(may_enter(p, d, h, S(bool(a)))) == e, (p, d, h, a)
''')
T(I, "mox_scoring", "In the invented card game Mox a card is a colour letter (R, G, B) followed by a number 1-9, such as 'R7'. A hand is a list of distinct cards. Score a hand as the sum of:\n- each card's number;\n- for each colour with 3 or more cards, 10 points plus 2 for each card of that colour beyond the third;\n- for each number held in all three colours, 3 times that number;\n- the longest run of consecutive numbers (any colours, repeats count once) if it has length 4 or more: the square of its length.\nFinally, if the hand has no blue cards, double the total. Write score(hand).",
'''
def score(hand):
    t = sum(int(c[1]) for c in hand)
    cols = {}
    for c in hand: cols[c[0]] = cols.get(c[0], 0) + 1
    t += sum(10 + 2 * (n - 3) for n in cols.values() if n >= 3)
    nums = [int(c[1]) for c in hand]
    t += sum(3 * n for n in set(nums) if nums.count(n) == 3)
    best = run = 0
    for n in range(1, 10):
        run = run + 1 if n in nums else 0; best = max(best, run)
    if best >= 4: t += best * best
    return t * 2 if "B" not in cols else t
''', '''
for h, v in [([], 0), (["R1"], 2), (["B1"], 1), (["R7", "G7", "B7"], 42), (["B1", "B5", "B9"], 25), (["B1", "B5", "B9", "B3"], 30),
             (["R1", "G2", "B3", "R4"], 26), (["R1", "G2", "B3"], 6), (["R1", "R2", "R3", "R4"], 76), (["R1", "G1", "B2", "R3", "G4", "B5"], 41),
             (["R6", "R7", "R8", "R9", "R1", "R2"], 130)]:
    assert score(h) == v, (h, score(h), v)
''')
T(I, "quill_cipher", "The invented Quill cipher works on lowercase letters a-z (a=0 ... z=25) and leaves other characters unchanged. It keeps a state k, starting from the given key (0-25). For each letter p: the output is c = (p + k) mod 26, then k becomes (k + c + 1) mod 26. After every space character, k is reset to the original key. Write enc(text, key) and dec(text, key).",
'''
def _go(text, key, dec):
    k, out = key, ""
    for ch in text:
        if "a" <= ch <= "z":
            v = ord(ch) - 97
            r = (v - k) % 26 if dec else (v + k) % 26
            k = (k + (v if dec else r) + 1) % 26
            out += chr(r + 97)
        else:
            out += ch
            if ch == " ": k = key
    return out
def enc(text, key): return _go(text, key, False)
def dec(text, key): return _go(text, key, True)
''', '''
assert enc("aaa", 0) == "abd" and enc("aa aa", 3) == "dh dh" and enc("a-a", 1) == "b-d" and enc("", 5) == ""
assert enc("zz", 1) == "ab" and dec("ab", 1) == "zz"
for k in (0, 7, 25):
    s = "the quick, brown fox!\\njumps over 13 lazy dogs"; assert dec(enc(s, k), k) == s and enc(s, k) != s
''')
T(I, "belt_factory", "Simulate an invented conveyor belt. The belt has n slots, 0..n-1, all empty at first. Each tick, in this exact order: (1) an item in slot n-1 leaves and is added to the output; (2) every other item moves one slot right; (3) if this tick has an incoming item, it goes in slot 0; (4) each machine acts on its slot, in ascending slot order. Machines are given as {slot: kind}: 'double' doubles the number, 'drop_odd' removes the item if it is odd, and 'hold' adds the item to its private store and empties the slot, until it has stored 2 items, when it immediately places their sum in its slot and clears the store. Write simulate(n, machines, incoming, ticks): incoming is a list whose item i arrives on tick i (None means nothing, and nothing arrives after the list ends). Return (output, belt) after the given ticks, with None for empty slots.",
'''
def simulate(n, machines, incoming, ticks):
    belt, out, store = [None] * n, [], {s: [] for s in machines}
    for t in range(ticks):
        if belt[-1] is not None: out.append(belt[-1])
        belt = [incoming[t] if t < len(incoming) else None] + belt[:-1]
        for s in sorted(machines):
            v, k = belt[s], machines[s]
            if v is None: continue
            if k == "double": belt[s] = v * 2
            elif k == "drop_odd": belt[s] = None if v % 2 else v
            else:
                store[s].append(v); belt[s] = None
                if len(store[s]) == 2: belt[s] = sum(store[s]); store[s] = []
    return out, belt
''', '''
def S(*a): o, b = simulate(*a); return list(o), list(b)
assert S(3, {}, [1, 2], 2) == ([], [2, 1, None]) and S(3, {}, [1, 2], 5) == ([1, 2], [None] * 3)
assert S(2, {0: "double"}, [1, None, 3], 4) == ([2], [None, 6])
assert S(2, {1: "drop_odd"}, [1, 2, 3, 4], 6) == ([2, 4], [None, None])
assert S(2, {0: "hold"}, [1, 2, 3, 4, 5], 5) == ([3], [None, 7]) and S(3, {1: "hold", 2: "double"}, [1, 2, 3, 4], 7) == ([6, 14], [None] * 3)
assert S(1, {0: "double"}, [5], 1) == ([], [10]) and S(1, {}, [5, 0], 3) == ([5, 0], [None])
''')
