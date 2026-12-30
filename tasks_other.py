# SPDX-License-Identifier: LicenseRef-rhY-1.0 OR GPL-3.0-or-later
"""Trace, SQL, Bash, JavaScript and C tasks.
trace: the expected answer is computed by running the shown code.
sql:   tests = list of (setup SQL, expected rows). bash: tests = list of (files, args, stdin, expected stdout).
js:    tests = assertions run after the solution. c: tests = a main() compiled with the solution."""
TASKS = []
def T(cat, name, lang, prompt, ref, tests, given=None):
    TASKS.append(dict(cat=cat, name=name, lang=lang, prompt=prompt, ref=ref.strip(), tests=tests.strip() if isinstance(tests, str) else tests, given=given.strip() if given else None))

# ---------------------------------------------------------------- code tracing (8)
def Tr(name, code): T("trace", name, "trace", "Work out exactly what this Python 3 program prints.", "", "", given=code)
Tr("aliasing", '''
a = [1, 2]
b = a
c = a[:]
b.append(3)
c.append(4)
a = a + [5]
b[0] = 9
d = [c] * 2
d[0].append(6)
print(a, b, c, len(d[1]))
''')
Tr("closure_state", '''
def make(n):
    log = []
    def f(x):
        nonlocal n
        n = n * 2 - x
        log.append(n)
        return log
    return f
f, g = make(3), make(1)
f(1); g(0); f(4)
r = g(5)
r.append(100)
print(f(0), g(1), r is g(0), len(r))
''')
Tr("generator_order", '''
out = []
def gen(n):
    for i in range(n):
        out.append(f"y{i}")
        got = yield i * i
        if got:
            out.append(f"g{got}")
    out.append("end")
g = gen(3)
a = next(g)
b = g.send(7)
c = next(g)
d = next(g, "none")
print(a, b, c, d, "".join(out))
''')
Tr("exception_flow", '''
log = []
def f(x):
    try:
        log.append("t")
        if x == 0:
            return "zero"
        y = 6 // (x - 1)
    except ZeroDivisionError:
        log.append("e")
        return "div"
    else:
        log.append("l")
        x = y
    finally:
        log.append("f")
    log.append("a")
    return x
print(f(0), f(1), f(4), "".join(log))
''')
Tr("class_lookup", '''
class A:
    n = 1
    def who(self):
        return "A" + self.tag()
    def tag(self):
        return str(self.n)
class B(A):
    def who(self):
        return "B" + super().who()
class C(A):
    n = 5
    def tag(self):
        return "c" + super().tag()
class D(B, C):
    pass
d, b = D(), B()
A.n = 2
b.n += 10
print(d.who(), b.who(), B.n, C().who())
''')
Tr("nested_loops", '''
t = 0
seq = []
for i in range(2, 9):
    for j in range(2, i):
        if i % j == 0:
            seq.append(j)
            break
        if j * 2 > i:
            t += j
            continue
    else:
        t += i
        seq.append(-i)
print(t, seq)
''')
Tr("bit_mixing", '''
x = 0b1011
s = []
for k in range(5):
    x ^= (x << 1) & 0xFF
    if x & 4:
        x >>= 2
    else:
        x |= 1 << k
    s.append(x)
print(s, sum(v & -v for v in s if v))
''')
Tr("recursion_strings", '''
def f(s, d=0):
    if len(s) < 2:
        return s.upper() if d % 2 else s
    m = len(s) // 2
    l, r = f(s[:m], d + 1), f(s[m:], d + 1)
    return r + l if d % 2 == 0 else l + str(d) + r
print(f("abcdefg"))
''')

# ---------------------------------------------------------------- SQL (7), SQLite
def Sql(name, prompt, ref, tests): T("sql", name, "sql", prompt + " Write one SQLite SELECT statement (WITH is allowed).", ref, tests)
Sql("never_ordered", "Tables: customers(id, name) and orders(id, customer_id, status). Return the names of customers with no order whose status is 'paid', alphabetically. orders.customer_id can be NULL.",
"SELECT name FROM customers c WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.id AND o.status = 'paid') ORDER BY name",
[("CREATE TABLE customers(id,name);CREATE TABLE orders(id,customer_id,status);INSERT INTO customers VALUES(1,'Zed'),(2,'Amy'),(3,'Bob'),(4,'Cat');INSERT INTO orders VALUES(1,1,'open'),(2,2,'paid'),(3,2,'open'),(4,NULL,'paid'),(5,4,'open'),(6,4,'open');", [["Bob"], ["Cat"], ["Zed"]])])
Sql("top_per_group", "Table: sales(id, region, rep, amount), where a rep can have several rows. For each region return region, rep, total for the rep or reps with the highest total amount, keeping all ties. Order by region, then rep.",
"WITH t AS (SELECT region, rep, SUM(amount) s FROM sales GROUP BY region, rep) SELECT region, rep, s FROM t WHERE s = (SELECT MAX(s) FROM t u WHERE u.region = t.region) ORDER BY region, rep",
[("CREATE TABLE sales(id,region,rep,amount);INSERT INTO sales VALUES(1,'N','a',5),(2,'N','a',5),(3,'N','b',9),(4,'N','c',10),(5,'S','a',1),(6,'S','b',-3);", [["N", "a", 10], ["N", "c", 10], ["S", "a", 1]])])
Sql("running_balance", "Table: tx(id, account, day, amount). Several rows can share an account and day. Return account, day, balance with one row per account and day, where balance is the sum of all that account's amounts up to and including that day. Order by account, day.",
"SELECT account, day, SUM(SUM(amount)) OVER (PARTITION BY account ORDER BY day) FROM tx GROUP BY account, day ORDER BY account, day",
[("CREATE TABLE tx(id,account,day,amount);INSERT INTO tx VALUES(1,'x','2024-01-02',5),(2,'x','2024-01-01',10),(3,'x','2024-01-02',-3),(4,'y','2024-01-02',7),(5,'x','2024-01-05',1);", [["x", "2024-01-01", 10], ["x", "2024-01-02", 12], ["x", "2024-01-05", 13], ["y", "2024-01-02", 7]])])
Sql("org_chart", "Table: emp(id, name, boss_id), with boss_id NULL at the top. Return name, depth for everyone below the employee named 'Kim' at any depth, where Kim's direct reports have depth 1. Order by depth, then name.",
"WITH RECURSIVE r(id, name, d) AS (SELECT id, name, 0 FROM emp WHERE name = 'Kim' UNION ALL SELECT e.id, e.name, d + 1 FROM emp e JOIN r ON e.boss_id = r.id) SELECT name, d FROM r WHERE d > 0 ORDER BY d, name",
[("CREATE TABLE emp(id,name,boss_id);INSERT INTO emp VALUES(1,'Top',NULL),(2,'Kim',1),(3,'Al',2),(4,'Bo',2),(5,'Cy',4),(6,'Di',5),(7,'Ed',1),(8,'Fa',7),(9,'Aa',4);", [["Al", 1], ["Bo", 1], ["Aa", 2], ["Cy", 2], ["Di", 3]])])
Sql("streaks", "Table: visits(user, day), where day is an integer and rows can be duplicated. Return user, streak, the length of each user's longest run of consecutive days. Order by streak descending, then user.",
"WITH d AS (SELECT DISTINCT user, day FROM visits), g AS (SELECT user, day - ROW_NUMBER() OVER (PARTITION BY user ORDER BY day) k FROM d), c AS (SELECT user, COUNT(*) n FROM g GROUP BY user, k) SELECT user, MAX(n) FROM c GROUP BY user ORDER BY 2 DESC, 1",
[("CREATE TABLE visits(user,day);INSERT INTO visits VALUES('a',1),('a',2),('a',2),('a',3),('a',7),('b',5),('c',9),('c',10),('c',11),('c',1),('d',4),('d',6),('d',8);", [["a", 3], ["c", 3], ["b", 1], ["d", 1]])])
Sql("pivot_with_gaps", "Tables: products(id, name) and sold(product_id, quarter, qty), with quarter 1 to 4. Return name, q1, q2, q3, q4, total for every product, including unsold ones, with 0 rather than NULL. Order by total descending, then name.",
"SELECT p.name, " + ", ".join(f"COALESCE(SUM(CASE WHEN quarter = {q} THEN qty END), 0)" for q in (1, 2, 3, 4)) + ", COALESCE(SUM(qty), 0) t FROM products p LEFT JOIN sold s ON s.product_id = p.id GROUP BY p.id, p.name ORDER BY t DESC, p.name",
[("CREATE TABLE products(id,name);CREATE TABLE sold(product_id,quarter,qty);INSERT INTO products VALUES(1,'pen'),(2,'cup'),(3,'hat'),(4,'pen');INSERT INTO sold VALUES(1,1,2),(1,1,3),(1,4,1),(2,2,6),(4,3,1);", [["cup", 0, 6, 0, 0, 6], ["pen", 5, 0, 0, 1, 6], ["pen", 0, 0, 1, 0, 1], ["hat", 0, 0, 0, 0, 0]])])
Sql("overlapping_bookings", "Table: bookings(id, room, start, end), with integer times where end is exclusive. Return a.id, b.id for every pair of bookings of the same room that overlap, with the smaller id first, each pair once. Bookings that only touch do not overlap. Order by both ids. Note that end is a keyword and needs quoting.",
'SELECT a.id, b.id FROM bookings a JOIN bookings b ON a.room = b.room AND a.id < b.id AND a.start < b."end" AND b.start < a."end" ORDER BY 1, 2',
[('CREATE TABLE bookings(id,room,start,"end");INSERT INTO bookings VALUES(1,\'A\',1,5),(2,\'A\',5,8),(3,\'A\',4,6),(4,\'B\',1,9),(5,\'B\',2,3),(6,\'A\',0,20),(7,\'B\',0,1);', [[1, 3], [1, 6], [2, 3], [2, 6], [3, 6], [4, 5]])])

# ---------------------------------------------------------------- Bash (6)
def Sh(name, prompt, ref, tests): T("bash", name, "bash", prompt + " Write a complete Bash script using only Bash and standard GNU tools (coreutils, grep, sed, awk, find).", ref, tests)
Sh("top_words", "Read text on standard input and print the N most frequent words, where N is the first argument, one per line as 'count word'. Words are runs of letters a-z, ignoring case and printed in lower case. Sort by count descending, then alphabetically.",
r"""tr 'A-Z' 'a-z' | grep -oE '[a-z]+' | LC_ALL=C sort | uniq -c | awk '{print $1, $2}' | LC_ALL=C sort -k1,1nr -k2,2 | awk -v n="$1" 'NR <= n'""",
[({}, ["2"], "The cat, the dog; THE end. cat dog2dog\n", "3 dog\n3 the\n"), ({}, ["5"], "b a\n", "1 a\n1 b\n")])
Sh("rename_spaces", "In the directory given as the first argument (not subdirectories), rename every regular file whose name contains spaces, replacing each space with an underscore. If the new name already exists, leave the file alone and print 'skip: OLDNAME' (base name only). Then print the names of everything in the directory, sorted with LC_ALL=C, one per line. No file name contains a newline.",
r"""cd -- "$1" || exit 1
export LC_ALL=C
for f in *' '*; do
  [ -f "$f" ] || continue
  n=${f// /_}
  if [ -e "$n" ]; then echo "skip: $f"; else mv -- "$f" "$n"; fi
done
ls -1""",
[({"d/a b.txt": "1", "d/-x y": "2", "d/c d": "3", "d/c_d": "4", "d/s u/k k": "5", "d/ok": "6"}, ["d"], "", "skip: c d\n-x_y\na_b.txt\nc d\nc_d\nok\ns u\n"), ({"my dir/p  q": "1"}, ["my dir"], "", "p__q\n")])
Sh("disk_by_extension", "Look at all regular files under the directory given as the first argument, at any depth. Print the total size in bytes for each extension as 'ext bytes', sorted by bytes descending, then by ext. The extension is what follows the last dot of the base name. Files with no dot, or whose only dot is the first character, count as 'none'.",
r"""find "$1" -type f -printf '%s %f\n' | awk '{s=$1; sub(/^[0-9]+ /,""); e="none"; if (match($0, /.\.[^.]*$/)) {e=substr($0, RSTART+2)} t[e]+=s} END {for (e in t) print e, t[e]}' | LC_ALL=C sort -k2,2nr -k1,1""",
[({"d/a.txt": "12345", "d/x/b.txt": "123", "d/x/y/c.tar.gz": "12345678", "d/.hidden": "1", "d/Makefile": "12", "d/my file.md": "123"}, ["d"], "", "gz 8\ntxt 8\nmd 3\nnone 3\n")])
Sh("csv_column_sum", "The first argument is a CSV file with a header row (no quoted fields) and the second is a column name. Print the sum of that column as an integer, ignoring empty cells. If the column does not exist, print 'no such column' to standard error and exit with status 2. Lines may end in CRLF and the last line may lack a newline.",
r"""awk -F, -v c="$2" '{sub(/\r$/, "")} NR==1 {for (i=1;i<=NF;i++) if ($i==c) k=i; if (!k) {print "no such column" > "/dev/stderr"; bad=1; exit 2} next} {s+=$k} END {if (!bad) printf "%d\n", s}' "$1" """,
[({"f.csv": "id,qty,price\r\n1,5,10\r\n2,,20\r\n3,-2,30"}, ["f.csv", "qty"], "", "3\n"), ({"f.csv": "id,qty,price\r\n1,5,10\r\n2,,20\r\n3,-2,30"}, ["f.csv", "price"], "", "60\n"), ({"f.csv": "id,qty\n1,5\n"}, ["f.csv", "zzz"], "", "", 2), ({"f.csv": "a,b\n"}, ["f.csv", "b"], "", "0\n")])
Sh("log_sessions", "Standard input has lines 'TIME USER ACTION', with TIME in whole seconds, increasing, and ACTION either login or logout. Print 'USER SECONDS', the total logged-in time per user, sorted by user. Ignore a login while already logged in and a logout while not logged in. Users still logged in at the end are counted up to the time on the last line. Users who never logged in are not printed.",
r"""awk '{l=$1} $3=="login" && !($2 in s) {s[$2]=$1; t[$2]+=0} $3=="logout" && ($2 in s) {t[$2]+=$1-s[$2]; delete s[$2]} END {for (u in s) t[u]+=l-s[u]; for (u in t) print u, t[u]}' | LC_ALL=C sort""",
[({}, [], "10 bob login\n15 amy login\n20 bob login\n30 bob logout\n31 cat logout\n40 bob logout\n50 bob login\n65 dan login\n", "amy 50\nbob 35\ndan 0\n")])
Sh("changed_files", "Arguments are two directories, OLD and NEW. Compare all regular files at any depth by relative path and content. Print 'A path' for files only in NEW, 'D path' for files only in OLD, and 'M path' for files in both with different content, all sorted by path using LC_ALL=C. File names may contain spaces but not newlines.",
r"""export LC_ALL=C
{ (cd "$1" && find . -type f); (cd "$2" && find . -type f); } | sed 's|^\./||' | sort -u | while IFS= read -r f; do
  if [ ! -f "$1/$f" ]; then echo "A $f"
  elif [ ! -f "$2/$f" ]; then echo "D $f"
  elif ! cmp -s "$1/$f" "$2/$f"; then echo "M $f"; fi
done""",
[({"o/same": "1", "n/same": "1", "o/x/mod f": "aa", "n/x/mod f": "ab", "o/gone": "1", "n/a new": "2", "n/z/q": ""}, ["o", "n"], "", "A a new\nD gone\nM x/mod f\nA z/q\n")])

# ---------------------------------------------------------------- JavaScript (6), Node, no packages
def Js(name, prompt, ref, tests, given=None): T("javascript", name, "javascript", prompt + " Plain JavaScript for Node, no packages, no exports needed.", ref, tests, given)
Js("async_pool", "Write async function pool(jobs, limit): jobs is an array of functions that return promises. Run at most limit at a time, starting them in order, and resolve to an array of results in job order. If a job rejects, put {error: thrownValue} in its place and carry on.",
'''
async function pool(jobs, limit) {
  const out = new Array(jobs.length); let i = 0;
  const w = async () => { while (i < jobs.length) { const k = i++; try { out[k] = await jobs[k](); } catch (e) { out[k] = { error: e }; } } };
  await Promise.all(Array.from({ length: limit }, w));
  return out;
}
''', '''
let live = 0, peak = 0; const started = [];
const job = (n, ms, bad) => () => { live++; peak = Math.max(peak, live); started.push(n); return new Promise((y, x) => setTimeout(() => { live--; bad ? x("e" + n) : y(n); }, ms)); };
const r = await pool([job(0, 40), job(1, 5), job(2, 5, true), job(3, 5), job(4, 1)], 2);
assert.deepStrictEqual(r, [0, 1, { error: "e2" }, 3, 4]); assert.strictEqual(peak, 2); assert.deepStrictEqual(started, [0, 1, 2, 3, 4]);
assert.deepStrictEqual(await pool([], 3), []); assert.deepStrictEqual(await pool([job(7, 1)], 10), [7]);
''')
Js("debounce", "Write debounce(fn, ms) returning a function that calls fn only once ms milliseconds have passed since its latest call, with the latest arguments and `this`. The returned function also has cancel(), which drops a pending call, and flush(), which runs a pending call immediately and returns its result (undefined if nothing is pending).",
'''
function debounce(fn, ms) {
  let t = null, args, self;
  const run = () => { t = null; return fn.apply(self, args); };
  function d(...a) { args = a; self = this; if (t) clearTimeout(t); t = setTimeout(run, ms); }
  d.cancel = () => { if (t) clearTimeout(t); t = null; };
  d.flush = () => { if (!t) return undefined; clearTimeout(t); return run(); };
  return d;
}
''', '''
const wait = ms => new Promise(r => setTimeout(r, ms)); const log = [];
const o = { k: 5, f: debounce(function (x) { log.push([this.k, x]); return x * 2; }, 40) };
o.f(1); o.f(2); assert.deepStrictEqual(log, []); await wait(90); assert.deepStrictEqual(log, [[5, 2]]);
o.f(3); o.f.cancel(); await wait(70); assert.strictEqual(log.length, 1); assert.strictEqual(o.f.flush(), undefined);
o.f(4); assert.strictEqual(o.f.flush(), 8); await wait(70); assert.deepStrictEqual(log, [[5, 2], [5, 4]]);
''')
Js("deep_equal", "Write deepEqual(a, b) covering primitives (NaN equals NaN), arrays, plain objects (key order is irrelevant; a missing key differs from an undefined value), Date, Map and Set (compare Map keys and Set members by identity and Map values deeply). An array never equals a plain object. Do not use Node's assert or util.",
'''
function deepEqual(a, b) {
  if (a === b || (a !== a && b !== b)) return true;
  if (typeof a !== "object" || typeof b !== "object" || !a || !b) return false;
  if (Object.getPrototypeOf(a) !== Object.getPrototypeOf(b)) return false;
  if (a instanceof Date) return deepEqual(a.getTime(), b.getTime());
  if (a instanceof Map) return a.size === b.size && [...a].every(([k, v]) => b.has(k) && deepEqual(v, b.get(k)));
  if (a instanceof Set) return a.size === b.size && [...a].every(k => b.has(k));
  const k = Object.keys(a);
  return k.length === Object.keys(b).length && (!Array.isArray(a) || a.length === b.length) && k.every(x => Object.hasOwn(b, x) && deepEqual(a[x], b[x]));
}
''', '''
const t = (a, b, r) => assert.strictEqual(deepEqual(a, b), r, JSON.stringify([a, b]));
t(1, 1, true); t(NaN, NaN, true); t(NaN, 1, false); t(1, NaN, false); t(1, "1", false); t(null, undefined, false); t(null, {}, false); t({ a: 1, b: [1, { c: 2 }] }, { b: [1, { c: 2 }], a: 1 }, true);
t({ a: undefined }, { b: undefined }, false); t({ a: undefined }, {}, false); t([], {}, false); t([1, 2], [1], false); t([1, 2], [2, 1], false);
t(new Date(5), new Date(5), true); t(new Date(5), new Date(6), false); t(new Map([[1, { a: 1 }]]), new Map([[1, { a: 1 }]]), true);
t(new Map([[1, 2]]), new Map([[1, 3]]), false); t(new Map([[1, undefined]]), new Map([[2, undefined]]), false); t(new Set([1, 2]), new Set([2, 1]), true); t(new Set([1]), new Set([2]), false);
''')
Js("group_and_total", "Write report(orders): orders is an array of {customer, items: [{sku, qty, price}], cancelled?}. Ignore cancelled orders. Return an array of {customer, orders, total, topSku}, sorted by total descending then customer ascending. total is the sum of qty * price, with prices in whole cents. topSku is the sku with the highest summed qty for that customer, ties going to the alphabetically first, or null if there are no items.",
'''
function report(orders) {
  const m = new Map();
  for (const o of orders) {
    if (o.cancelled) continue;
    if (!m.has(o.customer)) m.set(o.customer, { customer: o.customer, orders: 0, total: 0, q: new Map() });
    const r = m.get(o.customer); r.orders++;
    for (const i of o.items) { r.total += i.qty * i.price; r.q.set(i.sku, (r.q.get(i.sku) || 0) + i.qty); }
  }
  const cmp = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
  return [...m.values()].map(({ q, ...r }) => ({ ...r, topSku: [...q].sort((a, b) => b[1] - a[1] || cmp(a[0], b[0]))[0]?.[0] ?? null }))
    .sort((a, b) => b.total - a.total || cmp(a.customer, b.customer));
}
''', '''
const i = (sku, qty, price) => ({ sku, qty, price });
assert.deepStrictEqual(report([{ customer: "z", items: [i("b", 2, 50), i("a", 1, 100)] }, { customer: "z", items: [i("a", 1, 100)] }, { customer: "c", items: [i("q", 3, 100)] },
  { customer: "c", items: [i("q", 9, 999)], cancelled: true }, { customer: "n", items: [] }, { customer: "k", items: [i("a", 1, 1), i("b", 5, 1)] }, { customer: "x", items: [i("q", 1, 1)], cancelled: true }]),
  [{ customer: "c", orders: 1, total: 300, topSku: "q" }, { customer: "z", orders: 2, total: 300, topSku: "a" }, { customer: "k", orders: 1, total: 6, topSku: "b" }, { customer: "n", orders: 1, total: 0, topSku: null }]);
assert.deepStrictEqual(report([]), []);
''')
Js("fix_async_loop", "loadAll(ids, fetchOne) should fetch every id one after another, in order, and return {ok: [results in order], failed: [ids that threw]}, without stopping at a failure. The code below is buggy; return the corrected function.",
'''
async function loadAll(ids, fetchOne) {
  const ok = [], failed = [];
  for (const id of ids) { try { ok.push(await fetchOne(id)); } catch { failed.push(id); } }
  return { ok, failed };
}
''', '''
let live = 0, peak = 0;
const f = async id => { live++; peak = Math.max(peak, live); await new Promise(r => setTimeout(r, 10 - id)); live--; if (id === 2) throw new Error("x"); return id * 10; };
assert.deepStrictEqual(await loadAll([1, 2, 3], f), { ok: [10, 30], failed: [2] }); assert.strictEqual(peak, 1);
assert.deepStrictEqual(await loadAll([0], () => { throw 1; }), { ok: [], failed: [0] });
''', '''
async function loadAll(ids, fetchOne) {
  const ok = [], failed = [];
  ids.forEach(async (id) => {
    try {
      ok.push(fetchOne(id));
    } catch (e) {
      failed.push(e);
    }
  });
  return { ok, failed };
}
''')
Js("reactive_store", "Write createStore(initial) with get(), set(patch), which shallow-merges patch into a new state object, and select(fn, cb), which calls cb(newValue, oldValue) after a set only if fn(state) changed by Object.is, and returns an unsubscribe function. cb is not called at subscription. A set made inside a cb must take effect, but its notifications run only after the current round has finished. The old state object is never modified.",
'''
function createStore(initial) {
  let s = initial, busy = false, dirty = false; const subs = new Set();
  return {
    get: () => s,
    set(p) {
      s = { ...s, ...p }; dirty = true;
      if (busy) return;
      busy = true;
      try {
        while (dirty) {
          dirty = false; const snap = s;
          for (const x of [...subs]) { if (!subs.has(x)) continue; const v = x.fn(snap), o = x.v; if (!Object.is(v, o)) { x.v = v; x.cb(v, o); } }
        }
      } finally { busy = false; }
    },
    select(fn, cb) { const x = { fn, cb, v: fn(s) }; subs.add(x); return () => { subs.delete(x); }; },
  };
}
''', '''
const init = { a: 1, b: 2 }; const st = createStore(init); const log = [];
const off = st.select(s => s.a, (n, o) => log.push(["a", n, o])); st.select(s => s.b, (n, o) => log.push(["b", n, o]));
assert.deepStrictEqual(log, []); st.set({ b: 3 }); st.set({ b: 3 }); assert.deepStrictEqual(log, [["b", 3, 2]]); assert.deepStrictEqual(init, { a: 1, b: 2 });
st.set({ a: 5 }); off(); st.set({ a: 6 }); assert.deepStrictEqual(log.slice(1), [["a", 5, 1]]); assert.deepStrictEqual(st.get(), { a: 6, b: 3 });
const t = createStore({ x: 0, y: 0 }), l2 = [];
t.select(s => s.x, n => { l2.push("x" + n); if (n < 2) t.set({ x: n + 1 }); }); t.select(s => s.x, n => l2.push("z" + n));
t.set({ x: 1 }); assert.deepStrictEqual(l2, ["x1", "z1", "x2", "z2"]);
''')

# ---------------------------------------------------------------- C (6), compiled with address and undefined-behaviour checks
def C(name, prompt, ref, tests, given=None): T("c", name, "c", prompt + " Write C11 with the includes it needs and no main function. It is tested with memory and undefined-behaviour checks on.", ref, tests, given)
C("split_string", "Write char **split(const char *s, char sep, size_t *n). It returns a newly allocated array of newly allocated strings, one per field, and stores the count in *n. Empty fields are kept, so \"a,,b\" has 3 fields and \"\" has 1. Also write void free_split(char **v, size_t n).",
'''
#include <stdlib.h>
#include <string.h>
char **split(const char *s, char sep, size_t *n) {
    size_t c = 1; for (const char *p = s; *p; p++) c += *p == sep;
    char **v = malloc(c * sizeof *v);
    for (size_t i = 0; i < c; i++) {
        size_t l = 0; while (s[l] && s[l] != sep) l++;
        v[i] = malloc(l + 1); memcpy(v[i], s, l); v[i][l] = 0; s += l + 1;
    }
    *n = c; return v;
}
void free_split(char **v, size_t n) { for (size_t i = 0; i < n; i++) free(v[i]); free(v); }
''', '''
int main(void) { size_t n; char **v = split("a,,bcd,", ',', &n); CHECK(n == 4 && !strcmp(v[0], "a") && !strcmp(v[1], "") && !strcmp(v[2], "bcd") && !strcmp(v[3], "")); free_split(v, n);
v = split("", ',', &n); CHECK(n == 1 && !strcmp(v[0], "")); free_split(v, n); DONE }
''')
C("parse_int_safe", "Write int parse_int(const char *s, int *out). Accept optional leading spaces, an optional + or -, then decimal digits to the end of the string. On success store the value and return 1. For anything else, including empty input, trailing characters or a value that does not fit in int, return 0 and leave *out alone. Do not use library number parsing.",
'''
#include <limits.h>
int parse_int(const char *s, int *out) {
    while (*s == ' ') s++;
    int neg = *s == '-'; if (*s == '-' || *s == '+') s++;
    if (!*s) return 0;
    int v = 0;
    for (; *s; s++) {
        if (*s < '0' || *s > '9') return 0;
        int d = *s - '0';
        if (v < (INT_MIN + d) / 10) return 0;
        v = v * 10 - d;
    }
    if (!neg && v == INT_MIN) return 0;
    *out = neg ? v : -v; return 1;
}
''', '''
int main(void) { int x = 7;
const char *bad[] = {"", " ", "-", "+-1", "12a", "1 ", "2147483648", "-2147483649", "99999999999999999999", "- 1", "a"};
for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) CHECK(parse_int(bad[i], &x) == 0 && x == 7);
CHECK(parse_int("  42", &x) && x == 42); CHECK(parse_int("+0", &x) && x == 0); CHECK(parse_int("1239", &x) == 1 && x == 1239); CHECK(parse_int("2147483647", &x) && x == 2147483647);
CHECK(parse_int("-2147483648", &x) && x == -2147483647 - 1); CHECK(parse_int("-0012", &x) && x == -12); DONE }
''')
C("hash_map", "Write a string-to-int hash map: typedef struct Map Map; Map *map_new(void); void map_set(Map *m, const char *key, int value); int map_get(const Map *m, const char *key, int *out), returning 1 if found; int map_del(Map *m, const char *key), returning 1 if removed; size_t map_len(const Map *m); void map_free(Map *m). Copy the keys. It must stay fast with 200000 keys.",
'''
#include <stdlib.h>
#include <string.h>
typedef struct Node { struct Node *next; int v; char k[]; } Node;
typedef struct Map { Node **b; size_t cap, len; } Map;
static size_t h(const char *k) { size_t x = 5381; while (*k) x = x * 33 ^ (unsigned char)*k++; return x; }
Map *map_new(void) { Map *m = malloc(sizeof *m); m->cap = 16; m->len = 0; m->b = calloc(16, sizeof *m->b); return m; }
static Node **f(const Map *m, const char *k) { Node **p = &m->b[h(k) % m->cap]; while (*p && strcmp((*p)->k, k)) p = &(*p)->next; return p; }
void map_set(Map *m, const char *k, int v) {
    Node **p = f(m, k); if (*p) { (*p)->v = v; return; }
    size_t l = strlen(k) + 1; Node *n = malloc(sizeof *n + l); memcpy(n->k, k, l); n->v = v; n->next = NULL; *p = n;
    if (++m->len > m->cap) {
        Node **o = m->b; size_t c = m->cap; m->cap *= 2; m->b = calloc(m->cap, sizeof *m->b);
        for (size_t i = 0; i < c; i++) for (Node *q = o[i], *x; q; q = x) { x = q->next; size_t j = h(q->k) % m->cap; q->next = m->b[j]; m->b[j] = q; }
        free(o);
    }
}
int map_get(const Map *m, const char *k, int *out) { Node *n = *f(m, k); if (n) *out = n->v; return n != NULL; }
int map_del(Map *m, const char *k) { Node **p = f(m, k), *n = *p; if (!n) return 0; *p = n->next; free(n); m->len--; return 1; }
size_t map_len(const Map *m) { return m->len; }
void map_free(Map *m) { for (size_t i = 0; i < m->cap; i++) for (Node *n = m->b[i], *x; n; n = x) { x = n->next; free(n); } free(m->b); free(m); }
''', '''
int main(void) { Map *m = map_new(); int x = -1; char k[32]; CHECK(!map_get(m, "a", &x)); map_set(m, "", 5); CHECK(map_get(m, "", &x) && x == 5); CHECK(map_del(m, "") == 1 && map_del(m, "") == 0);
for (int i = 0; i < 200000; i++) { snprintf(k, sizeof k, "key%d", i); map_set(m, k, i); }
map_set(m, "key5", 55); CHECK(map_len(m) == 200000); for (int i = 0; i < 200000; i += 2) { snprintf(k, sizeof k, "key%d", i); CHECK(map_del(m, k)); }
CHECK(map_len(m) == 100000); CHECK(map_get(m, "key5", &x) && x == 55); CHECK(!map_get(m, "key6", &x)); CHECK(map_get(m, "key199999", &x) && x == 199999); map_free(m); DONE }
''')
C("fix_string_builder", "sb_add should append text to a growing buffer that is always NUL-terminated, and sb_free should release it and reset the builder for reuse. A builder starts as {0}. The code below is buggy; return the corrected code, keeping the struct and function names.",
'''
#include <stdlib.h>
#include <string.h>
typedef struct { char *buf; size_t len, cap; } SB;
void sb_add(SB *b, const char *s) {
    size_t n = strlen(s);
    if (b->len + n + 1 > b->cap) { b->cap = (b->len + n + 1) * 2; b->buf = realloc(b->buf, b->cap); }
    memcpy(b->buf + b->len, s, n + 1); b->len += n;
}
void sb_free(SB *b) { free(b->buf); b->buf = NULL; b->len = b->cap = 0; }
''', '''
int main(void) { SB b = {0}; sb_add(&b, ""); CHECK(b.buf && b.len == 0 && !strcmp(b.buf, ""));
for (int i = 0; i < 1000; i++) sb_add(&b, "abc"); CHECK(b.len == 3000 && strlen(b.buf) == 3000 && !strncmp(b.buf + 2997, "abc", 4));
sb_add(&b, "0123456789012345678901234567890123456789"); CHECK(b.len == 3040 && b.buf[3039] == '9'); sb_free(&b); sb_add(&b, "hi"); CHECK(!strcmp(b.buf, "hi") && b.len == 2); sb_free(&b); sb_free(&b); DONE }
''', '''
#include <stdlib.h>
#include <string.h>
typedef struct { char *buf; size_t len, cap; } SB;
void sb_add(SB *b, const char *s) {
    size_t n = strlen(s);
    if (b->len + n > b->cap) {
        b->cap = b->cap * 2;
        realloc(b->buf, b->cap);
    }
    strcpy(b->buf + b->len, s);
    b->len += n + 1;
}
void sb_free(SB *b) { free(b->buf); }
''')
C("bitset_ops", "Write these for a bitset held in an array of uint32_t, where bit i is bit (i % 32) of word i / 32: void set_range(uint32_t *w, size_t lo, size_t hi), setting bits lo <= i < hi; size_t count(const uint32_t *w, size_t nbits), counting set bits among the first nbits only; and long next_clear(const uint32_t *w, size_t nbits, size_t from), returning the first clear bit at or after from and below nbits, or -1. Never read words beyond those needed.",
'''
#include <stdint.h>
#include <stddef.h>
void set_range(uint32_t *w, size_t lo, size_t hi) { for (; lo < hi; lo++) w[lo / 32] |= UINT32_C(1) << (lo % 32); }
size_t count(const uint32_t *w, size_t n) { size_t c = 0; for (size_t i = 0; i < n; i++) c += w[i / 32] >> (i % 32) & 1; return c; }
long next_clear(const uint32_t *w, size_t n, size_t i) { for (; i < n; i++) if (!(w[i / 32] >> (i % 32) & 1)) return (long)i; return -1; }
''', '''
int main(void) { uint32_t *w = calloc(3, 4); set_range(w, 5, 5); CHECK(count(w, 96) == 0); set_range(w, 30, 65); CHECK(w[0] == 0xC0000000u && w[1] == 0xFFFFFFFFu && w[2] == 1u);
CHECK(count(w, 96) == 35 && count(w, 31) == 1 && count(w, 0) == 0); CHECK(next_clear(w, 96, 30) == 65 && next_clear(w, 65, 30) == -1 && next_clear(w, 96, 0) == 0 && next_clear(w, 96, 96) == -1);
set_range(w, 0, 96); CHECK(count(w, 96) == 96 && next_clear(w, 96, 0) == -1); free(w); DONE }
''')
C("arena_allocator", "Write an arena allocator: typedef struct Arena Arena; Arena *arena_new(size_t block); void *arena_alloc(Arena *a, size_t size), returning zeroed memory aligned to 16 bytes that stays valid until the arena is reset or freed, adding blocks as needed (size may exceed block); void arena_reset(Arena *a), which makes all memory reusable; size_t arena_blocks(const Arena *a), the number of blocks currently allocated from the system; and void arena_free(Arena *a). arena_new allocates no block. Repeating the same allocations after a reset must not add blocks.",
'''
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
typedef struct Blk { struct Blk *next; size_t cap, used; char *mem; } Blk;
typedef struct Arena { Blk *b; size_t block, n; } Arena;
Arena *arena_new(size_t block) { Arena *a = calloc(1, sizeof *a); a->block = block; return a; }
void *arena_alloc(Arena *a, size_t s) {
    s = (s + 15) / 16 * 16; Blk **p = &a->b;
    while (*p && (*p)->cap - (*p)->used < s) p = &(*p)->next;
    if (!*p) { Blk *b = calloc(1, sizeof *b); b->cap = s > a->block ? s : (a->block + 15) / 16 * 16; b->mem = aligned_alloc(16, b->cap ? b->cap : 16); *p = b; a->n++; }
    void *r = (*p)->mem + (*p)->used; (*p)->used += s; return memset(r, 0, s);
}
void arena_reset(Arena *a) { for (Blk *b = a->b; b; b = b->next) b->used = 0; }
size_t arena_blocks(const Arena *a) { return a->n; }
void arena_free(Arena *a) { for (Blk *b = a->b, *x; b; b = x) { x = b->next; free(b->mem); free(b); } free(a); }
''', '''
int main(void) { Arena *a = arena_new(256); CHECK(arena_blocks(a) == 0); size_t before = 0;
for (int round = 0; round < 3; round++) { char *p[60];
  for (int i = 0; i < 60; i++) { size_t s = i == 20 ? 1000 : (size_t)(i % 7) * 5 + 1; p[i] = arena_alloc(a, s); CHECK((uintptr_t)p[i] % 16 == 0); for (size_t j = 0; j < s; j++) CHECK(p[i][j] == 0); memset(p[i], i + 1, s); }
  for (int i = 0; i < 60; i++) { size_t s = i == 20 ? 1000 : (size_t)(i % 7) * 5 + 1; for (size_t j = 0; j < s; j++) CHECK(p[i][j] == i + 1); }
  if (round) CHECK(arena_blocks(a) == before); before = arena_blocks(a); CHECK(before >= 2 && before < 60); arena_reset(a); }
arena_free(a); DONE }
''')
