"""What does the server do with a request the client abandons?  Compare the tokens the server's
own throughput log says it processed during a shift run with the tokens that finished and
abandoned requests asked for."""
import re, json, datetime as dt
R = "data/H1/h100"; log = open(R + "/server.log", errors="replace").read()
rows = re.findall(r"INFO (\d\d-\d\d \d\d:\d\d:\d\d) \[loggers[^\]]*\] Engine 000: Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s", log)
ts = [(dt.datetime.strptime("2026-" + a, "%Y-%m-%d %H:%M:%S"), float(p), float(g)) for a, p, g in rows]
env = json.load(open(R + "/pilot/env.json")); start = dt.datetime.strptime(env["started"][:19], "%Y-%m-%dT%H:%M:%S")
prog = json.load(open(R + "/pilot/progress.json"))
for name in ("s2_feedback", "s2x_feedback"):
    it = [i for i in prog["items"] if i["name"] == name][0]; a = start + dt.timedelta(seconds=it["started_s"]); b = a + dt.timedelta(seconds=it.get("elapsed_s", 1600))
    seg = [x for x in ts if a <= x[0] <= b]; step = (seg[-1][0] - seg[0][0]).total_seconds() / (len(seg) - 1)
    gen = sum(x[2] for x in seg) * step; prm = sum(x[1] for x in seg) * step
    q = [json.loads(l) for l in open(R + "/pilot/shifts/%s/requests.jsonl" % name)]
    lo = lambda x: [int(v) for v in (x["tier"].split("/") if isinstance(x["tier"], str) else x["tier"])]
    ab = [x for x in q if x["abandoned"]]; fin = [x for x in q if not x["abandoned"]]
    pf, pa = sum(lo(x)[0] - lo(x)[1] for x in fin), sum(lo(x)[0] - lo(x)[1] for x in ab)
    of, oa = sum(lo(x)[1] for x in fin), sum(lo(x)[1] for x in ab)
    print("%s: abandoned %d of %d. Prompt tokens: server %.1fM, finished requests %.1fM, abandoned requests %.1fM -> at most %.0f%% of abandoned prompt work done. Output tokens: server %.2fM, finished %.2fM, abandoned %.2fM -> at most %.0f%%."
          % (name, len(ab), len(q), prm / 1e6, pf / 1e6, pa / 1e6, 100 * (prm - pf) / pa, gen / 1e6, of / 1e6, oa / 1e6, 100 * (gen - of) / oa))
