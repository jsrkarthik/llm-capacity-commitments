"""Amendment 4, N-1: pooled capacity estimates with intervals, rule scores, stall line, shifts.
usage: python3 -I pool.py <data dir> <out.json>"""
import os, sys, json, math, re, statistics as st
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from dcap.constants import GPUS, MODELS, V2_MODEL, L40S, QWEN25_7B
from dcap.v2 import tier_capacity
DATA, OUT = sys.argv[1], sys.argv[2]
LLAMA = {x.name: x for x in MODELS}[V2_MODEL]; H100 = {x.name: x for x in GPUS}["H100-SXM"]
RUNS = {"L1": ("l40s", L40S, LLAMA), "L2a": ("l40s", L40S, QWEN25_7B), "L2b": ("l40s", L40S, LLAMA), "H1": ("h100", H100, LLAMA)}
rng = np.random.default_rng(20261231)
LOGIT90 = math.log(9.0)

def fit(x, k, n):
    """Logistic fit of k/n against x = ln(rate), Newton steps with a small ridge; returns (a, b) or None."""
    a, b = 2.0, -1.0
    xc = x - x.mean()
    for _ in range(60):
        eta = np.clip(a + b * xc, -30, 30); p = 1 / (1 + np.exp(-eta)); w = n * p * (1 - p) + 1e-9
        g = np.array([np.sum(k - n * p), np.sum((k - n * p) * xc)]) - 1e-6 * np.array([a, b])
        H = np.array([[np.sum(w), np.sum(w * xc)], [np.sum(w * xc), np.sum(w * xc * xc)]]) + 1e-6 * np.eye(2)
        d = np.linalg.solve(H, g); d = np.clip(d, -5, 5); a += d[0]; b += d[1]
        if np.abs(d).max() < 1e-8: break
    if not np.isfinite([a, b]).all() or b >= -1e-3: return None
    return a, b, x.mean()
def cross(f): a, b, m = f; return math.exp(m + (LOGIT90 - a) / b)
def pooled(runs):
    v = [r for r in runs if r["valid"]]
    x = np.log([r["rate"] for r in v]); n = np.array([r["arrivals_window"] for r in v], float); k = np.round(np.array([r["attain_loose"] for r in v]) * n)
    f = fit(x, k, n)
    if f is None: return None
    c = cross(f); lo_r, hi_r = min(r["rate"] for r in v), max(r["rate"] for r in v)
    if not (lo_r / 2 <= c <= hi_r * 2): return None
    a, b, m = f; p = 1 / (1 + np.exp(-(a + b * (x - m)))); draws = []
    for _ in range(2000):
        fb = fit(x, rng.binomial(n.astype(int), p).astype(float), n)
        if fb is not None:
            cb = cross(fb)
            if lo_r / 4 <= cb <= hi_r * 4: draws.append(cb)
    if len(draws) < 1000: return dict(est=c, lo=None, hi=None, n_runs=len(v))
    return dict(est=c, lo=float(np.quantile(draws, 0.05)), hi=float(np.quantile(draws, 0.95)), n_runs=len(v), slope=b)
gm = lambda v: math.exp(sum(map(math.log, v)) / len(v))
res = {}
for run, (lab, g, m) in RUNS.items():
    R = os.path.join(DATA, run, lab); P = os.path.join(R, "pilot")
    plan = json.load(open(P + "/plan.json")); zero = json.load(open(P + "/zero_load.json"))
    groups = {}
    for it in plan["items"]:
        if it["type"] != "capacity": continue
        p = json.load(open(os.path.join(P, "points", it["name"], "point.json")))
        groups.setdefault(json.dumps(it["mix"]), []).append((it["name"], p))
    single, mixes = {}, {}
    for mk, lst in groups.items():
        mx = json.loads(mk); runs = [r for _, p in lst for r in p["runs"]]
        brs = [(p["capacity_lo"], p["capacity_hi"], p["capacity_mid"], p["status"]) for _, p in lst]
        e = dict(names=[n for n, _ in lst], brackets=brs, mids=[b[2] for b in brs], status=[b[3] for b in brs])
        if all(b[2] for b in brs):
            e["gm"] = gm([b[2] for b in brs]); e["pooled"] = pooled(runs)
            e["cap"] = e["gm"]   # primary: geometric mean of brackets (Amendment 3, M-3)
            e["cap_pooled"] = e["pooled"]["est"] if e["pooled"] else e["gm"]
            if len(brs) > 1: e["repeat_spread"] = (max(e["mids"]) - min(e["mids"])) / (sum(e["mids"]) / len(e["mids"]))
        else:
            e["below"] = min(b[1] for b in brs if b[1])
        # failure causes at the lowest failing rate of the first point
        n0, p0 = lst[0]
        if p0["capacity_hi"]:
            k = [r["run"] for r in p0["runs"] if r["rate"] == p0["capacity_hi"]][0]; by = {}
            for l in open(os.path.join(P, "points", n0, "run_%02d" % k, "requests.jsonl")):
                x = json.loads(l)
                if x["phase"] != "window": continue
                t = x["tier"] if isinstance(x["tier"], str) else "%s/%s" % tuple(x["tier"]); z = zero[t]
                s = "gave_up" if x["abandoned"] else ("late_first_token" if x["ttft"] > 5 * z["ttft0"] else ("slow_tokens" if (x["tpot"] or 0) > 0.1 else "pass"))
                by.setdefault(t, {}).setdefault(s, 0); by[t][s] += 1
            e["failures_at_lowest_failing"] = by
        if len(mx) == 1: single["%d/%d" % (mx[0][1], mx[0][2])] = e
        else: e["mix"] = mx; mixes[lst[0][0]] = e
    for k, e in single.items():
        l, o = map(int, k.split("/"))
        e["model7a"] = tier_capacity(g, m, l, o, attn=False)["cap"]; e["model7b"] = tier_capacity(g, m, l, o, attn=True)["cap"]
    for n, e in mixes.items():
        (s1, ls, os_), (pl, ll, ol) = e["mix"]; TL = zero[f"{ll}/{ol}"]["ttft0"]; Ts = zero[f"{ls}/{os_}"]["ttft0"]
        e["T_long"], e["T_short"] = TL, Ts; e["stall_line"] = 0.10 / (pl * (1 - pl) * (TL - 5 * Ts))
        comp = [single.get("%d/%d" % (l, o), {}).get("cap") for _, l, o in e["mix"]]
        if all(comp):
            e["additive"] = 1 / sum(s / c for (s, _, _), c in zip(e["mix"], comp)); e["predicted"] = min(e["stall_line"], e["additive"])
            if "cap" in e: e["additivity_index"] = e["cap"] / e["additive"]
        else: e["predicted"] = e["stall_line"]
        if "cap" in e:
            e["stall_error"] = e["predicted"] / e["cap"] - 1
            e["stall_error_pooled"] = e["predicted"] / e["cap_pooled"] - 1
    # rules
    cap = {tuple(map(int, k.split("/"))): e["cap"] for k, e in single.items() if "cap" in e}
    cens = {tuple(map(int, k.split("/"))): e["below"] for k, e in single.items() if "below" in e}
    cal = sorted(k for k in cap if k[0] <= 8192); test = sorted(k for k in cap if k[0] > 8192)
    co = lambda k: (k[0] - k[1], k[1]); occ = lambda c, o: c * o + o * (o + 1) / 2
    def fs(cost): return math.exp(sum(math.log(cap[k] * cost(*co(k))) for k in cal) / len(cal))
    rules = {}
    def add(name, pred, extra=None):
        rules[name] = dict(cal={"%d/%d" % k: pred(k) / cap[k] - 1 for k in cal}, test={"%d/%d" % k: pred(k) / cap[k] - 1 for k in test},
                           censored={"%d/%d" % k: pred(k) for k in cens}, extra=extra)
        ints = {k: single["%d/%d" % k]["pooled"] for k in test}
        rules[name]["test_inside_interval"] = {"%d/%d" % k: bool(v and v.get("lo") and v["lo"] <= pred(k) <= v["hi"]) for k, v in ints.items()}
    if len(cal) >= 3 and test:
        for name, cost in (("input", lambda c, o: c), ("input+output", lambda c, o: c + o), ("input+4*output", lambda c, o: c + 4 * o), ("input+8*output", lambda c, o: c + 8 * o),
                           ("kv_occupancy", occ), ("peak_kv_x_steps", lambda c, o: (c + o) * o)):
            B = fs(cost); add(name, lambda k, B=B, cost=cost: B / cost(*co(k)))
        def best(pc, grid):
            def sse(w):
                cost = lambda c, o: pc(c, o, w); B = fs(cost); return sum(math.log(B / cost(*co(k)) / cap[k]) ** 2 for k in cal)
            w = min(grid, key=sse); cost = lambda c, o: pc(c, o, w); return w, fs(cost), cost
        w, B, cost = best(lambda c, o, w: c + w * o, [x / 4 for x in range(0, 801)]); add("fitted_output_weight", lambda k: B / cost(*co(k)), dict(weight=w))
        w, B, cost = best(lambda c, o, w: c + w * occ(c, o), [10 ** (x / 20) for x in range(-160, 1)]); add("input+k*kv_occupancy", lambda k: B / cost(*co(k)), dict(k=w))
        for nm, a in (("tier_aware_7a", False), ("tier_aware_7b", True)):
            s = gm([cap[k] / tier_capacity(g, m, *k, attn=a)["cap"] for k in cal]); add(nm + "_scaled", lambda k, s=s, a=a: s * tier_capacity(g, m, *k, attn=a)["cap"], dict(scale=s))
    # shifts
    shifts = {}
    log = open(os.path.join(R, "pilot_run.log"), errors="replace").read()
    for it in plan["items"]:
        if it["type"] != "shift": continue
        rows = [(x, r_, f_, p_, "0") for x, r_, f_, p_ in re.findall(r"%s interval\s+\d+ \((A|B)\): admitted ([\d.]+) req/s, finished (\d+), passed (\d+)" % it["name"], log)]
        A = [r for r in rows if r[0] == "A"]; B = [r for r in rows if r[0] == "B"]
        tot = lambda rs: (sum(int(r[3]) for r in rs), sum(int(r[2]) + int(r[4]) for r in rs))
        sh = json.load(open(os.path.join(P, "shifts", it["name"], "shift.json")))
        shifts[it["name"]] = dict(policy=it["policy"], commit_from=it["commit_from"], mix_b=it["mix_b"], rates_A=[float(r[1]) for r in A], rates_B=[float(r[1]) for r in B],
                                  passed_B=tot(B)[0], finished_or_gave_up_B=tot(B)[1], attain_A=sh.get("attain_loose_A"), attain_B=sh.get("attain_loose_B"),
                                  last3_rate_B=sum(float(r[1]) for r in B[-3:]) / 3 if len(B) >= 3 else None, passed_last3=sum(int(r[3]) for r in B[-3:]), per_interval_B=[(float(r[1]), int(r[3]), int(r[2])) for r in B])
    res[run] = dict(gpu=g.name, model=m.name, kv_tokens=int(open(os.path.join(R, "kv_tokens.txt")).read().strip()), prefix_caching=open(os.path.join(R, "prefix_caching.txt")).read().strip(),
                    zero={k: dict(ttft0=v["ttft0"], tpot0=v["tpot0"], e2e0=v["e2e0"], cold=v.get("cold")) for k, v in zero.items()}, single=single, mixes=mixes, rules=rules, shifts=shifts,
                    launch=open(os.path.join(R, "launch.txt")).read())
json.dump(res, open(OUT, "w"), indent=1)
for run, r in res.items():
    print("==", run, r["gpu"], r["model"], "KV", r["kv_tokens"], "caching", r["prefix_caching"])
    for k, e in sorted(r["single"].items(), key=lambda kv: tuple(map(int, kv[0].split("/")))):
        if "cap" in e:
            p = e["pooled"]; print("  %-11s gm %.4f pooled %s%s" % (k, e["gm"], "%.4f [%.4f, %.4f]" % (p["est"], p["lo"], p["hi"]) if p and p.get("lo") else str(p), " repeat spread %.0f%%" % (100 * e["repeat_spread"]) if "repeat_spread" in e else ""))
        else: print("  %-11s below %.4f" % (k, e["below"]))
    for n, e in r["mixes"].items():
        p = e.get("pooled"); print("  %-6s gm %.4f pooled %s | stall %.4f additive %s err %+.0f%% A %s%s" % (n, e["gm"], "%.4f [%.4f, %.4f]" % (p["est"], p["lo"], p["hi"]) if p and p.get("lo") else str(p), e["stall_line"], "%.4f" % e["additive"] if "additive" in e else "-", 100 * e["stall_error"], "%.2f" % e["additivity_index"] if "additivity_index" in e else "-", " repeat spread %.0f%%" % (100 * e["repeat_spread"]) if "repeat_spread" in e else ""))
    for n, s in r["shifts"].items(): print("  %-12s attain A %.2f B %.2f | first B rate %.3f, last3 mean %.3f, min %.3f" % (n, s["attain_A"], s["attain_B"], s["rates_B"][0], s["last3_rate_B"], min(s["rates_B"])))
