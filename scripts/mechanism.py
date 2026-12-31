"""Do short requests fail when, and only when, they arrive while a long prompt is being read in?
For every valid load level of every mix: a short request is 'inside' if it arrives between a long
request's arrival and that long request's first token minus 5 x T_short (the window of Eq. 2,
with the long prompt's first-token time as measured under load)."""
import json, os, bisect
RUNS = {"L1": "l40s", "L2a": "l40s", "L2b": "l40s", "H1": "h100"}
out = {}
for run, lab in RUNS.items():
    P = os.path.join("data", run, lab, "pilot"); plan = json.load(open(P + "/plan.json")); zero = json.load(open(P + "/zero_load.json"))
    tot = dict(inside_fail=0, inside_pass=0, outside_fail=0, outside_pass=0, long_ttft=[], long_n=0)
    for it in plan["items"]:
        if it["type"] != "capacity" or len(it["mix"]) < 2: continue
        pt = json.load(open(os.path.join(P, "points", it["name"], "point.json")))
        for r in pt["runs"]:
            if not r["valid"]: continue
            q = [json.loads(l) for l in open(os.path.join(P, "points", it["name"], "run_%02d" % r["run"], "requests.jsonl"))]
            key = lambda x: x["tier"] if isinstance(x["tier"], str) else "%s/%s" % tuple(x["tier"])
            longs = sorted((x["t_sched"], x["t_sched"] + x["ttft"]) for x in q if not key(x).startswith("2048") and x.get("ttft"))
            for x in q:
                if x["phase"] != "window": continue
                k = key(x)
                if not k.startswith("2048"):
                    if x.get("ttft"): tot["long_ttft"].append(x["ttft"] / zero[k]["ttft0"]); tot["long_n"] += 1
                    continue
                z = zero[k]; fail = x["abandoned"] or (x["ttft"] or 9e9) > 5 * z["ttft0"] or (x["tpot"] or 0) > 0.1
                inside = any(a <= x["t_sched"] <= b - 5 * z["ttft0"] for a, b in longs)
                tot[("inside" if inside else "outside") + ("_fail" if fail else "_pass")] += 1
    lt = sorted(tot.pop("long_ttft")); tot["long_ttft_over_unloaded_median"] = lt[len(lt) // 2]; tot["long_ttft_over_unloaded_p90"] = lt[int(0.9 * len(lt))]
    out[run] = tot
    i, o = tot["inside_fail"] + tot["inside_pass"], tot["outside_fail"] + tot["outside_pass"]
    print("%s: short requests arriving inside a long prompt's window: %d, failed %.1f%% | outside: %d, failed %.1f%% | share of short failures that were inside: %.1f%% | long first token under load / unloaded: median %.2f, p90 %.2f"
          % (run, i, 100 * tot["inside_fail"] / i, o, 100 * tot["outside_fail"] / o, 100 * tot["inside_fail"] / (tot["inside_fail"] + tot["outside_fail"]), tot["long_ttft_over_unloaded_median"], tot["long_ttft_over_unloaded_p90"]))
json.dump(out, open("mechanism.json", "w"), indent=1)
T = {k: sum(out[r][k] for r in out) for k in ("inside_fail", "inside_pass", "outside_fail", "outside_pass")}
print("all runs:", T, "inside failed %.1f%%, outside failed %.1f%%, failures inside %.1f%%" % (100 * T["inside_fail"] / (T["inside_fail"] + T["inside_pass"]), 100 * T["outside_fail"] / (T["outside_fail"] + T["outside_pass"]), 100 * T["inside_fail"] / (T["inside_fail"] + T["outside_fail"])))
