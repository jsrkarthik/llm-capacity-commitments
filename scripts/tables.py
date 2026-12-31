import json, statistics as st
r = json.load(open("results.json"))
pc = lambda x: ("%+.0f" % (100 * x)).replace("-", "$-$") + "\\%"
def rng(v): v = sorted(v); return pc(v[0]) if len(v) == 1 else pc(v[0]) + " to " + pc(v[-1])
def med(v): return "%.0f\\%%" % (100 * st.median(abs(x) for x in v))
f3 = lambda x: ("%.3f" % x) if x < 1 else ("%.2f" % x)
# --- single tiers
tiers = [(l, o) for l in (2048, 4096, 8192, 32768, 65536, 131072) for o in (64, 256, 1024)]
rows = []
for l, o in tiers:
    k = "%d/%d" % (l, o); cells = []
    for run in ("L1", "L2a", "H1"):
        e = r[run]["single"].get(k)
        if e is None: cells.append("--")
        elif "cap" in e: cells.append(f3(e["cap"]))
        else: cells.append("$<$%.3f" % e["below"])
    rows.append("%s & %d & %s \\\\" % ("{:,}".format(l).replace(",", "{,}"), o, " & ".join(cells)))
    if o == 1024 and l != 131072: rows.append("\\addlinespace[2pt]")
open("tables/single.tex", "w").write("\n".join(rows) + "\n\\bottomrule\n")
# --- rules
names = [("input", "Input tokens"), ("input+output", "Input + output tokens"), ("input+4*output", "Input + 4$\\times$output"), ("input+8*output", "Input + 8$\\times$output"),
         ("fitted_output_weight", "Input + $w\\times$output (fitted)"), ("kv_occupancy", "KV token-time only"), ("input+k*kv_occupancy", "Input + $k\\times$KV time (fitted)"), ("tier_aware_7b_scaled", "Hardware estimate, scaled")]
rows = []
for key, lab in names:
    cells = []
    for run in ("L1", "L2a", "H1"):
        v = r[run]["rules"][key]; cells.append(med(v["cal"].values()))
        cells.append(rng([e for t, e in v["test"].items() if t.startswith("32768")]))
        if run == "H1": cells.append(rng([e for t, e in v["test"].items() if t.startswith("65536")]))
    rows.append(lab + " & " + " & ".join(cells) + " \\\\")
open("tables/rules.tex", "w").write("\n".join(rows) + "\n\\bottomrule\n")
# --- mixes
MIXLAB = {"mix02": "2\\% at 32K, 256 out", "mix05": "5\\% at 32K, 256 out", "mixA": "10\\% at 32K, 256 out", "mixB": "10\\% at 32K, 1,024 out", "mix20": "20\\% at 32K, 256 out", "mix65": "10\\% at 64K, 256 out"}
RUNLAB = {"L1": "A: L40S, Llama (exploratory)", "L2a": "B: L40S, Qwen", "L2b": "C: L40S, Llama, caching", "H1": "D: H100, Llama"}
rows = []
for run in ("L1", "L2a", "L2b", "H1"):
    first = True
    for n in ("mix02", "mix05", "mixA", "mixB", "mix20", "mix65"):
        e = r[run]["mixes"].get(n)
        if not e: continue
        rows.append("%s & %s & %s & %s & %s & %s & %s \\\\" % (RUNLAB[run] if first else "", MIXLAB[n], f3(e["cap"]), f3(e["additive"]) if "additive" in e else "--", ("%.2f" % e["additivity_index"]) if "additivity_index" in e else "--", f3(e["stall_line"]), pc(e["stall_error"])))
        first = False
    rows.append("\\addlinespace[2pt]")
open("tables/mixes.tex", "w").write("\n".join(rows[:-1]) + "\n\\bottomrule\n")
# --- shifts
rows = []
SH = [("s1", "Outputs 256 $\\to$ 1,024 (10\\% long)", "mixB"), ("s2", "Long share 0 $\\to$ 20\\% at 32K", "mix20"), ("s2x", "Long share 0 $\\to$ 20\\% at 64K", None)]
for run in ("L1", "L2a", "L2b", "H1"):
    for key, lab, capn in SH:
        fb, tr = r[run]["shifts"].get(key + "_feedback"), r[run]["shifts"].get(key + "_trust")
        if not fb: continue
        cap = r[run]["mixes"].get(capn, {}).get("cap") if capn else None
        rows.append("%s & %s & %s & %.0f\\%% & %s & %.0f\\%% & %s \\\\" % (RUNLAB[run].replace(" (first seen)", ""), lab, f3(cap) if cap else "--", 100 * fb["attain_B"], f3(fb["last3_rate_B"]), 100 * tr["attain_B"], f3(tr["last3_rate_B"])))
    rows.append("\\addlinespace[2pt]")
open("tables/shifts.tex", "w").write("\n".join(rows[:-1]) + "\n\\bottomrule\n")
# --- numbers for the text
print("rules ranges (test, all runs):")
for key, lab in names:
    allv = [e for run in ("L1", "L2a", "H1") for e in r[run]["rules"][key]["test"].values()]
    print("  %-22s test min %+.0f%% max %+.0f%% | cal medians %s | censored H1 %s" % (key, 100 * min(allv), 100 * max(allv), [med(r[run]["rules"][key]["cal"].values()) for run in ("L1", "L2a", "H1")], {k: round(v, 3) for k, v in r["H1"]["rules"][key]["censored"].items()}))
for run in ("L1", "L2a", "H1"):
    print(run, "7b ratio:", {k: round(e["cap"] / e["model7b"], 2) for k, e in r[run]["single"].items() if "cap" in e})
    print(run, "inside interval counts:", {key: sum(v["test_inside_interval"].values()) for key, v in r[run]["rules"].items()}, "of", len(r[run]["rules"]["input"]["test"]))
print("repeat spreads:", {run: {k: round(100 * e["repeat_spread"]) for d in (r[run]["single"], r[run]["mixes"]) for k, e in d.items() if "repeat_spread" in e} for run in r})
print("kv tokens:", {run: r[run]["kv_tokens"] for run in r})
print("L2b vs L1:", {n: round(r["L2b"]["mixes"][n]["cap"] / r["L1"]["mixes"][n]["cap"] - 1, 2) for n in ("mixA", "mixB", "mix20")}, {k: round(r["L2b"]["single"][k]["cap"] / r["L1"]["single"][k]["cap"] - 1, 2) for k in ("2048/256", "32768/256")})
print("H1 fitted weight:", r["H1"]["rules"]["fitted_output_weight"]["extra"], "L1:", r["L1"]["rules"]["fitted_output_weight"]["extra"], "L2a:", r["L2a"]["rules"]["fitted_output_weight"]["extra"])

# ===== revision tables =====
import os
mech = json.load(open("mechanism.json"))
RL = {"L1": "A: L40S, Llama", "L2a": "B: L40S, Qwen", "L2b": "C: L40S, Llama, caching", "H1": "D: H100, Llama"}
rows = []
for run in ("L1", "L2a", "L2b", "H1"):
    m = mech[run]; i = m["inside_fail"] + m["inside_pass"]; o = m["outside_fail"] + m["outside_pass"]
    rows.append("%s & %s & %.1f\\%% & %s & %.1f\\%% & %.2f \\\\" % (RL[run], "{:,}".format(i).replace(",", "{,}"), 100 * m["inside_fail"] / i, "{:,}".format(o).replace(",", "{,}"), 100 * m["outside_fail"] / o, m["long_ttft_over_unloaded_median"]))
open("tables/mechanism.tex", "w").write("\n".join(rows) + "\n\\bottomrule\n")
# unloaded first-token times and single-tier capacities used by the mixes
rows = []
for run in ("L1", "L2a", "L2b", "H1"):
    for k in ("2048/256", "2048/1024", "32768/256", "32768/1024", "65536/256"):
        z = r[run]["zero"].get(k); e = r[run]["single"].get(k)
        if not z or not any(k in ["%d/%d" % (l, o) for _, l, o in mx["mix"]] for mx in r[run]["mixes"].values()): continue
        cap = f3(e["cap"]) if e and "cap" in e else ("$<$%.3f" % e["below"] if e else "--")
        rows.append("%s & %s & %.3f & %s \\\\" % (RL[run], k.replace("/", " / ").replace("2048", "2{,}048").replace("32768", "32{,}768").replace("65536", "65{,}536").replace("1024", "1{,}024"), z["ttft0"], cap))
    rows.append("\\addlinespace[2pt]")
open("tables/unloaded.tex", "w").write("\n".join(rows[:-1]) + "\n\\bottomrule\n")
# brackets with counts for every mix measurement
rows = []
for run, lab in (("L1", "l40s"), ("L2a", "l40s"), ("L2b", "l40s"), ("H1", "h100")):
    P = os.path.join("data", run, lab, "pilot"); plan = json.load(open(P + "/plan.json")); first = True
    for it in plan["items"]:
        if it["type"] != "capacity" or len(it["mix"]) < 2: continue
        pt = json.load(open(os.path.join(P, "points", it["name"], "point.json"))); v = [x for x in pt["runs"] if x["valid"]]
        lo = [x for x in v if abs(x["rate"] - pt["capacity_lo"]) < 1e-9][0]; hi = [x for x in v if abs(x["rate"] - pt["capacity_hi"]) < 1e-9][0]
        cnt = lambda x: "%d/%d" % (round(x["attain_loose"] * x["arrivals_window"]), x["arrivals_window"])
        base = it["name"].split("_repeat")[0]; rep = it["name"].split("_repeat")[1] if "_repeat" in it["name"] else "1"
        rows.append("%s & %s & %s & %s & %s & %s & %s \\\\" % (RL[run] if first else "", MIXLAB[base], rep, f3(lo["rate"]), cnt(lo), f3(hi["rate"]), cnt(hi))); first = False
    rows.append("\\addlinespace[2pt]")
open("tables/brackets.tex", "w").write("\n".join(rows[:-1]) + "\n\\bottomrule\n")
# H100 test tiers: measured against two predictors
rows = []
for t in ("32768/64", "32768/256", "32768/1024", "65536/64", "65536/256", "65536/1024"):
    m_ = r["H1"]["single"][t]["cap"]; a = r["H1"]["rules"]["input+output"]["test"][t]; b = r["H1"]["rules"]["tier_aware_7b_scaled"]["test"][t]
    l, o = t.split("/")
    rows.append("%s & %s & %s & %s & %s & %s & %s \\\\" % ("{:,}".format(int(l)).replace(",", "{,}"), o, f3(m_), f3(m_ * (1 + a)), pc(a), f3(m_ * (1 + b)), pc(b)))
for t in ("131072/64", "131072/256", "131072/1024"):
    a = r["H1"]["rules"]["input+output"]["censored"][t]; b = r["H1"]["rules"]["tier_aware_7b_scaled"]["censored"][t]; l, o = t.split("/")
    rows.append("%s & %s & $<$0.058 & %s & $>$%s & %s & %s \\\\" % ("{:,}".format(int(l)).replace(",", "{,}"), o, f3(a), pc(a / 0.0578 - 1), f3(b), ("$>$" + pc(b / 0.0578 - 1)) if b > 0.0578 else "not contradicted"))
open("tables/h100pred.tex", "w").write("\n".join(rows) + "\n\\bottomrule\n")
# shifts with starting rate
rows = []
SH2 = [("s1", "Outputs 256 $\\to$ 1,024 (10\\% long)", "mixB"), ("s2", "Long share 0 $\\to$ 20\\% at 32K", "mix20"), ("s2x", "Long share 0 $\\to$ 20\\% at 64K", None)]
for run in ("L1", "L2a", "L2b", "H1"):
    for key, lab, capn in SH2:
        fb, tr = r[run]["shifts"].get(key + "_feedback"), r[run]["shifts"].get(key + "_trust")
        if not fb: continue
        cap = r[run]["mixes"].get(capn, {}).get("cap") if capn else None
        rows.append("%s & %s & %s & %s & %.0f\\%% & %s & %.0f\\%% & %s \\\\" % (RL[run].split(":")[0], lab, f3(fb["rates_A"][0]), f3(cap) if cap else "--", 100 * fb["attain_B"], f3(fb["last3_rate_B"]), 100 * tr["attain_B"], f3(tr["last3_rate_B"])))
    rows.append("\\addlinespace[2pt]")
open("tables/shifts.tex", "w").write("\n".join(rows[:-1]) + "\n\\bottomrule\n")
T = {k: sum(mech[x][k] for x in mech) for k in ("inside_fail", "inside_pass", "outside_fail", "outside_pass")}
print("mechanism totals", T)
tok = [r["H1"]["rules"][k]["censored"][t] / 0.0578 - 1 for k in ("input", "input+output", "input+4*output", "input+8*output", "fitted_output_weight") for t in ("131072/64", "131072/256", "131072/1024")]
print("131K lower bounds for token units: %.0f%% to %.0f%%" % (100 * min(tok), 100 * max(tok)))

# repeats and pooled estimates
rows = []
for run in ("L1", "L2a", "L2b", "H1"):
    first = True
    for kind in ("single", "mixes"):
        for k, e in r[run][kind].items():
            if "mids" not in e or len(e["mids"]) < 2: continue
            lab = MIXLAB[k] if kind == "mixes" else k.replace("/", " / ").replace("2048", "2{,}048").replace("32768", "32{,}768").replace("8192", "8{,}192").replace("1024", "1{,}024")
            sp = (max(e["mids"]) - min(e["mids"])) / (sum(e["mids"]) / len(e["mids"]))
            p = e.get("pooled") or {}
            rows.append("%s & %s & %s & %.0f\\%% & %s \\\\" % (RL[run] if first else "", lab, ", ".join(f3(x) for x in e["mids"]), 100 * sp, ("%s (%s--%s)" % (f3(p["est"]), f3(p["lo"]), f3(p["hi"]))) if p.get("est") else "--")); first = False
    rows.append("\\addlinespace[2pt]")
open("tables/repeats.tex", "w").write("\n".join(rows[:-1]) + "\n\\bottomrule\n")
