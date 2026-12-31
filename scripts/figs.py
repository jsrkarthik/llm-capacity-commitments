"""Figures and table rows for the paper, from results.json (made by pool.py) and the run logs.
usage: python3 -I figs.py"""
import json, math, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
r = json.load(open("results.json"))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
LBL = {"L1": "A: L40S, Llama (exploratory)", "L2a": "B: L40S, Qwen", "L2b": "C: L40S, Llama, caching", "H1": "D: H100, Llama"}
COL = {"L1": "#888888", "L2a": "#1b7837", "L2b": "#2166ac", "H1": "#b2182b"}; MK = {"L1": "o", "L2a": "s", "L2b": "^", "H1": "D"}
# Methods: fig_stall.pdf
# 1. For each measured mix, predicted capacity = min(stall line, additive value); stall line uses that run's zero-load first-token times.
# 2. Measured capacity = geometric mean of the search bracket, pooled over repeats.
# 3. Run L1 (open markers) is where the relation was first seen; the other three runs were predicted before they were measured.
fig, ax = plt.subplots(figsize=(3.8, 3.5))
xs = [0.1, 2.0]; ax.plot(xs, xs, color="k", lw=0.8); ax.fill_between(xs, [x * 0.7 for x in xs], [x * 1.3 for x in xs], color="k", alpha=0.07, lw=0)
for run in ("L1", "L2a", "L2b", "H1"):
    m = r[run]["mixes"]; ax.scatter([e["predicted"] for e in m.values()], [e["cap"] for e in m.values()], marker=MK[run], s=26, facecolors="none" if run == "L1" else COL[run], edgecolors=COL[run], label=LBL[run], zorder=3)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.12, 2.0); ax.set_ylim(0.12, 2.0)
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_locator(FixedLocator([0.2, 0.5, 1.0, 2.0])); axis.set_minor_locator(NullLocator()); axis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
ax.set_xlabel("Predicted mix capacity (req/s)"); ax.set_ylabel("Measured mix capacity (req/s)"); ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.text(1.0, 0.55, "±30%", fontsize=8, color="#555555")
fig.savefig("fig/fig_stall.pdf"); plt.close(fig)
# Methods: fig_mixshare.pdf
# 1. Run L1 (L40S, Llama-3.1-8B): 2,048/256 requests mixed with 0, 2, 5, 10, 20% of 32,768/256 requests.
# 2. Measured: bracket geometric mean (bars: highest passing to lowest failing rate over repeats).
# 3. Lines: additive value from the two single-tier capacities, and the stall line.
L1 = r["L1"]; c_s = L1["single"]["2048/256"]["cap"]; c_l = L1["single"]["32768/256"]["cap"]
z = L1["zero"]; TL, Ts = z["32768/256"]["ttft0"], z["2048/256"]["ttft0"]
ps = [x / 1000 for x in range(1, 251)]
fig, ax = plt.subplots(figsize=(3.8, 3.5))
ax.plot([100 * p for p in ps], [1 / ((1 - p) / c_s + p / c_l) for p in ps], color="#555555", ls="--", lw=1, label="Additive (sum of single-tier loads)")
ax.plot([100 * p for p in ps], [min(0.10 / (p * (1 - p) * (TL - 5 * Ts)), 1 / ((1 - p) / c_s + p / c_l)) for p in ps], color="#b2182b", lw=1.2, label="Stall line (no fitted constant)")
pts = {2: "mix02", 5: "mix05", 10: "mixA", 20: "mix20"}
for p, n in pts.items():
    e = L1["mixes"][n]; lo = min(b[0] for b in e["brackets"]); hi = max(b[1] for b in e["brackets"])
    ax.errorbar([p], [e["cap"]], yerr=[[e["cap"] - lo], [hi - e["cap"]]], fmt="o", color="k", ms=4, capsize=2, lw=0.8, label="Measured" if p == 2 else None)
ax.errorbar([0], [c_s], fmt="o", color="k", ms=4)
ax.set_yscale("log"); ax.set_xlabel("Share of requests with a 32,768-token context (%)"); ax.set_ylabel("Capacity (req/s)"); ax.set_xlim(-1, 25); ax.legend(frameon=False, fontsize=8)
ax.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1.0, 2.0, 3.0])); ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
fig.savefig("fig/fig_mixshare.pdf"); plt.close(fig)
# Methods: fig_shift.pdf
# 1. Run H1 (H100): commitment taken from the measured capacity of 2,048/256 traffic; after 5 minutes 20% of requests switch to 32,768/256.
# 2. Per one-minute interval: admitted rate (top) and share of finished requests that met the latency target (bottom).
# 3. Two policies: feedback tracker (raise 3% or cut 15% per minute) and model-informed re-weighting followed by the same tracker.
fig, (a1, a2) = plt.subplots(2, 1, figsize=(4.2, 4.0), sharex=True)
import re
log = open("data/H1/h100/pilot_run.log", errors="replace").read()
for name, col, lab in (("s2_feedback", "#555555", "Reactive feedback"), ("s2_trust", "#b2182b", "Notified, model-informed")):
    rows = re.findall(r"%s interval\s+(\d+) \((A|B)\): admitted ([\d.]+) req/s, finished (\d+), passed (\d+)" % name, log)
    t = [int(x[0]) + 0.5 for x in rows]; a1.step(t, [float(x[2]) for x in rows], where="mid", color=col, lw=1.1, label=lab)
    a2.plot(t, [100 * int(x[4]) / max(1, int(x[3])) for x in rows], color=col, lw=1.1, marker="o", ms=2.5)
capB = r["H1"]["mixes"]["mix20"]["cap"]
a1.axhline(capB, color="k", ls=":", lw=0.8); a1.text(0.3, capB * 0.55, "dotted: measured capacity of the new mix", fontsize=7.5, ha="left")
for a in (a1, a2): a.axvline(5, color="k", lw=0.6, alpha=0.5)
a1.set_yscale("log"); a1.set_ylim(0.3, 60); a1.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20])); a1.yaxis.set_minor_locator(NullLocator()); a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v)); a1.set_ylabel("Admitted rate (req/s)"); a1.legend(frameon=False, fontsize=8, loc="upper right"); a2.set_ylabel("Met latency target (%)"); a2.set_xlabel("Minutes (mix shifts at minute 5)"); a2.axhline(90, color="k", ls=":", lw=0.8)
fig.savefig("fig/fig_shift.pdf"); plt.close(fig)
for f in ("fig_stall", "fig_mixshare", "fig_shift"):
    pass
# ---- numbers for the text
print("== example (H100): token throughput")
H = r["H1"]; cs = H["single"]["2048/256"]["cap"]; e = H["mixes"]["mixA"]
print("  2048/256: %.2f req/s = %.0f tokens/s = %.2f M tokens/min" % (cs, cs * 2048, cs * 2048 * 60 / 1e6))
avg = 0.9 * 2048 + 0.1 * 32768
print("  mix A: %.2f req/s x %.0f tokens = %.0f tokens/s = %.2f M tokens/min (%.0f%% of the short-only token rate); additive %.2f req/s; stall %.2f" % (e["cap"], avg, e["cap"] * avg, e["cap"] * avg * 60 / 1e6, 100 * e["cap"] * avg / (cs * 2048), e["additive"], e["stall_line"]))
print("  in+out token budget calibrated on short-only: %.0f tok/s -> implies %.2f req/s of mix A (measured %.2f): over-commit x%.1f" % (cs * 2048, cs * 2048 / avg, e["cap"], cs * 2048 / avg / e["cap"]))
print("== stall errors out of sample (bracket gm | pooled)")
oos = [(run, n, e["stall_error"], e["stall_error_pooled"]) for run in ("L2a", "L2b", "H1") for n, e in r[run]["mixes"].items()]
for x in oos: print("  %s %s %+.0f%% | %+.0f%%" % (x[0], x[1], 100 * x[2], 100 * x[3]))
print("  median |err| gm %.0f%%, pooled %.0f%%; max gm %.0f%%, pooled %.0f%%; n=%d" % (100 * st.median(abs(x[2]) for x in oos), 100 * st.median(abs(x[3]) for x in oos), 100 * max(abs(x[2]) for x in oos), 100 * max(abs(x[3]) for x in oos), len(oos)))
print("  additivity index range out of sample: %.2f to %.2f; L1: %s" % (min(e["additivity_index"] for run in ("L2a", "L2b", "H1") for e in r[run]["mixes"].values() if "additivity_index" in e), max(e["additivity_index"] for run in ("L2a", "L2b", "H1") for e in r[run]["mixes"].values() if "additivity_index" in e), {n: round(e["additivity_index"], 2) for n, e in r["L1"]["mixes"].items()}))
print("== failures in mixes (all runs): short-tier gave_up vs anything else")
tot = {}
for run in r:
    for n, e in r[run]["mixes"].items():
        for t, d in e["failures_at_lowest_failing"].items():
            for k, v in d.items():
                if k != "pass": tot[(run, "short" if t.startswith("2048") else "long", k)] = tot.get((run, "short" if t.startswith("2048") else "long", k), 0) + v
print("  ", tot)
print("== zero-load"); 
for run in r: print("  ", run, {k: (round(v["ttft0"], 3), round(1000 * v["tpot0"], 1)) for k, v in r[run]["zero"].items() if k in ("2048/256", "8192/256", "32768/256", "65536/256", "131072/256")}, "cold 32768/256:", (r[run]["zero"].get("32768/256") or {}).get("cold"))
