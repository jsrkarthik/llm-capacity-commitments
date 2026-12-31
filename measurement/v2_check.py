#!/usr/bin/env python3
"""Mechanical check of what v2_measure.py wrote. It reads files and compares them with fixed
rules; it interprets nothing and changes nothing.

usage: python3 v2_check.py <output folder> --smoke     -> last line  SMOKE: PASS  or  SMOKE: FLAGS
       python3 v2_check.py <output folder>             -> last line  PILOT CHECK: PASS  or  PILOT CHECK: FLAGS
Exit code 0 = PASS, 4 = FLAGS, 2 = the folder cannot be read.
"""
import glob
import json
import os
import sys


def load(path):
    with open(path) as f:
        return json.load(f)


def check_requests(path, flags, what):
    """Every request line: the server's own prompt count must equal label - out."""
    n = bad_prompt = no_count = 0
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            n += 1
            label, out = (int(x) for x in d["tier"].split("/"))
            if d["prompt_reported"] is not None and d["prompt_reported"] != label - out:
                bad_prompt += 1
            if d["error"] is None and d["counted_in_tokens"] is False:
                no_count += 1
    if bad_prompt:
        flags.append(f"{what}: {bad_prompt} of {n} requests where the server counted a different prompt length")
    if no_count:
        flags.append(f"{what}: {no_count} of {n} requests without the server's running token count")
    return n


def check_run(r, flags, what):
    if not r.get("valid", True):
        flags.append(f"{what}: run not valid ({'; '.join(r.get('invalid_because', []))})")
    if r.get("server_gauges_readable") is False:
        flags.append(f"{what}: the server's running/waiting gauges could not be read (the client paused 5 s instead of waiting for idle)")
    n = r.get("arrivals_window") or 0
    if n and r.get("errors", 0) > 0.02 * n:
        flags.append(f"{what}: {r['errors']} request errors in {n} arrivals")
    if r.get("wrong_output_length"):
        flags.append(f"{what}: {r['wrong_output_length']} requests with the wrong number of output tokens")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    out, smoke = sys.argv[1], "--smoke" in sys.argv[2:]
    flags, notes = [], []
    try:
        env, zero, prog = load(os.path.join(out, "env.json")), load(os.path.join(out, "zero_load.json")), load(os.path.join(out, "progress.json"))
    except Exception as e:
        print(f"cannot read the output folder: {e}")
        print("SMOKE: FLAGS" if smoke else "PILOT CHECK: FLAGS")
        return 2
    print(f"server adds {env.get('prompt_overhead_tokens')} token(s) to each prompt")
    for tier, z in zero.items():
        if not z.get("ok"):
            flags.append(f"zero-load failed for tier {tier}: {z.get('error')}")
        else:
            print(f"zero-load {tier}: first token {z['ttft0']:.3f} s, {z['tpot0'] * 1e3:.1f} ms per output token, whole request {z['e2e0']:.2f} s")
            if not z.get("counted_in_tokens"):
                flags.append(f"zero-load {tier}: the server did not send its running token count on every chunk")

    if smoke:
        try:
            r = load(os.path.join(out, "smoke_run", "run.json"))
        except Exception as e:
            flags.append(f"no smoke run result: {e}")
            r = None
        if r:
            check_run(r, flags, "smoke run")
            check_requests(os.path.join(out, "smoke_run", "requests.jsonl"), flags, "smoke run")
            print(f"smoke run: {r['rate']:.3g} requests/s, {r['arrivals_window']} arrivals, {r['pass_loose']} met the loose setting, "
                  f"{r['abandoned']} given up, client lateness (99th percentile) {r['lag_p99']:.4f} s")
            if r["arrivals_window"] and r["attain_loose"] < 0.9:
                flags.append(f"smoke run: only {r['attain_loose']:.0%} of requests met the target at a quarter of the predicted rate")
        for f in flags:
            print("FLAG:", f)
        print("SMOKE: FLAGS" if flags else "SMOKE: PASS")
        return 4 if flags else 0

    if prog.get("state") != "finished":
        flags.append(f"the plan did not finish (state: {prog.get('state')})")
    print(f"{'item':22s} {'state':9s} {'lowest failing':>14s} {'highest passing':>15s} {'runs':>4s} {'minutes':>7s}  status")
    for it in prog.get("items", []):
        if it.get("state") != "finished":
            notes.append(f"{it['name']}: {it.get('state')} ({it.get('why', '')})")
            print(f"{it['name']:22s} {str(it.get('state')):9s}")
            continue
        if it["type"] == "gate":
            sp = it.get("spread")
            print(f"{it['name']:22s} {'finished':9s} {'':>14s} {'':>15s} {'':>4s} {'':>7s}  repeat check {it.get('status')}: spread "
                  + ("not available" if sp is None else f"{sp:.1%}") + f" (limit {it.get('limit', 0):.0%})")
            if it.get("status") != "passed":
                flags.append(f"{it['name']}: the repeats did not agree; the run stopped there (Amendment 3, M-5)")
        elif it["type"] == "capacity":
            p = load(os.path.join(out, "points", it["name"], "point.json"))
            hi = f"{p['capacity_hi']:.4g}" if p["capacity_hi"] is not None else "-"
            lo = f"{p['capacity_lo']:.4g}" if p["capacity_lo"] is not None else "-"
            print(f"{it['name']:22s} {'finished':9s} {hi:>14s} {lo:>15s} {p['n_runs']:4d} {(p.get('seconds') or 0) / 60:7.1f}  {p['status']}")
            if p["status"] == "below the rate floor":
                notes.append(f"{it['name']}: capacity is below {hi} requests/s, the lowest rate the plan measures (reported as 'below X')")
            elif p["status"] != "bracketed":
                flags.append(f"{it['name']}: {p['status']}")
            for rp in sorted(glob.glob(os.path.join(out, "points", it["name"], "run_*", "run.json"))):
                what = f"{it['name']} {os.path.basename(os.path.dirname(rp))}"
                check_run(load(rp), flags, what)
                check_requests(os.path.join(os.path.dirname(rp), "requests.jsonl"), flags, what)
        else:
            s = load(os.path.join(out, "shifts", it["name"], "shift.json"))
            print(f"{it['name']:22s} {'finished':9s} {'':>14s} {'':>15s} {'':>4s} {(it.get('seconds') or 0) / 60:7.1f}  "
                  f"met the loose setting: {s['attain_loose_A']:.0%} before the shift, {s['attain_loose_B']:.0%} after")
            if s.get("errors", 0) > 0.02 * (s["arrivals_A"] + s["arrivals_B"]):
                flags.append(f"{it['name']}: {s['errors']} request errors")
            if s.get("server_gauges_readable") is False:
                flags.append(f"{it['name']}: the server's running/waiting gauges could not be read")
            elif s.get("seconds_until_server_idle") is None:
                flags.append(f"{it['name']}: the server did not report idle after the run")
            check_requests(os.path.join(out, "shifts", it["name"], "requests.jsonl"), flags, it["name"])
    for n in notes:
        print("NOTE:", n)
    for f in flags:
        print("FLAG:", f)
    print("PILOT CHECK: FLAGS" if flags else "PILOT CHECK: PASS")
    return 4 if flags else 0


if __name__ == "__main__":
    sys.exit(main())
