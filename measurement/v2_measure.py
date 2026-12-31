#!/usr/bin/env python3
"""PLAN v2 measurement client (protocol/PROTOCOL_V2.md). Runs on the GPU machine, next to a
vLLM server. Standard library only. It measures and writes files; it predicts and fits nothing.

What it does, driven by a plan file:
  zero-load   each tier alone, one request at a time: first-token time and time per output token
  capacity    the highest steady arrival rate at which at least 90% of requests meet the latency
              target, found by repeated fixed-rate runs (open-loop Poisson arrivals)
  shift       one run in which the request mix changes part-way, under a stated admission policy

A tier is "label/out": label = prompt + output tokens, out = output tokens. A mix is a list of
[share, label, out]. Prompts are distinct random token ids; output length is forced exactly.

Latency target (PLAN v2, D5; the settings of SLOs-Serve, arXiv 2504.08784):
  loose  first token within 5 x the tier's zero-load first-token time, and at most 100 ms per
         output token after the first
  tight  3 x and 50 ms
A request passes a setting only if it meets both parts. Times count from the scheduled arrival.

usage:  python3 v2_measure.py --plan plans/pilot_h100.json --model <served name> --gpu-label h100 \
            --kv-tokens <N from the server log> --outdir <new folder>
        python3 v2_measure.py ... --smoke        (two minutes: one tier, zero-load and one short run)
"""
import argparse
import csv
import http.client
import json
import math
import os
import random
import statistics
import subprocess
import sys
import threading
import time

METRICS = ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc")
SETTINGS = {"loose": (5.0, 0.100), "tight": (3.0, 0.050)}    # (first-token multiple, s per token)
ATTAIN = 0.90                                                # share of requests that must pass
T0 = time.perf_counter()


def now():
    return time.perf_counter() - T0


def log(msg):
    print(f"[{now():9.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- server access
def http_get(a, path, timeout=10):
    conn = http.client.HTTPConnection(a.host, a.port, timeout=timeout)
    conn.request("GET", path)
    r = conn.getresponse()
    body = r.read().decode("utf-8", "replace")
    conn.close()
    return r.status, body


def read_metrics(a):
    try:
        _, body = http_get(a, "/metrics", timeout=5)
    except Exception:
        return {}
    out = {}
    for line in body.splitlines():
        if line.startswith("#"):
            continue
        for m in METRICS:
            if line.startswith(m):
                try:
                    out[m] = out.get(m, 0.0) + float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
    return out


class MetricsLog(threading.Thread):
    """Samples the server's three gauges every `period` seconds while a run is going."""

    def __init__(self, a, period=2.0):
        super().__init__(daemon=True)
        self.a, self.period, self.rows = a, period, []
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            m = read_metrics(self.a)
            if m:
                self.rows.append([round(now(), 2)] + [m.get(k) for k in METRICS])
            self._stop_evt.wait(self.period)

    def stop(self):
        self._stop_evt.set()
        self.join(timeout=10)


def wait_idle(a, limit=180):
    """Waits until the server reports nothing running and nothing waiting.
    Returns (seconds waited, True) when it did, (None, True) if it never did within the limit,
    and (None, False) if the server's gauges cannot be read at all (then: a fixed 5 s pause)."""
    t = now()
    seen = False
    while now() - t < limit:
        m = read_metrics(a)
        if METRICS[0] in m or METRICS[1] in m:
            seen = True
            if m.get(METRICS[0], 0) == 0 and m.get(METRICS[1], 0) == 0:
                return round(now() - t, 1), True
        elif not seen and now() - t >= 5:
            return None, False
        time.sleep(1.0)
    return None, seen


# ---------------------------------------------------------------- one request
class Req:
    __slots__ = ("i", "label", "out", "n_prompt", "t_sched", "t_send", "t_first", "t_last", "t_done",
                 "chunk_t", "chunk_tok", "usage", "error", "conn", "phase", "deadline", "abandoned")

    def __init__(self, i, label, out, n_prompt, t_sched, phase="", deadline=None):
        self.i, self.label, self.out, self.n_prompt, self.t_sched, self.phase = i, label, out, n_prompt, t_sched, phase
        self.t_send = self.t_first = self.t_last = self.t_done = None
        self.chunk_t, self.chunk_tok, self.usage, self.error, self.conn = [], [], None, None, None
        self.deadline, self.abandoned = deadline, False     # deadline: give up if no first token by then


class Sender:
    def __init__(self, a):
        self.a = a
        self.head = {"Content-Type": "application/json"}
        if a.api_key:
            self.head["Authorization"] = f"Bearer {a.api_key}"
        self.tok = [str(i).encode() for i in range(a.token_lo, a.token_hi)]
        self.pre = ('{"model": %s, "max_tokens": %%d, "min_tokens": %%d, "ignore_eos": true, '
                    '"temperature": 0.0, "stream": true, "stream_options": {"include_usage": true, '
                    '"continuous_usage_stats": true}, "prompt": [' % json.dumps(a.model))

    def body(self, n_prompt, out, rng, label=0, phase=""):
        """Random token ids. With --shared-prefix F (Amendment 3, C-2) the first F of the prompt is one
        fixed text per tier and the rest is unique per request; with F = 0 nothing changes."""
        share = getattr(self.a, "shared_prefix", 0.0) or 0.0
        if share <= 0:
            return (self.pre % (out, out)).encode() + b",".join(rng.choices(self.tok, k=n_prompt)) + b"]}"
        kp = int(share * n_prompt)
        # the smoke test and the first probe request must not warm the run's prefixes
        salt = 2 if phase == "probe" else (1 if getattr(self.a, "smoke", False) else 0)
        fixed = random.Random(self.a.seed * 104729 + label * 31 + out * 17 + salt).choices(self.tok, k=kp)
        return (self.pre % (out, out)).encode() + b",".join(fixed + rng.choices(self.tok, k=n_prompt - kp)) + b"]}"

    def send(self, r, rng):
        """Builds the request, waits for its scheduled time, sends it and reads the stream."""
        a = self.a
        try:
            body = self.body(r.n_prompt, r.out, rng, r.label, r.phase)
            conn = http.client.HTTPConnection(a.host, a.port, timeout=a.request_timeout)
            r.conn = conn
            d = r.t_sched - now()
            if d > 0:
                time.sleep(d)
            r.t_send = now()
            conn.request("POST", "/v1/completions", body=body, headers=self.head)
            waiting_first = r.deadline is not None

            def arm():
                left = r.deadline - now()
                if left <= 0:
                    raise TimeoutError("first-token deadline")
                conn.sock.settimeout(left)

            if waiting_first:
                arm()
            resp = conn.getresponse()
            if resp.status != 200:
                r.error = f"HTTP {resp.status}: {resp.read()[:300]!r}"
            else:
                while True:
                    if waiting_first:
                        arm()
                    raw = resp.readline()
                    if not raw:
                        break
                    line = raw.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        break
                    t = now()
                    obj = json.loads(data)
                    if obj.get("usage"):
                        r.usage = obj["usage"]
                    if obj.get("choices"):
                        r.chunk_t.append(t)
                        r.chunk_tok.append((obj.get("usage") or {}).get("completion_tokens"))
                        if waiting_first:
                            waiting_first = False
                            conn.sock.settimeout(a.request_timeout)
            conn.close()
        except TimeoutError as e:
            if r.deadline is not None and not r.chunk_t:
                r.abandoned = True
                r.error = r.error or "abandoned: no first token within the loose first-token bound"
            else:
                r.error = r.error or f"TimeoutError: {e}"
            try:
                r.conn.close()
            except Exception:
                pass
        except Exception as e:                       # recorded, never hidden
            r.error = r.error or f"{type(e).__name__}: {e}"
        if r.t_send is None:
            r.t_send = now()
        if r.chunk_t:
            r.t_first, r.t_last = r.chunk_t[0], r.chunk_t[-1]
        r.t_done = now()


def measures(r):
    """First-token time and time per output token for one finished request, or None."""
    if r.error or len(r.chunk_t) < 1:
        return None
    u = r.usage or {}
    n_out = u.get("completion_tokens")
    first_tok = r.chunk_tok[0] if r.chunk_tok and r.chunk_tok[0] is not None else 1
    counted = n_out is not None and all(k is not None for k in r.chunk_tok)
    after_first = (n_out - first_tok) if counted else (len(r.chunk_t) - 1)
    tpot = (r.t_last - r.t_first) / after_first if after_first > 0 else 0.0
    gaps = [b - a_ for a_, b in zip(r.chunk_t, r.chunk_t[1:])]
    return dict(ttft=r.t_first - r.t_sched, tpot=tpot, e2e=r.t_last - r.t_sched,
                n_out=n_out if n_out is not None else len(r.chunk_t), counted_in_tokens=counted,
                max_gap=max(gaps) if gaps else 0.0, lag=r.t_send - r.t_sched)


def passes(r, zero, setting):
    m = measures(r)
    if m is None or m["n_out"] != r.out:
        return False
    k, per_tok = SETTINGS[setting]
    return m["ttft"] <= k * zero[f"{r.label}/{r.out}"]["ttft0"] and m["tpot"] <= per_tok


def req_line(r, zero, extra=None, keep_series=False):
    m = measures(r) or {}
    u = r.usage or {}
    d = dict(i=r.i, tier=f"{r.label}/{r.out}", phase=r.phase, t_sched=round(r.t_sched, 4),
             lag=round(m.get("lag", (r.t_send or r.t_sched) - r.t_sched), 4),
             ttft=round(m["ttft"], 5) if m else None, tpot=round(m["tpot"], 6) if m else None,
             e2e=round(m["e2e"], 4) if m else None, max_gap=round(m["max_gap"], 5) if m else None,
             t_done=round(r.t_done, 4) if r.t_done is not None else None,
             prompt_sent=r.n_prompt, prompt_reported=u.get("prompt_tokens"),
             out_reported=u.get("completion_tokens"), chunks=len(r.chunk_t),
             counted_in_tokens=m.get("counted_in_tokens"), abandoned=r.abandoned, error=r.error)
    if zero is not None:
        d["pass_loose"], d["pass_tight"] = passes(r, zero, "loose"), passes(r, zero, "tight")
    if keep_series:
        d["chunk_t"] = [round(t - r.t_sched, 5) for t in r.chunk_t]
        d["chunk_tok"] = r.chunk_tok
    if extra:
        d.update(extra)
    return d


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    return xs[min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))]


# ---------------------------------------------------------------- building blocks
def pick_tier(mix, rng):
    x, acc = rng.random(), 0.0
    for share, label, out in mix:
        acc += share
        if x <= acc:
            return label, out
    return mix[-1][1], mix[-1][2]


def launch(sender, reqs, rng_seed):
    """Starts one thread per request shortly before its scheduled time. Returns the threads."""
    threads = []

    def runner():
        for r in reqs:
            lead = 1.5 if r.n_prompt > 20000 else 0.4
            d = r.t_sched - lead - now()
            if d > 0:
                time.sleep(d)
            t = threading.Thread(target=sender.send, args=(r, random.Random(rng_seed * 1000003 + r.i)), daemon=True)
            t.start()
            threads.append(t)

    th = threading.Thread(target=runner, daemon=True)
    th.start()
    return th, threads


def cancel(reqs):
    n = 0
    for r in reqs:
        if r.t_done is None and r.conn is not None:
            r.error = "not finished when the wait ended (connection closed by the client)"
            try:
                if r.conn.sock is not None:
                    r.conn.sock.close()
                n += 1
            except Exception:
                pass
    return n


def zero_load(a, sender, tiers, outdir, n, overhead):
    """Each tier alone, n requests one after another. Returns {tier: medians}."""
    zero, lines = {}, []
    for label, out in tiers:
        key = f"{label}/{out}"
        rs = []
        for j in range(n):
            r = Req(j, label, out, label - out - overhead, now() + 0.5, "zero-load")
            sender.send(r, random.Random(a.seed * 7919 + label * 31 + out * 17 + j))
            rs.append(r)
            lines.append(req_line(r, None, keep_series=(j == 0)))
        ms = [measures(r) for r in rs]
        good = [m for m, r in zip(ms, rs) if m is not None and m["n_out"] == out]
        if len(good) < max(2, n // 2 + 1):
            zero[key] = dict(ok=False, n_ok=len(good), error=next((r.error for r in rs if r.error), "wrong output length"))
            log(f"zero-load {key}: FAILED ({zero[key]['error']})")
            continue
        cold = None
        if (getattr(a, "shared_prefix", 0.0) or 0.0) > 0:
            # Amendment 3, C-3: the first request of a tier finds nothing cached (cold); the later ones
            # find the shared prefix (warm). They are reported separately; the target uses the warm value.
            m0 = ms[0] if ms[0] is not None and ms[0]["n_out"] == out else None
            cold = None if m0 is None else dict(ttft=m0["ttft"], tpot=m0["tpot"], e2e=m0["e2e"])
            warm = [m for m, r in list(zip(ms, rs))[1:] if m is not None and m["n_out"] == out]
            if len(warm) >= 2:
                good = warm
        zero[key] = dict(ok=True, n_ok=len(good), ttft0=statistics.median(m["ttft"] for m in good),
                         tpot0=statistics.median(m["tpot"] for m in good),
                         e2e0=statistics.median(m["e2e"] for m in good), cold=cold,
                         prompt_reported=(rs[0].usage or {}).get("prompt_tokens"),
                         counted_in_tokens=all(m["counted_in_tokens"] for m in good))
        log(f"zero-load {key}: first token {zero[key]['ttft0']:.3f} s, {zero[key]['tpot0'] * 1e3:.1f} ms per token, "
            f"whole request {zero[key]['e2e0']:.2f} s")
    with open(os.path.join(outdir, "zero_load_requests.jsonl"), "a") as f:
        for d in lines:
            f.write(json.dumps(d) + "\n")
    return zero


def first_token_deadline(t_sched, label, out, zero):
    """A request with no first token by this time has already missed the loose setting; the client
    gives it up then (PROTOCOL_V2 section 4), as a caller with a deadline would."""
    return t_sched + SETTINGS["loose"][0] * zero[f"{label}/{out}"]["ttft0"]


def drain_limit(mix, zero):
    """After this long past the last arrival, an unfinished request has already missed the loose
    setting, so waiting longer cannot change the score."""
    return max(SETTINGS["loose"][0] * zero[f"{l}/{o}"]["ttft0"] + o * SETTINGS["loose"][1] for _, l, o in mix) + 10.0


def run_window(rate, cfg):
    """Scored window in seconds: arrivals_target / rate, between win_min and win_max; stretched
    past win_max (up to win_hard_max) when a slow rate would otherwise bring too few arrivals."""
    w = min(cfg["win_max"], max(cfg["win_min"], cfg["arrivals_target"] / rate))
    return min(cfg["win_hard_max"], max(w, 1.3 * cfg["min_arrivals"] / rate))


def rate_run(a, sender, mix, rate, zero, cfg, rundir, seed, overhead):
    """One fixed-rate run. Arrivals are Poisson at `rate` for warm-up + window seconds."""
    os.makedirs(rundir, exist_ok=True)
    rng = random.Random(seed)
    e2e0 = max(zero[f"{l}/{o}"]["e2e0"] for _, l, o in mix)
    warm = min(cfg["warm_max"], max(cfg["warm_min"], 3 * e2e0))
    window = run_window(rate, cfg)
    start = now() + 2.0
    reqs, t, i = [], 0.0, 0
    while True:
        t += rng.expovariate(rate)
        if t >= warm + window:
            break
        label, out = pick_tier(mix, rng)
        reqs.append(Req(i, label, out, label - out - overhead, start + t, "window" if t >= warm else "warm-up",
                        first_token_deadline(start + t, label, out, zero)))
        i += 1
    ml = MetricsLog(a)
    ml.start()
    th, threads = launch(sender, reqs, seed)
    th.join()
    limit = start + warm + window + drain_limit(mix, zero)
    inwin = [r for r in reqs if r.phase == "window"]
    while now() < limit and any(r.t_done is None for r in inwin):
        time.sleep(0.25)
    cancelled = cancel(reqs)
    for x in threads:
        x.join(timeout=5)
    idle, gauges = wait_idle(a)
    ml.stop()

    ms = [(r, measures(r)) for r in inwin]
    ok = [(r, m) for r, m in ms if m is not None]
    n = len(inwin)
    res = dict(rate=rate, mix=mix, warm_s=round(warm, 1), window_s=round(window, 1), seed=seed,
               arrivals_window=n, arrivals_warmup=len(reqs) - n,
               offered_rate=round(n / window, 4) if window else None,
               pass_loose=sum(passes(r, zero, "loose") for r in inwin),
               pass_tight=sum(passes(r, zero, "tight") for r in inwin),
               abandoned=sum(1 for r in inwin if r.abandoned),
               errors=sum(1 for r in inwin if r.error and not r.abandoned), cancelled_at_wait_end=cancelled,
               wrong_output_length=sum(1 for r, m in ok if m["n_out"] != r.out),
               not_counted_in_tokens=sum(1 for r, m in ok if not m["counted_in_tokens"]),
               lag_p99=pct([m["lag"] for _, m in ok], 0.99), lag_max=max([m["lag"] for _, m in ok], default=None),
               ttft_p50=pct([m["ttft"] for _, m in ok], 0.5), ttft_p90=pct([m["ttft"] for _, m in ok], 0.9),
               tpot_p50=pct([m["tpot"] for _, m in ok], 0.5), tpot_p90=pct([m["tpot"] for _, m in ok], 0.9),
               in_flight_at_window_start=sum(1 for r in reqs if r.t_sched < start + warm and (r.t_done is None or r.t_done > start + warm)),
               in_flight_at_window_end=sum(1 for r in reqs if r.t_done is None or r.t_done > start + warm + window),
               seconds_until_server_idle=idle, server_gauges_readable=gauges,
               peak_running=max((x[1] or 0 for x in ml.rows), default=None),
               peak_waiting=max((x[2] or 0 for x in ml.rows), default=None),
               peak_kv_usage=max((x[3] or 0 for x in ml.rows), default=None))
    res["attain_loose"] = res["pass_loose"] / n if n else 0.0
    res["attain_tight"] = res["pass_tight"] / n if n else 0.0
    res["delivered_rate_loose"] = round(res["pass_loose"] / window, 4)
    # A run is not valid evidence if the client itself was late or the server never went idle.
    why = []
    if n < cfg["min_arrivals"]:
        why.append(f"only {n} arrivals in the window")
    if res["lag_p99"] is not None and res["lag_p99"] > cfg["lag_limit"]:
        why.append(f"client sent late (99th percentile {res['lag_p99']:.3f} s)")
    if idle is None and gauges:
        why.append("server did not report idle after the run")
    res["valid"], res["invalid_because"] = (not why), why
    with open(os.path.join(rundir, "requests.jsonl"), "w") as f:
        for r in reqs:
            f.write(json.dumps(req_line(r, zero, keep_series=(r.i % 10 == 0))) + "\n")
    with open(os.path.join(rundir, "metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "running", "waiting", "kv_usage"])
        w.writerows(ml.rows)
    with open(os.path.join(rundir, "run.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def capacity_point(a, sender, name, mix, start_rate, zero, cfg, outdir, overhead, seed):
    """Fixed-rate runs until a passing and a failing rate are within cfg['ratio'] of each other."""
    pdir = os.path.join(outdir, "points", name)
    os.makedirs(pdir, exist_ok=True)
    lo = hi = None
    floor = cfg.get("rate_floor") or 0.0        # Amendment 3, M-4: a search does not go below this rate
    at_floor = False
    rate, runs, invalid, out_of_time = max(start_rate, floor), [], 0, False
    while len(runs) < cfg["max_runs"]:
        k = len(runs)
        left = minutes_left()
        if left is not None and left < a.reserve_minutes:
            out_of_time = True
            break
        res = rate_run(a, sender, mix, rate, zero, cfg, os.path.join(pdir, f"run_{k:02d}"), seed + k, overhead)
        res["run"] = k
        runs.append(res)
        ok = res["attain_loose"] >= ATTAIN
        log(f"{name} run {k}: {rate:.4g} req/s -> {res['attain_loose']:.1%} pass (loose), {res['attain_tight']:.1%} (tight), "
            f"{res['arrivals_window']} arrivals" + ("" if res["valid"] else "  NOT VALID: " + "; ".join(res["invalid_because"])))
        if not res["valid"]:
            invalid += 1
            if invalid <= 1:
                continue                         # repeat this rate once with the next seed
        elif ok:
            lo = rate if lo is None else max(lo, rate)
        else:
            hi = rate if hi is None else min(hi, rate)
        if not res["valid"] and invalid > 1:
            break
        if lo is not None and hi is not None:
            if hi / lo <= cfg["ratio"]:
                break
            rate = math.sqrt(lo * hi)
        elif lo is not None:
            rate = lo * cfg["grow"]
        else:
            rate = hi * cfg["shrink"]
        if floor and rate < floor:
            if hi is not None and hi <= floor * (1 + 1e-9):
                at_floor = True                  # the floor itself failed: "below the rate floor"
                break
            rate = floor
    valid = [r for r in runs if r["valid"]]
    t_pass = [r["rate"] for r in valid if r["attain_tight"] >= ATTAIN]
    t_fail = [r["rate"] for r in valid if r["attain_tight"] < ATTAIN]
    if lo is not None and hi is not None and hi / lo <= cfg["ratio"]:
        status = "bracketed"
    elif out_of_time:
        status = "stopped: the machine's time limit is near"
    elif invalid > 1:
        status = "stopped: two runs were not valid"
    elif at_floor:
        status = "below the rate floor"
    elif lo is None:
        status = "no passing rate found"
    elif hi is None:
        status = "no failing rate found"
    else:
        status = "run limit reached before the bracket closed"
    cap = None
    if lo is not None and hi is not None:
        # Attainment at the highest passing and the lowest failing rate; the 90% crossing is read
        # off the straight line between them (rate on a log scale).
        a_lo = max(r["attain_loose"] for r in valid if r["rate"] == lo)
        a_hi = min(r["attain_loose"] for r in valid if r["rate"] == hi)
        frac = (a_lo - ATTAIN) / (a_lo - a_hi) if a_lo > a_hi else 0.5
        cap = math.exp(math.log(lo) + min(1.0, max(0.0, frac)) * (math.log(hi) - math.log(lo)))
    point = dict(name=name, mix=mix, start_rate=start_rate, status=status, capacity_lo=lo, capacity_hi=hi,
                 capacity=cap, capacity_mid=math.sqrt(lo * hi) if lo is not None and hi is not None else None,
                 tight_highest_passing=max(t_pass) if t_pass else None,
                 tight_lowest_failing=min(t_fail) if t_fail else None,
                 n_runs=len(runs), n_invalid=invalid, seconds=None,
                 runs=[{k: r[k] for k in ("run", "rate", "attain_loose", "attain_tight", "arrivals_window", "valid",
                                           "window_s", "warm_s", "lag_p99", "errors", "peak_running", "peak_waiting")}
                       for r in runs])
    with open(os.path.join(pdir, "point.json"), "w") as f:
        json.dump(point, f, indent=1)
    return point


# ---------------------------------------------------------------- shift run
COSTS = {"1": lambda c, o: c, "2": lambda c, o: c + o, "3a": lambda c, o: c + 4 * o, "3b": lambda c, o: c + 8 * o,
         "5": lambda c, o: c * o + o * (o + 1) / 2, "6": lambda c, o: (c + o) * o}


def mean_cost(rule, mix):
    return sum(share * COSTS[rule](label - out, out) for share, label, out in mix)


def shift_run(a, sender, item, c_a, zero, cfg, outdir, overhead, seed):
    """Mix A for item['t_a'] seconds, then mix B for item['t_b'] seconds, under one policy.
    c_a is the commitment made on mix A (the highest passing rate measured for mix A).
    Policies (PLAN v2, D8):
      static:<rule>  the commitment is held in the rule's unit; after the shift the admitted rate is
                     c_a x mean cost(A) / mean cost(B)
      tier-aware     admitted rate after the shift = c_a x model(B) / model(A)   (model values from the plan)
      feedback       every interval: +3% if at most 10% of finished requests missed, otherwise -15%
      trust          as tier-aware, times a weight w; every interval w <- 0.8 w + 0.2 [ delivered within
                     15% of what was admitted ]   (filed spec, Eq. 17 and 19). "Delivered" = the share
                     of the interval's finished requests that met the loose setting. The client cannot
                     deliver more than it admits, so only shortfalls can leave the tolerance here.
    """
    name, policy = item["name"], item["policy"]
    sdir = os.path.join(outdir, "shifts", name)
    os.makedirs(sdir, exist_ok=True)
    mix_a, mix_b, step = item["mix_a"], item["mix_b"], cfg["interval"]
    n_a, n_b = int(item["t_a"] // step), int(item["t_b"] // step)
    rng = random.Random(seed)
    model_ratio = item.get("model_b_over_a")
    lead = 2.0                                  # decisions are taken this long before an interval starts
    w, rate = 1.0, c_a
    start = now() + lead + 0.5
    reqs, rows, i = [], [], 0
    ml = MetricsLog(a)
    ml.start()
    threads_all = []

    def finished_between(t_from, t_to):
        done = [r for r in reqs if r.t_done is not None and t_from <= r.t_done < t_to]
        return done, sum(passes(r, zero, "loose") for r in done)

    for k in range(n_a + n_b + 1):
        d_k = start + k * step - lead           # decision time for interval k
        wait = d_k - now()
        if wait > 0:
            time.sleep(wait)
        if k > 0:                               # what the previous interval delivered
            done, n_pass = finished_between(d_k - step, d_k)
            prev = rows[-1]
            miss = 1 - n_pass / len(done) if done else None
            delivered = n_pass / step
            prev.update(finished=len(done), passed=n_pass, miss_share=miss, delivered_rate=round(delivered, 5))
            log(f"{name} interval {k - 1} ({prev['phase']}): admitted {prev['admitted_rate']:.4g} req/s, "
                f"finished {len(done)}, passed {n_pass}" + (f", w {prev['weight']:.3f}" if policy == "trust" else ""))
            # The first interval only fills the system, so no decision is taken on it.
            if k > 1 and len(done) >= cfg["min_finished"]:
                if policy == "feedback":
                    rate = rate * (1.03 if miss <= 0.10 else 0.85)
                if policy == "trust":
                    w = 0.8 * w + 0.2 * (1.0 if miss <= 0.15 else 0.0)
        if k == n_a + n_b:
            break
        mix = mix_a if k < n_a else mix_b
        if policy.startswith("static:"):
            rate = c_a if k < n_a else c_a * mean_cost(policy[7:], mix_a) / mean_cost(policy[7:], mix_b)
        elif policy == "tier-aware":
            rate = c_a if k < n_a else c_a * model_ratio
        elif policy == "trust":
            rate = w * (c_a if k < n_a else c_a * model_ratio)
        elif policy != "feedback":
            raise SystemExit(f"unknown policy {policy}")
        t0, t, batch = start + k * step, 0.0, []
        while True:
            t += rng.expovariate(rate)
            if t >= step:
                break
            label, out = pick_tier(mix, rng)
            batch.append(Req(i, label, out, label - out - overhead, t0 + t, "A" if k < n_a else "B",
                             first_token_deadline(t0 + t, label, out, zero)))
            i += 1
        reqs.extend(batch)
        th, threads = launch(sender, batch, seed + k)
        threads_all.append((th, threads))
        rows.append(dict(interval=k, phase="A" if k < n_a else "B", admitted_rate=round(rate, 5), promised=round(rate, 5),
                         weight=round(w, 4), arrivals=len(batch), finished=None, passed=None, miss_share=None,
                         delivered_rate=None))
    limit = now() + drain_limit(mix_b, zero)
    while now() < limit and any(r.t_done is None for r in reqs):
        time.sleep(0.25)
    cancelled = cancel(reqs)
    for th, threads in threads_all:
        th.join(timeout=5)
        for x in threads:
            x.join(timeout=5)
    idle, gauges = wait_idle(a)
    ml.stop()
    res = dict(name=name, policy=policy, commitment_on_mix_a=c_a, mix_a=mix_a, mix_b=mix_b, interval_s=step,
               intervals_a=n_a, intervals_b=n_b, seed=seed, cancelled_at_wait_end=cancelled,
               seconds_until_server_idle=idle, server_gauges_readable=gauges, lag_p99=pct([m["lag"] for m in (measures(r) for r in reqs) if m], 0.99),
               abandoned=sum(1 for r in reqs if r.abandoned),
               errors=sum(1 for r in reqs if r.error and not r.abandoned))
    for ph in ("A", "B"):
        rs = [r for r in reqs if r.phase == ph]
        res[f"arrivals_{ph}"] = len(rs)
        res[f"attain_loose_{ph}"] = sum(passes(r, zero, "loose") for r in rs) / len(rs) if rs else None
        res[f"attain_tight_{ph}"] = sum(passes(r, zero, "tight") for r in rs) / len(rs) if rs else None
    with open(os.path.join(sdir, "intervals.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with open(os.path.join(sdir, "requests.jsonl"), "w") as f:
        for r in reqs:
            f.write(json.dumps(req_line(r, zero, keep_series=(r.i % 20 == 0))) + "\n")
    with open(os.path.join(sdir, "metrics.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["t", "running", "waiting", "kv_usage"])
        wr.writerows(ml.rows)
    with open(os.path.join(sdir, "shift.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


# ---------------------------------------------------------------- plan runner
def minutes_left():
    """Minutes until the machine turns itself off, or None if no shutdown is scheduled."""
    try:
        for line in open("/run/systemd/shutdown/scheduled"):
            if line.startswith("USEC="):
                return int(line[5:]) / 1e6 / 60 - time.time() / 60
    except Exception:
        pass
    return None


def estimate_minutes(item, zero, cfg, scale):
    if item["type"] == "gate":
        return 0.0
    if item["type"] == "shift":
        return (item["t_a"] + item["t_b"]) / 60 + 3
    mix = item["mix"]
    e2e0 = max(zero.get(f"{l}/{o}", {}).get("e2e0", 30) for _, l, o in mix)
    rate = max(1e-6, cfg.get("rate_floor") or 0.0, item.get("start_rate") or scale * item["model_rate"])
    per_run = min(cfg["warm_max"], max(cfg["warm_min"], 3 * e2e0)) + run_window(rate, cfg) + 20
    return item.get("est_runs", cfg.get("est_runs", 4.5)) * per_run / 60


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", ""))
    ap.add_argument("--model", required=True, help="model name exactly as served")
    ap.add_argument("--gpu-label", required=True)
    ap.add_argument("--kv-tokens", type=int, required=True, help="the number in the server log line 'GPU KV cache size: N tokens'")
    ap.add_argument("--plan", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--token-lo", type=int, default=1000)
    ap.add_argument("--token-hi", type=int, default=100000)
    ap.add_argument("--request-timeout", type=float, default=3600)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--shared-prefix", type=float, default=0.0,
                    help="share of each prompt that is one fixed text per tier (0 = every prompt unique, as in PROTOCOL_V2)")
    ap.add_argument("--smoke", action="store_true", help="first tier of the plan only: zero-load and one short fixed-rate run")
    ap.add_argument("--reserve-minutes", type=float, default=25, help="time kept free before the machine's shutdown for collecting")
    a = ap.parse_args()

    plan = json.load(open(a.plan))
    cfg = plan["settings"]
    if os.path.exists(a.outdir) and os.listdir(a.outdir):
        raise SystemExit(f"STOP: {a.outdir} already holds files. Measured data is never overwritten.")
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(plan, open(os.path.join(a.outdir, "plan.json"), "w"), indent=1)
    env = dict(args={k: v for k, v in vars(a).items() if k != "api_key"}, started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               script="v2_measure", settings=SETTINGS, attain=ATTAIN)
    try:
        env["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:
        env["nvidia_smi"] = f"unavailable: {e}"
    try:
        env["models_endpoint"] = json.loads(http_get(a, "/v1/models")[1])
    except Exception as e:
        env["models_endpoint"] = f"unavailable: {e}"
    env["metrics_at_start"] = read_metrics(a)
    sender = Sender(a)

    # How many tokens the server adds to a token-id prompt (0 or 1). Prompts are shortened by that
    # many so that the server's own count equals label - out.
    tiers = []
    for it in plan["items"]:
        if it["type"] == "gate":
            continue
        for m in ([it["mix"]] if it["type"] == "capacity" else [it["mix_a"], it["mix_b"]]):
            for _, l, o in m:
                if (l, o) not in tiers:
                    tiers.append((l, o))
    tiers.sort()
    if a.smoke:
        tiers = tiers[:1]
    l0, o0 = tiers[0]
    probe = Req(0, l0, o0, l0 - o0, now() + 0.5, "probe")
    sender.send(probe, random.Random(a.seed))
    rep = (probe.usage or {}).get("prompt_tokens")
    if probe.error or rep is None:
        raise SystemExit(f"STOP: the first request failed ({probe.error or 'no token counts in the reply'}).")
    overhead = rep - probe.n_prompt
    if overhead not in (0, 1, 2):
        raise SystemExit(f"STOP: sent {probe.n_prompt} prompt tokens but the server counted {rep}.")
    env["prompt_overhead_tokens"] = overhead
    json.dump(env, open(os.path.join(a.outdir, "env.json"), "w"), indent=1)
    log(f"server adds {overhead} token(s) to each prompt; prompts are shortened by that many")

    zero = zero_load(a, sender, tiers, a.outdir, 3 if a.smoke else cfg["zero_n"], overhead)
    json.dump(zero, open(os.path.join(a.outdir, "zero_load.json"), "w"), indent=1)
    progress = dict(items_total=len(plan["items"]), items=[], state="running")

    def save():
        json.dump(progress, open(os.path.join(a.outdir, "progress.json"), "w"), indent=1)

    if a.smoke:
        key = f"{l0}/{o0}"
        if not zero[key].get("ok"):
            raise SystemExit("STOP: zero-load failed in the smoke test.")
        c = dict(cfg, warm_min=10, win_min=20, win_max=20, arrivals_target=1, min_arrivals=5)
        rate = 0.25 * next((it["model_rate"] for it in plan["items"]
                            if it["type"] == "capacity" and len(it["mix"]) == 1 and it["mix"][0][1:] == [l0, o0]), 4.0)
        res = rate_run(a, sender, [[1.0, l0, o0]], rate, zero, c, os.path.join(a.outdir, "smoke_run"), a.seed, overhead)
        log(f"smoke run at {rate:.3g} req/s: {res['attain_loose']:.1%} pass, {res['arrivals_window']} arrivals")
        progress["state"] = "smoke finished"
        save()
        print("done:", a.outdir, flush=True)
        return

    # Start scales are kept per group of items (single tiers, mixes): they only steer where a
    # search starts. Without "group" in the plan everything is one group, as in the pilot.
    points, scales, ratios_by = {}, dict(cfg.get("start_scale_by_group", {})), {}
    stopped = None
    for n, it in enumerate(plan["items"]):
        entry = dict(name=it["name"], type=it["type"], started_s=round(now(), 1))
        progress["items"].append(entry)
        if it["type"] == "gate":
            # Amendment 3, M-5: the repeats of one point must agree before anything else is measured.
            mids = [(points.get(k) or {}).get("capacity_mid") for k in it["of"]]
            if any(v is None for v in mids):
                spread = None
            else:
                spread = (max(mids) - min(mids)) / (sum(mids) / len(mids))
            ok = spread is not None and spread <= it["limit"]
            entry.update(state="finished", status="passed" if ok else "FAILED", spread=spread, values=mids, limit=it["limit"])
            log(f"item {n + 1}/{len(plan['items'])} {it['name']}: repeats {mids}, spread "
                + ("not available" if spread is None else f"{spread:.1%}") + f", limit {it['limit']:.0%}: " + ("passed" if ok else "FAILED"))
            save()
            if not ok:
                stopped = f"stopped: {it['name']} failed"
                break
            continue
        group = it.get("group", "single")
        scale = scales.get(group, cfg["start_scale"])
        ratios = ratios_by.setdefault(group, [])
        need = [f"{l}/{o}" for m in ([it["mix"]] if it["type"] == "capacity" else [it["mix_a"], it["mix_b"]]) for _, l, o in m]
        bad = [k for k in need if not zero.get(k, {}).get("ok")]
        left, est = minutes_left(), estimate_minutes(it, zero, cfg, scale)
        if bad:
            entry.update(state="skipped", why=f"zero-load failed for {bad}")
        elif left is not None and left - a.reserve_minutes < est:
            entry.update(state="skipped", why=f"time limit: {left:.0f} minutes left, item estimated at {est:.0f}")
        elif it["type"] == "capacity":
            t = now()
            start_rate = it.get("start_rate") or scale * it["model_rate"]   # "start_rate": a start chosen in the plan
            p = capacity_point(a, sender, it["name"], it["mix"], start_rate, zero, cfg, a.outdir, overhead, a.seed + 1000 * (n + 1))
            p["seconds"] = round(now() - t, 1)
            json.dump(p, open(os.path.join(a.outdir, "points", it["name"], "point.json"), "w"), indent=1)
            points[it["name"]] = p
            entry.update(state="finished", status=p["status"], capacity=p["capacity"], capacity_lo=p["capacity_lo"],
                         capacity_hi=p["capacity_hi"], n_runs=p["n_runs"], seconds=p["seconds"])
            if p["capacity"] and it.get("update_scale", True):
                ratios.append(p["capacity"] / it["model_rate"])
                scale = statistics.median(ratios)       # only steers where the next search starts
                scales[group] = scale
            entry["start_scale_after"] = round(scale, 4)
        else:
            src = points.get(it["commit_from"])
            if not src or src["capacity_lo"] is None:
                entry.update(state="skipped", why=f"no measured capacity for {it['commit_from']}")
            else:
                t = now()
                r = shift_run(a, sender, it, src["capacity_lo"], zero, cfg, a.outdir, overhead, a.seed + 1000 * (n + 1))
                entry.update(state="finished", seconds=round(now() - t, 1), attain_loose_A=r["attain_loose_A"],
                             attain_loose_B=r["attain_loose_B"])
        log(f"item {n + 1}/{len(plan['items'])} {it['name']}: {entry.get('state')} {entry.get('status', entry.get('why', ''))}")
        save()
    progress["state"] = stopped or "finished"
    save()
    with open(os.path.join(a.outdir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "status", "capacity", "capacity_lo", "capacity_hi", "tight_highest_passing",
                    "tight_lowest_failing", "n_runs", "seconds"])
        for p in points.values():
            w.writerow([p[k] for k in ("name", "status", "capacity", "capacity_lo", "capacity_hi",
                                       "tight_highest_passing", "tight_lowest_failing", "n_runs", "seconds")])
    print("done:", a.outdir, flush=True)


if __name__ == "__main__":
    sys.exit(main())
