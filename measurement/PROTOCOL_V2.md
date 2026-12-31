# PROTOCOL_V2 — how PLAN v2 is measured

Status: APPROVED as written by Karthik (chat, 2026-12-21 20:34 ET). He attached one condition: that
the work stays worth publishing. No acceptance can be promised (PLAN_V2.md section 13); the pilot
is the first check of whether the results are strong enough, and the main run waits for it.
Implements PLAN_V2.md sections 3-7 and decisions D5-D8. Client: scripts/v2_measure.py.
Points marked [NEW] are choices this protocol adds; they are listed again in section 12.

## 1. What is measured

For a tier or a mix of tiers on one GPU: the highest steady arrival rate at which at least 90%
of requests meet the latency target ("capacity"). For a shift run: what is delivered within
the target when the mix changes under a stated admission policy.
A tier is label/out: label = prompt + output tokens, out = output tokens.

## 2. Server (fixed, as approved for E1)

`CUDA_VISIBLE_DEVICES=0 vllm serve meta-llama/Llama-3.1-8B --max-model-len 131072
--gpu-memory-utilization 0.90 --max-num-seqs 512 --port 8000`, prefix caching off with
whichever flag the installed version has. One retry with `--max-num-seqs 256` if 512 will not
start. vLLM: the release that installs on the day, version recorded. The engine's own
chunked-prefill settings are left alone and copied from the start-up log. The server's line
"GPU KV cache size: N tokens" is recorded; no N, no run.

## 3. Requests

Completions endpoint, streamed. Prompt = distinct random token ids from 1,000 to 99,999.
Temperature 0. Output length forced to exactly `out` tokens (max_tokens = min_tokens = out,
ignore_eos). The server's running token count is requested on every chunk.
The first request measures how many tokens the server adds to a prompt (0, 1 or 2); prompts
are shortened by that many, so the server's own count is label − out.
All times count from the request's scheduled arrival, so client lateness counts against it.
- First-token time: arrival of the first streamed chunk.
- Time per output token: (last chunk − first chunk) / (tokens after the first chunk), counted
  with the server's token count, not in chunks.

## 4. Latency target (D5) and the first-token deadline

Loose: first token within 5 x the tier's zero-load first-token time, and at most 100 ms per
output token. Tight: 3 x and 50 ms. A request passes a setting only if it meets both parts and
returns exactly `out` tokens.
[NEW] First-token deadline. A request with no first token by its loose first-token bound has
already failed. The client gives it up at that moment (closes the connection) and counts it
as failed, as a caller with a deadline would. Why: without it, a rate slightly above capacity
builds a queue for as long as the run lasts, so the result depends on the run length; with it
the run settles. Consequence, stated in the paper: "capacity" here allows up to 10% of load
to be shed, so it sits somewhat above the rate at which nothing is shed.

## 5. Zero-load run

Each tier alone: 5 requests, one after another. Medians of first-token time, time per output
token and whole-request time. These set the tier's first-token bounds.

## 6. Fixed-rate run

Open-loop Poisson arrivals at rate r; each arrival's tier is drawn from the mix.
- Warm-up, not scored: 3 x the zero-load whole-request time of the mix's longest tier, at
  least 30 s, at most 240 s.
- Window, scored: 200 / r seconds, at least 60 s, at most 300 s in the pilot. At slow rates it is
  stretched, up to 900 s, so that at least 52 arrivals are expected (1.3 x the 40 a valid run needs).
- After the last arrival the client waits for the window's requests, at most
  (5 x zero-load first-token time + out x 0.1 s + 10 s); whatever is still open is closed and
  failed. Then it waits until the server reports nothing running or waiting (at most 180 s).
Attainment = requests of the window that pass / arrivals in the window.
A run is not valid if the window has fewer than 40 arrivals, if the client sent late (99th
percentile above 0.1 s), or if the server did not report idle afterwards. A run that is not
valid is repeated once; two in one search stop that search.

## 7. Capacity point

[NEW] Search rule. First rate = scale x the model's rate for the tier. A passing run is
followed by 1.3 x the rate, a failing run by 0.6 x; once one passing and one failing rate
exist, the next rate is their geometric mean. The search ends when the lowest failing rate is
within 15% of the highest passing rate, or after 8 runs.
Reported: the highest passing rate, the lowest failing rate, and "capacity" = the rate at which
attainment crosses 90%, read off the straight line between those two runs (rate on a log scale).
The tight setting is read from the same runs (highest rate that passed it, lowest that failed).
`scale` starts at 0.5 and then follows the median of measured / model over the single-tier
points already finished. It only decides where a search starts.
Random seeds are fixed (base 20261221).

## 8. Shift run and policies (D7, D8)

Mix A for t_a seconds, then mix B for t_b seconds, in 60 s intervals, open-loop.
Commitment c_A = the highest passing rate measured for mix A.
- Static commitments (rules 1-6, 10, tier-aware): not run. Their admitted rate after the
  shift follows from c_A and the rule; it is compared with the measured capacity of mix B.
- Feedback tracker (d): starts at c_A. After each interval: +3% if at most 10% of the requests
  that finished in it missed the loose setting, otherwise −15%.
- Trust weight (e): admitted rate = w x c_A before the shift, w x c_A x model(B)/model(A)
  after it; w starts at 1; after each interval w <- 0.8 w + 0.2 x [at most 15% of the requests
  that finished in it missed]. Model = version 7a (M6 as approved) in the pilot.
[NEW] Both use the same signal (share of an interval's finished requests that missed), take no
decision on the first interval, and none on an interval with fewer than 10 finished requests.
The client cannot deliver more than it admits, so only shortfalls leave the tolerance.

## 9. Pilot (gate G2) on the H100

In this order; the run skips what cannot finish before the machine's time limit.
1. Zero-load for every tier used.
2. Capacity: 2,048/256; 8,192/1,024; 32,768/256; 65,536/64.
3. Capacity again, twice: 2,048/256 (repeats).
4. Capacity of mix A (90% 2,048/256 + 10% 32,768/256) and of mix B (the same contexts with
   1,024 output tokens): the output-length shift S1.
5. Shift run A -> B, 5 min + 8 min, once with the feedback tracker and once with the trust
   weight.
Time: about 2.5 to 3 hours of measurement (estimate), machine limit 4 hours, last 25 minutes
kept for collecting. Smoke test first: the shortest tier, three requests alone and one
20-second run at a quarter of the predicted rate.
Stop rule (PLAN_V2 section 8): Claude reports the pilot to Karthik before any main run.

## 10. What comes back

env.json, plan.json, zero_load.json, zero_load_requests.jsonl, progress.json, summary.csv;
per capacity point: point.json and, per run, run.json, requests.jsonl (every request; the
full chunk series for one request in ten), metrics.csv (server gauges every 2 s);
per shift run: shift.json, intervals.csv, requests.jsonl, metrics.csv;
server log, start-up lines, vLLM and package versions, GPU and CPU telemetry, checksums.

## 11. Mechanical check

scripts/v2_check.py compares the output with fixed rules (every search bracketed, runs valid,
request errors at most 2%, output lengths right, server's prompt count equal to label − out,
token counts present) and prints PASS or FLAGS. It interprets nothing.

## 12. Choices added by this protocol

a. The first-token deadline (section 4).
b. The search rule and "capacity" as the interpolated 90% crossing inside the bracket (section 7).
c. Run lengths (section 6). Confirmed or revised after the pilot; everything else stays.
d. The signal used by the two adaptive policies (section 8).
e. The pilot's contents and order (section 9).

## 13. Tested and not tested

Tested against a stand-in server with known timing: the whole plan runs, searches bracket,
added prompt tokens and merged chunks are handled, the deadline and both policies act.
The package's own steps were run end to end against stand-ins for AWS, SSH, the GPU tools and vLLM.
Not tested: a real GPU, a real vLLM server, a real AWS account.
