#!/usr/bin/env bash
# Starts the vLLM server with the flags PROTOCOL_V2.md fixes (section 2). Poll with: 05_wait.sh server
# The server is confined to GPU 0 with CUDA_VISIBLE_DEVICES=0 (it changes nothing on a one-GPU machine).
# usage: 04_server_start.sh [512|256]     256 only if the server would not start with 512
. "$(dirname "$0")/lib.sh"
venv_on
SEQS="${1:-512}"
case "$SEQS" in 512|256) ;; *) stop "the protocol allows --max-num-seqs 512, or 256 if 512 will not start" ;; esac
case "$(job_state server)" in
  RUNNING) stop "the server is already running" ;;
  NONE) ;;
  *) cp "$JOBS/server.log" "$OUT/server_failed_start_$(date +%s).log" 2>/dev/null || true ;;
esac

# Prefix caching off (PROTOCOL_V2.md section 2), with the off switch this vLLM version lists in its
# own help. No default is assumed: 06_log_lines.sh then reads what the running server reports and
# stops everything unless it says prefix caching is off.
. "$E1/remote/prefix_caching.sh"
H="$OUT/prefix_help.txt"; : > "$H"
for q in "--help=prefix" "--help=all" "--help"; do
  vllm serve "$q" 2>&1 | grep -i -- "prefix" >> "$H" || true
  if grep -q -- "prefix-caching" "$H"; then break; fi
done
if [ "$PREFIX_EXPECT" = "ON" ]; then PFX="$(prefix_on_flag "$H")"; else PFX="$(prefix_off_flag "$H")"; fi
if [ -n "$PFX" ]; then echo "switch passed (this run wants prefix caching $PREFIX_EXPECT): $PFX" >> "$H"
else echo "this version lists no switch for prefix caching $PREFIX_EXPECT; none is passed. The server's own report decides (06_log_lines.sh)." >> "$H"; fi
rm -f "$OUT/prefix_caching.txt"

CMD=(vllm serve "$MODEL" --max-model-len "$MAX_LEN" --gpu-memory-utilization 0.90 --max-num-seqs "$SEQS" --port 8000)
if [ -n "$PFX" ]; then CMD+=("$PFX"); fi
{ printf 'CUDA_VISIBLE_DEVICES=0 '; printf '%s ' "${CMD[@]}"; echo; } > "$OUT/server_cmd.txt"
echo "$SEQS" > "$OUT/max_num_seqs.txt"
say "server command: $(cat "$OUT/server_cmd.txt")"
job_start server env CUDA_VISIBLE_DEVICES=0 "${CMD[@]}"
say "The first start downloads about 16 GB of weights and loads them. Poll: 05_wait.sh server"
