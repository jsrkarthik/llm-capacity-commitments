#!/usr/bin/env bash
# Rebuilds every number, table and figure of the paper from the run archives.
# Needs: bash, tar, Python 3.10+ with numpy, scipy and matplotlib; pdflatex for the PDF.
set -euo pipefail
cd "$(dirname "$0")"
(cd archives && sha256sum -c SHA256SUMS)
for pair in A:L1 B:L2a C:L2b D:H1; do
  run=${pair%%:*}; dir=${pair#*:}
  mkdir -p "data/$dir"
  tar xzf archives/run${run}_*.tar.gz -C "data/$dir"
done
mkdir -p tables fig
python3 scripts/pool.py data results.json
python3 scripts/mechanism.py   # -> mechanism.json
python3 scripts/abandon.py
python3 scripts/tables.py      # -> tables/*.tex
python3 scripts/figs.py        # -> fig/*.pdf
cp -r tables fig paper/
if command -v pdflatex >/dev/null; then (cd paper && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null && echo "paper/main.pdf written"); fi
