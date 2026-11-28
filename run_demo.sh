#!/usr/bin/env bash
# Start the YESCA Speed Dating demo (Gradio). Opens on http://127.0.0.1:7860
# Needs: .venv with requirements.txt installed, data_processed/pairs.csv (built by src/data.py).
set -e
cd "$(dirname "$0")"
if [ ! -f data_processed/pairs.csv ]; then
  .venv/bin/python src/data.py
fi
exec .venv/bin/python demo/app.py "$@"
