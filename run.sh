#!/bin/bash
# Setup lightweight virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt

# Export PYTHONPATH and run
export PYTHONPATH=$PYTHONPATH:$(pwd)
python main.py "$@"