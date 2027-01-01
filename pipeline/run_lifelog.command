#!/bin/zsh

# ============================================================================
# Double-click this file to open the LifeLog control panel in your browser.
#
#   ./run_lifelog.command          control panel
#   ./run_lifelog.command --cli    same actions in the terminal
#                                  (options are passed on, e.g. --cli --help)
# ============================================================================

cd "$(dirname "$0")" || exit 1

PYTHON="$HOME/.pyenv/versions/lifelog_pipeline/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "The Python environment 'lifelog_pipeline' is missing. Create it with:"
  echo "  pyenv virtualenv 3.11.3 lifelog_pipeline"
  echo "  $PYTHON -m pip install -r requirements.txt"
  read -k 1 "?Press any key to close this window..."
  exit 1
fi

# Only this project: other projects on PYTHONPATH must not interfere
export PYTHONPATH="$PWD"
export PYTHONWARNINGS="ignore::FutureWarning"

if [[ "$1" == "--cli" ]]; then
  shift
  exec "$PYTHON" src/process_exports.py "$@"
fi

"$PYTHON" -m src.app.server "$@"
code=$?
if [[ $code -ne 0 && $code -ne 130 ]]; then
  read -k 1 "?The control panel stopped with an error. Press any key to close this window..."
fi
