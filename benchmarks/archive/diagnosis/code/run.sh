set -eu
cd "$HOME/h3-ane-mlx"
probe="$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD"
engine="$HOME/Library/Application Support/Phosphene/app/v5.2.14/minimax-h3-mlx/.venv/bin/python"
"$engine" -Bu "$probe/probe.py" "$1" "$2" "$3" "${4:-}" > "$probe/$1.log" 2>&1 || { tail -c 1000 "$probe/$1.log"; exit 1; }
tail -1 "$probe/$1.log" |cut -c1-195
