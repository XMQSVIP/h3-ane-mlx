set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$HOME/h3-ane-mlx"
engine="$HOME/Library/Application Support/Phosphene/app/v5.2.14/minimax-h3-mlx/.venv/bin/python"
"$engine" -Bu render.py "$HOME/Library/Caches/h3-history/H3-i2v-5s-20261217" "$1/首帧.png" "$2" > "$2.log" 2>&1 || { tail -c 1284 "$2.log";exit 1; }
tail -c 630 "$2.log"
