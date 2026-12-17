set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$HOME/h3-ane-mlx"
py="$HOME/Library/Application Support/Phosphene/app/v5.2.14/minimax-h3-mlx/.venv/bin/python"
script=$1
shift
"$py" -B -u "$script" "$@" > "$2.log" 2>&1 || { tail -c 1100 "$2.log";exit 1; }
tail -c 790 "$2.log"
