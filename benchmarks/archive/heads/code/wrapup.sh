set -eu
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
py="$HOME/Library/Application Support/Phosphene/app/v5.2.14/minimax-h3-mlx/.venv/bin/python"
out="$1"
archive="$2"
"$py" -B quality.py "$archive" perhead "$out"
bash media.sh "$out" "$archive" perhead
