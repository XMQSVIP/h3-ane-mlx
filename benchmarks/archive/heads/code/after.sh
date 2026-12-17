set -eu
cd "$(dirname "$0")"
until test -f perhead/verify.json;do
 if ! pgrep -f 'python -Bu render.py .*/H3-i2v-5s-20261217 .* perhead$' >/dev/null;then echo 'render not active';exit 1;fi
 sleep 3
done
sleep 2
export PYTHONPATH="$HOME/h3-ane-mlx"
engine="$HOME/Library/Application Support/Phosphene/app/v5.2.14/minimax-h3-mlx/.venv/bin/python"
"$engine" -Bu paired.py "$1" > paired.log 2>&1 || { tail -c 850 paired.log; exit 1; }
tail -c 390 paired.log
