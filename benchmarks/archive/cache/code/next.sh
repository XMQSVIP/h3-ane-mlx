set -eu
cd "$(dirname "$0")"
for i in {1..55}; do test ! -f A1.json || break;sleep 1;done
test -s A1.json;python3 -B -c 'import json;assert json.load(open("A1.json"))["matched"]==120'
sleep 1
python3 events.py A1
bash run.sh decode_probe.py "$1" B1 7
python3 events.py B1
