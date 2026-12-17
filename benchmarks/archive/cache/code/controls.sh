set -eu
cd "$(dirname "$0")"
for i in {1..140};do test ! -f C2.json || break;sleep 1;done
test -f C2.json
sleep 4
bash run.sh controlled.py "$1" A2 auto
python3 events.py A2
bash run.sh controlled.py "$1" D1 reuse_vae
python3 events.py D1
