set -eu
dir="$(dirname "$0")"
/usr/bin/log show --style compact --start "2026-12-17 $1" --end "2026-12-17 $2" --predicate '(process == "ANECompilerService" AND (eventMessage CONTAINS "compilation of network from file")) OR (process == "aned" AND (eventMessage CONTAINS[c] "cach" OR eventMessage CONTAINS[c] "purge" OR eventMessage CONTAINS[c] "evict"))' > "$dir/$3.txt"
f="$dir/$3.txt"
echo "$3";wc -l "$f";grep -c 'Start of compilation of network' "$f" || true
grep -v 'compilation of network' "$f" |tail -7 |cut -c1-179
