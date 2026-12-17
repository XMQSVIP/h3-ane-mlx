set -eu
dir="$(dirname "$0")"
f="$dir/$3.hist"
/usr/bin/log show --style compact --start "2026-12-17 $1" --end "2026-12-17 $2" --predicate '(process == "ANECompilerService" AND (eventMessage CONTAINS "compilation of network from file" OR eventMessage CONTAINS "size 100700480,")) OR (process == "aned" AND eventMessage CONTAINS "ANE_ProgramCreate, input buffer count: 1, output buffer count: 1")' | awk '/Start of compilation/{print $2,"start"} /End of compilation/{print $2,"end"} /size 100700480,/{print $2,"weight"} /ProgramCreate/{print $2,"model"}' > "$f"
echo "$3";awk '{n[$2]++}END{for(k in n)print k,n[k]}' "$f";head -1 "$f";tail -1 "$f"
