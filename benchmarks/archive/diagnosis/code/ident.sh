set -eu
dir="$(dirname "$0")"
f="$dir/$3.ids"
/usr/bin/log show --style compact --start "2026-12-17 $1" --end "2026-12-17 $2" --predicate 'process == "kernel" AND eventMessage CONTAINS "Release vnode" AND eventMessage CONTAINS "machoFilePath=/Library/Caches/com.apple.aned/"'|awk '/model.hwx/{split($0,a,"/");print $2, a[length(a)-2],a[length(a)-1]}' > "$f"
echo "$3";wc -l "$f"
