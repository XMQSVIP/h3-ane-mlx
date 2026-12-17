#!/bin/bash
# Local comparison from same-size, lossless RGB frames. No retiming.
set -eu
out="$1"
archive="$2"
variant="$3"
tools="$HOME/Library/Application Support/Phosphene/runtime/bin"
test -f "$out/quality.json"
test ! -e "$out/五秒图生_按头自适应.mp4"
cp "$variant/result.mp4" "$out/五秒图生_按头自适应.mp4"
"$tools/ffmpeg" -nostdin -v error -xerror -n -framerate 24 -i "$archive/cold/Z-source/frame_%05d.png" \
  -framerate 24 -i "$variant/frames/frame_%05d.png" -i "$variant/result.mp4" \
  -filter_complex '[0:v][1:v]hstack=inputs=2:shortest=1[paired]' -map '[paired]' -map '2:a' \
  -c:v libx264 -threads 3 -preset veryfast -crf 14 -pix_fmt yuv420p -c:a copy -movflags +faststart "$out/五秒对照_左原优化右按头.mp4"
"$tools/ffprobe" -v error -count_frames -of compact -show_entries stream=codec_type,width,height,duration,nb_read_frames,avg_frame_rate "$out/五秒对照_左原优化右按头.mp4"
"$tools/ffmpeg" -nostdin -v error -xerror -i "$out/五秒对照_左原优化右按头.mp4" -f null -
