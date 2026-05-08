#!/bin/bash

SRC_ROOT="/path/to/muss/Videos/videos_crop_border"
DST_ROOT="/path/to/muss/Videos/videos-16fps"
FRAMERATE=16
FILELIST="/path/to/muss/Videos/videos_crop_border/filelist.txt"

process_one() {
    src="$1"
    rel_path="${src#$SRC_ROOT/}"
    dst="$DST_ROOT/$rel_path"
    dst_dir=$(dirname "$dst")
    mkdir -p "$dst_dir"

    ffmpeg -y -i "$src" \
        -vf "fps=$FRAMERATE" \
        -c:v libx264 \
        -preset medium \
        -crf 18 \
        -pix_fmt yuv420p \
        -map_metadata 0 \
        -movflags +faststart \
        -c:a copy \
        "$dst"
}
export -f process_one
export SRC_ROOT DST_ROOT FRAMERATE

cat "$FILELIST" | parallel -j 48 process_one {}
