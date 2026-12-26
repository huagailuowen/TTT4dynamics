#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
config="$repo_root/configs/libero_plus_push_box_15background_object_combinations_preview_2026-08-05_hai-machine.json"
collector="$repo_root/scripts/collect_libero_plus_push_box_official_assets_full_trajectory_preview_lerobot_2026-07-18_hai-machine.py"
compat_runner="$repo_root/scripts/run_libero_plus_without_optional_magickwand_2026-08-05_hai-machine.py"
output_root="$repo_root/outputs/pushbox/libero_plus_15background_object_combinations_preview_2026-08-05_hai-machine"

python_bin=""
for candidate in \
    "$repo_root/.venv/bin/python" \
    "$repo_root/../LIBERO-plus/.venv/bin/python" \
    "$repo_root/../LIBERO/.venv/bin/python"; do
    if [[ -x "$candidate" ]]; then
        python_bin="$candidate"
        break
    fi
done
if [[ -z "$python_bin" ]]; then
    echo "No compatible project Python found" >&2
    exit 1
fi

if [[ "${1:-}" != "--grid-only" ]]; then
    "$python_bin" "$compat_runner" "$collector" \
        --config "$config" \
        --output-root "$output_root" \
        --overwrite
fi

video_dir="$output_root/hidden_multidirection_lerobot/videos/chunk-000/observation.images.image"
grid_video="$output_root/background_object_combinations_15env_grid_5x3.mp4"
labels=(
    "bg00 classic wood | butter"
    "bg01 brick v1 | cream cheese"
    "bg02 cliff v1 | chocolate pudding"
    "bg03 marble | butter"
    "bg04 tiles v1 | cream cheese"
    "bg05 wood albedo | chocolate pudding"
    "bg06 brick-cardboard | butter"
    "bg07 shadow-denim | cream cheese"
    "bg08 table-marble | chocolate pudding"
    "bg09 brick v2 | butter"
    "bg10 cliff v2 | cream cheese"
    "bg11 cobblestone v1 | chocolate pudding"
    "bg12 cobblestone v2 | butter"
    "bg13 tiles v2 | cream cheese"
    "bg14 wood color | chocolate pudding"
)

ffmpeg_args=(-y)
filter=""
layout=""
for episode in $(seq 0 14); do
    printf -v episode_name 'episode_%06d.mp4' "$episode"
    ffmpeg_args+=(-i "$video_dir/$episode_name")
    escaped_label=${labels[$episode]//|/\|}
    filter+="[$episode:v]drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:text='$escaped_label':x=5:y=5:fontsize=11:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=3[v$episode];"
    column=$((episode % 5))
    row=$((episode / 5))
    layout+="$((column * 224))_$((row * 224))|"
done
layout=${layout%|}
inputs=""
for episode in $(seq 0 14); do
    inputs+="[v$episode]"
done
filter+="${inputs}xstack=inputs=15:layout=${layout}:fill=black[vout]"

ffmpeg "${ffmpeg_args[@]}" \
    -filter_complex "$filter" \
    -map '[vout]' \
    -an \
    -c:v libx264 \
    -crf 18 \
    -preset medium \
    -pix_fmt yuv420p \
    -movflags +faststart \
    "$grid_video"

printf 'Preview root: %s\nGrid video: %s\n' "$output_root" "$grid_video"
