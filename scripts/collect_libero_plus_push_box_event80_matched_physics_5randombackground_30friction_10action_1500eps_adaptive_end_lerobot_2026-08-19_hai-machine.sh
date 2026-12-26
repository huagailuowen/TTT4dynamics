#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
config="$repo_root/configs/libero_plus_push_box_event80_matched_physics_5randombackground_30friction_10action_1500eps_adaptive_end_2026-08-19_hai-machine.json"
collector="$repo_root/scripts/collect_libero_plus_push_box_event80_matched_physics_adaptive_end_lerobot_2026-08-19_hai-machine.py"
compat_runner="$repo_root/scripts/run_libero_plus_without_optional_magickwand_2026-08-05_hai-machine.py"
output_root="$repo_root/data/pushbox_various_env/libero_plus_push_box_event80_matched_physics_5randombackground_30friction_10action_1500eps_adaptive_end_2026-08-19_hai-machine"
python_bin="$repo_root/.venv/bin/python"

if [[ ! -x "$python_bin" ]]; then
    echo "Missing project Python: $python_bin" >&2
    exit 1
fi
if [[ -e "$output_root" ]]; then
    echo "Refusing to overwrite existing dataset: $output_root" >&2
    exit 1
fi

exec "$python_bin" "$compat_runner" "$collector" \
    --config "$config" \
    --output-root "$output_root" \
    --mode formal \
    --skip-comparison-videos
