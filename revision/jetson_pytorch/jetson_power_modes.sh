#!/bin/bash
# Power-mode study. Runs the per-iteration sweep and the time-to-eta sweep
# in each nvpmodel mode given on the command line, e.g.:
#   sudo nvpmodel -q --verbose        # list the mode ids on this board/JetPack
#   ./jetson_power_modes.sh 1 0       # e.g. 7 W and 15 W on Orin Nano (check the ids!)
# MAXN SUPER is already measured. Expected time: about 1 h per mode.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); cd "${SB_REPO:-$PWD}"
for m in "$@"; do
  sudo nvpmodel -m "$m"; sleep 5; sudo jetson_clocks; sleep 5
  nvpmodel -q > "power_mode_${m}_info.txt"
  python3 results/benchmark_results/sync_fix/locked_periter.py "periter_mode${m}.csv"
  python3 "$HERE/jetson_tts_eta.py" "tts_eta_mode${m}.csv"
done
echo "Restore MAXN SUPER afterwards with: sudo nvpmodel -m <its id>"
