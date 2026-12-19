#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
for home in "${ASCEND_HOME_PATH:-}" /usr/local/Ascend/cann-9.1.0 /usr/local/Ascend/ascend-toolkit/latest /home/judge/Ascend/cann-9.1.0; do
  [[ -n "$home" && -d "$home/include" ]] || continue
  export ASCEND_HOME_PATH="$home"
  for envfile in "$home/set_env.sh" "$home/../set_env.sh" "$home/bin/setenv.bash"; do
    if [[ -f "$envfile" ]]; then source "$envfile"; break; fi
  done
  break
done
export PATH="$ASCEND_HOME_PATH/aarch64-linux/bin:$PATH"
export PYTHONUTF8=1
exec python3 run_stage2.py "$@"
