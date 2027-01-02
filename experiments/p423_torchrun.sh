#!/usr/bin/env bash
# Record the true trainer status before the upstream launcher pipes output to tee.
set -eu
umask 077
[[ "$CUDA_VISIBLE_DEVICES" == 3,6,7 && ! -e "$P423_RUN/torchrun.rc" ]]
code=0
"$P423_TORCHRUN" "$@" || code=$?
printf '%s\n' "$code" > "$P423_RUN/torchrun.rc.tmp"
mv "$P423_RUN/torchrun.rc.tmp" "$P423_RUN/torchrun.rc"
exit "$code"
