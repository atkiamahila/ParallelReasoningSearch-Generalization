#!/bin/bash
# scripts/dcgm_sampler.sh
# DCGM-based GPU timeline sampler -- replaces nvidia-smi dmon.
#
# Why DCGM over nvidia-smi:
#   nvidia-smi "utilization" only says "was any kernel resident this sample
#   period" -- it saturates at 100% even when SMs are mostly idle. The DCGM
#   profiling fields below give the actual occupancy story needed for the
#   memory-bound vs compute-bound classification:
#     1002 PROF_SM_ACTIVE          fraction of time >=1 warp active per SM
#     1003 PROF_SM_OCCUPANCY       resident warps / max warps
#     1004 PROF_PIPE_TENSOR_ACTIVE tensor-core pipe activity (GEMM-bound?)
#     1005 PROF_DRAM_ACTIVE        DRAM bandwidth activity (memory-bound?)
#     252  DEV_FB_USED             framebuffer used (MB) -- KV footprint
#     155  DEV_POWER_USAGE         watts
#
# Interpretation cheat-sheet:
#   decode-bound rounds:  DRAM_ACTIVE high, TENSOR_ACTIVE low   (memory-bound)
#   prefill-bound rounds: TENSOR_ACTIVE high                    (compute-bound)
#   PRM contention (colocated): both instances' kernels interleave; SM_ACTIVE
#   high while per-request latency inflates.
#
# Usage:
#   ./scripts/dcgm_sampler.sh OUTFILE [INTERVAL_MS] [GPU_IDS]
#   ./scripts/dcgm_sampler.sh runlogs/dcgm_$(date +%Y%m%d_%H%M%S).log 200 0,1
#   kill %1  (or capture $! and kill on job exit)
#
# Polaris note: the DCGM hostengine (nv-hostengine) is normally running on
# compute nodes. If `dcgmi discovery -l` fails, start a user-space engine:
#   nv-hostengine -n &   # terminate it in your job epilogue

set -euo pipefail

OUT="${1:?usage: dcgm_sampler.sh OUTFILE [INTERVAL_MS] [GPU_IDS]}"
INTERVAL_MS="${2:-100}"
GPUS="${3:-}"

FIELDS="1002,1003,1004,1005,252,155"

if ! command -v dcgmi >/dev/null 2>&1; then
    echo "[dcgm_sampler] dcgmi not found -- 'module load' it or check PATH" >&2
    exit 1
fi

if ! dcgmi discovery -l >/dev/null 2>&1; then
    echo "[dcgm_sampler] no hostengine; starting user-space nv-hostengine" >&2
    nv-hostengine -n &
    HOSTENGINE_PID=$!
    trap 'kill $HOSTENGINE_PID 2>/dev/null || true' EXIT
    sleep 2
fi

GPU_FLAG=()
if [[ -n "$GPUS" ]]; then
    GPU_FLAG=(-i "$GPUS")
fi

echo "[dcgm_sampler] fields=$FIELDS interval=${INTERVAL_MS}ms gpus=${GPUS:-all} -> $OUT" >&2
# -d is in milliseconds; dcgmi dmon prints a self-describing header.
# Prefix every line with an epoch timestamp so it joins cleanly against
# the controller's batch_metrics / pipeline arrival timestamps.
exec dcgmi dmon "${GPU_FLAG[@]}" -e "$FIELDS" -d "$INTERVAL_MS" \
    | while IFS= read -r line; do
        printf '%s %s\n' "$(date +%s.%3N)" "$line"
      done > "$OUT"
