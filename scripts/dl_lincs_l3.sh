#!/usr/bin/env bash
set -uo pipefail
ARIA=/public/home/dongb/miniforge3/envs/renalperturb/bin/aria2c
OUT=/public/home/dongb/RenalPerturbNet/data/raw/lincs2020
mkdir -p "$OUT"

download_with_retry() {
  local url="$1"
  local fname="$2"
  local attempt=1
  while [ $attempt -le 20 ]; do
    echo "[$(date -Iseconds)] Attempt $attempt downloading $fname ..."
    if "$ARIA" -c -x 16 -s 16 -k 4M --file-allocation=none \
      --max-tries=10 --retry-wait=5 --timeout=60 --connect-timeout=20 \
      --console-log-level=notice --summary-interval=30 \
      -d "$OUT" -o "$fname" "$url"; then
      echo "[$(date -Iseconds)] Completed $fname"
      return 0
    fi
    echo "[$(date -Iseconds)] Retry $fname after 10s..."
    attempt=$((attempt + 1))
    sleep 10
  done
  return 1
}

download_with_retry 'https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/instinfo_beta.txt' 'instinfo_beta.txt'
download_with_retry 'https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/level3/level3_beta_ctl_n188708x12328.gctx' 'level3_beta_ctl_n188708x12328.gctx'
download_with_retry 'https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/level3/level3_beta_trt_cp_n1805898x12328.gctx' 'level3_beta_trt_cp_n1805898x12328.gctx'
echo "[$(date -Iseconds)] LINCS2020_L3_COMPLETE"
