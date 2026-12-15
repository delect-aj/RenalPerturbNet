#!/usr/bin/env bash
set -uo pipefail
ARIA=/public/home/dongb/miniforge3/envs/renalperturb/bin/aria2c
RAW=/public/home/dongb/RenalPerturbNet/data/raw
# Wait if an existing aria2c for GSE211785 is still running
while pgrep -f "GSE211785_Susztak_KPMP_SC_SN_ATAC_merged_PostSCVI_final.h5ad.gz" >/dev/null; do
  sleep 15
done
attempt=1
while [ -f "$RAW/kpmp/GSE211785_Susztak_KPMP_SC_SN_ATAC_merged_PostSCVI_final.h5ad.gz.aria2" ] || [ ! -f "$RAW/kpmp/GSE211785_Susztak_KPMP_SC_SN_ATAC_merged_PostSCVI_final.h5ad.gz" ]; do
  echo "[$(date -Iseconds)] GSE211785 retry attempt $attempt..."
  "$ARIA" -c -x 8 -s 8 -k 2M --file-allocation=none --max-tries=10 --retry-wait=5 --timeout=60 --summary-interval=30 \
    -d "$RAW/kpmp" -o GSE211785_Susztak_KPMP_SC_SN_ATAC_merged_PostSCVI_final.h5ad.gz \
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE211nnn/GSE211785/suppl/GSE211785_Susztak_KPMP_SC_SN_ATAC_merged_PostSCVI_final.h5ad.gz" && break
  attempt=$((attempt + 1))
  sleep 10
done
echo "[$(date -Iseconds)] GSE211785_COMPLETE"
