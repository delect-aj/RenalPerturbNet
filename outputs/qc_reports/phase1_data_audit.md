# RenalPerturbNet Phase 1 Data Audit Report

- **Master Schema Rows**: `531,351` (dedup removed: `0`)
- **Chemical Master**: `14,604` unique `inchikey_14` skeletons across `4,506` Butina clusters (Tanimoto <= 0.4)

## Tier Breakdown
| Tier | Samples | Studies | Unique Cell/Donor Parents | Unique Compounds | Non-Cancer Samples | Kidney Samples |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tier1` | 486,380 | 1 | 211 | 11,562 | 45,052 | 0 |
| `tier2a` | 14 | 9 | 3 | 10 | 14 | 14 |
| `tier2b` | 43,889 | 1 | 4 | 5,757 | 43,547 | 43,889 |
| `tier3` | 1,068 | 4 | 189 | 0 | 1,068 | 1,068 |

## Async Extraction Status
- `lincs_l3_dmso_x0_extracted`: `True`
- `lincs_l3_modz_extracted`: `True`
- `kpmp_gse211785_extracted`: `True`
