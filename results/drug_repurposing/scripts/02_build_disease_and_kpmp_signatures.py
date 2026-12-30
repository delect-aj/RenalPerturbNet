#!/usr/bin/env python3
"""Build full-transcriptome disease signatures (DKD, CKD Fibrosis, LN, FSGS),
5 KPMP cell-type disease signatures + quantile-aligned X0_978 profiles,
and individual human kidney biopsy patient cohorts (GSE142025, GSE211785, GSE139061).
"""

from __future__ import annotations

import gzip
import json
import pathlib
import re
import time
from typing import Dict, List, Optional, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import yaml
from scipy import sparse, stats

ROOT = pathlib.Path('/public/home/dongb/RenalPerturbNet')
OUT_DIR = ROOT / 'results/drug_repurposing'
CACHE_DIR = OUT_DIR / 'cache'
BM2_RAW = pathlib.Path('/public/home/dongb/agent/renalkb/store/annotations/raw/bm2_20261120')
PLAT_DIR = BM2_RAW / 'platforms'
KPMP_PATH = ROOT / 'data/raw/kpmp/kpmp_4cd166f1.h5ad'
PB211_PATH = ROOT / 'data/interim/tier3_renal_baselines/kpmp_gse211785_pseudobulk.h5ad'
ABEDINI_PATH = ROOT / 'data/raw/kpmp/abedini2024_tableS1_donors.parquet'
GTEX_ALIGNED = ROOT / 'data/processed/gse92743_gtex_paired/gse92743_gtex_aligned.npz'
RENAL_MODULES_YAML = pathlib.Path('/public/home/dongb/agent/renalkb/config/renal_modules.yaml')
CORE_GENE_SPACE = ROOT / 'data/processed/lincs_clean/core_gene_space.parquet'
RENCURE_CKPT = ROOT / 'RenCure/outputs/checkpoints'

# HGNC aliases to ensure maximum mapping across L1000 / GTEx / KPMP / GEO / GPS
ALIAS_MAP = {
    'AARS': 'AARS1', 'IARS': 'IARS1', 'KARS': 'KARS1', 'MARS': 'MARS1',
    'QARS': 'QARS1', 'SARS': 'SARS1', 'WARS': 'WARS1', 'YARS': 'YARS1',
    'H2AFX': 'H2AX', 'H2AFZ': 'H2AZ1', 'HIST1H2BK': 'H2BC12', 'HIST2H2BE': 'H2BC21',
    'ACPP': 'ACP3', 'KIAA0100': 'BLTP2', 'CNTD2': 'CCNP', 'FAM183A': 'CFAP144',
    'NDUFA4L2': 'COXFA4L2', 'FAM102A': 'EEIG1', 'FAM189A1': 'ENTREP2', 'C21orf62': 'EPCIP',
    'KIAA0355': 'GARRE1', 'TSTA3': 'GFUS', 'MRVI1': 'IRAG1', 'C5orf38': 'IRX2-DT',
    'SLC9A3R2': 'NHERF2', 'C12orf45': 'NOPCHAP1', 'ARMC4': 'ODAD2', 'MPP5': 'PALS1',
    'SMIM25': 'PELATON', 'C15orf39': 'PRMT2IP', 'SKIV2L': 'SKIC2', 'WDR61': 'SKIC8',
    'MFSD4A': 'SLC60A1', 'SLC66A1L': 'SLC66A1LP', 'MFSD10': 'SLC75A1', 'CXorf21': 'TASL',
    'CTGF': 'CCN2', 'CYR61': 'CCN1', 'NOV': 'CCN3', 'WISP1': 'CCN4',
    'SEPP1': 'SELENOP', 'SEPT2': 'SEPTIN2', 'SEPT7': 'SEPTIN7', 'FAM69A': 'DIPK1A',
    'FAM57A': 'TLCD3A', 'IKBKAP': 'ELP1', 'MKL2': 'MRTFB', 'H3F3B': 'H3-3B',
    'TMEM2': 'CEMIP2', 'TMEM110': 'STIMATE', 'HDGFRP3': 'HDGFL3', 'PVRL1': 'NECTIN1',
    'GPR56': 'ADGRG1', 'GPR110': 'ADGRF1', 'EMR2': 'ADGRE2', 'CD97': 'ADGRE5',
    'KIAA0907': 'KHDC4', 'C2orf47': 'MAIP1', 'HN1L': 'JPT2', 'HN1': 'JPT1',
    'PAK4': 'PAK4', 'C19orf12': 'C19ORF12', 'MGC87042': 'LOC',
}
REV_ALIAS_MAP = {v: k for k, v in ALIAS_MAP.items() if k != v and v != 'LOC'}


def load_hgnc_symbol_norm() -> Dict[str, str]:
    """Build uppercase alias -> canonical symbol map anchored on core_gene_space + renalkb HGNC."""
    norm: Dict[str, str] = {}
    rk_hgnc = pathlib.Path('/public/home/dongb/agent/renalkb/store/annotations/hgnc_aliases.parquet')
    rk_uni = pathlib.Path('/public/home/dongb/agent/renalkb/store/genes/gene_universe.parquet')
    if rk_uni.exists() and rk_hgnc.exists():
        u = pd.read_parquet(rk_uni, columns=['entrez_id', 'symbol'])
        e2s = {str(e): str(s).upper() for e, s in zip(u['entrez_id'], u['symbol'])}
        al = pd.read_parquet(rk_hgnc)
        for a, e in zip(al['alias_lower'], al['entrez_id']):
            if str(e) in e2s:
                norm.setdefault(str(a).upper(), e2s[str(e)])
        for s in e2s.values():
            norm[s] = s
    # Prioritize core_gene_space symbols directly
    cg = pd.read_parquet(CORE_GENE_SPACE, columns=['gene_symbol'])
    for s in cg['gene_symbol'].astype(str):
        su = s.upper()
        norm[su] = su
    for old, new in ALIAS_MAP.items():
        if new.upper() in norm:
            norm[old.upper()] = new.upper()
    return norm


def norm_gene_index(genes: List[str], sym_norm: Dict[str, str]) -> List[str]:
    return [sym_norm.get(str(g).strip().upper(), str(g).strip().upper()) for g in genes]


def parse_series_matrix(path: pathlib.Path) -> Tuple[Dict[str, List[str]], pd.DataFrame, str]:
    tag_lines, table_lines, in_table, plat = [], [], False, ''
    with gzip.open(path, 'rt', encoding='utf-8', errors='replace') as fh:
        for line in fh:
            line = line.rstrip('\n')
            if line.startswith('!Series_platform_id') and not plat:
                plat = line.split('\t')[1].strip().strip('"')
            if line.startswith('!series_matrix_table_begin'):
                in_table = True
                continue
            if line.startswith('!series_matrix_table_end'):
                break
            if in_table:
                table_lines.append(line)
            elif line.startswith('!Sample_characteristics_ch1') or line.startswith('!Sample_source_name_ch1') or line.startswith('!Sample_title'):
                tag_lines.append([v.strip().strip('"') for v in line.split('\t')[1:]])
    table = pd.read_csv(pd.io.common.StringIO('\n'.join(table_lines)), sep='\t', index_col=0, dtype=str, low_memory=False)
    table.columns = [str(c).strip().strip('"') for c in table.columns]
    table.index = [str(i).strip().strip('"') for i in table.index]
    sample_meta = {gsm: [tl[i] for tl in tag_lines if i < len(tl)] for i, gsm in enumerate(table.columns)}
    return sample_meta, table, plat



def load_entrez_to_symbol() -> Dict[str, str]:
    e2s: Dict[str, str] = {}
    rk_uni = pathlib.Path('/public/home/dongb/agent/renalkb/store/genes/gene_universe.parquet')
    if rk_uni.exists():
        u = pd.read_parquet(rk_uni, columns=['entrez_id', 'symbol'])
        for e, s in zip(u['entrez_id'], u['symbol']):
            e2s[str(e).strip()] = str(s).strip().upper()
    gi = ROOT / 'data/raw/annotations/Homo_sapiens.gene_info.gz'
    if gi.exists():
        with gzip.open(gi, 'rt', encoding='utf-8', errors='replace') as fh:
            next(fh)
            for line in fh:
                parts = line.split('	')
                if len(parts) >= 3 and parts[0] == '9606':
                    e2s[parts[1].strip()] = parts[2].strip().upper()
    return e2s

def load_probe_to_symbol(plat: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if plat == 'GPL14663':
        with gzip.open(PLAT_DIR / 'GPL14663_family.soft.gz', 'rt', encoding='utf-8', errors='replace') as fh:
            in_t = False
            for line in fh:
                if line.startswith('!platform_table_begin'):
                    in_t = True; next(fh); continue
                if line.startswith('!platform_table_end'):
                    break
                if in_t:
                    parts = line.rstrip('\n').split('\t')
                    if len(parts) >= 3:
                        s = parts[2].strip().strip('"').split('///')[0].strip().upper()
                        if s and s not in ('NA', 'NAN', 'NONE', '---'):
                            mapping[parts[0].strip()] = s
        return mapping
    annot_p = PLAT_DIR / f'{plat}.annot.gz'
    if annot_p.exists():
        lines, started = [], False
        with gzip.open(annot_p, 'rt', encoding='utf-8', errors='replace') as fh:
            for line in fh:
                if not started:
                    if line.startswith('ID\t'):
                        started = True; lines.append(line)
                    continue
                lines.append(line)
        df = pd.read_csv(pd.io.common.StringIO(''.join(lines)), sep='\t', dtype=str, low_memory=False)
        for pr, sym in zip(df['ID'].astype(str).str.strip(), df['Gene symbol'].fillna('').astype(str).str.strip()):
            s = sym.split('///')[0].strip().upper()
            if s and s not in ('NA', 'NAN', 'NONE', '---'):
                mapping[pr] = s
        return mapping
    soft_p = PLAT_DIR / f'{plat}_family.soft.gz'
    if soft_p.exists():
        e2s_map = load_entrez_to_symbol()
        in_t, header = False, None
        with gzip.open(soft_p, 'rt', encoding='utf-8', errors='replace') as fh:
            for line in fh:
                if line.startswith('!platform_table_begin'):
                    in_t, header = True, None; continue
                if line.startswith('!platform_table_end'):
                    break
                if not in_t:
                    continue
                parts = line.rstrip('\n').split('\t')
                if header is None:
                    header = [h.strip().lower() for h in parts]; continue
                rec = dict(zip(header, parts))
                pr = rec.get('id', '').strip()
                eid = next((rec[c] for c in ('entrez_gene_id', 'gene id', 'entrez gene id') if c in rec), '')
                eid = str(eid or '').strip().split('///')[0].strip()
                sym = next((rec[c] for c in ('gene symbol', 'symbol', 'gene_symbol', 'orf', 'gene_assignment') if c in rec), '')
                if (not sym or sym in ('NA', 'nan', 'None', '---')) and eid and eid in e2s_map:
                    mapping[pr] = e2s_map[eid]
                    continue
                sym = str(sym or '').strip()
                if not pr or not sym or sym in ('NA', 'nan', 'None', '---'):
                    continue
                if '//' in sym and 'gene_assignment' in rec:
                    # Affy gene_assignment format: NM_xxx // SYMBOL // desc
                    segs = [x.strip() for x in sym.split('//')]
                    sym = segs[1] if len(segs) >= 2 else ''
                sym = sym.split('///')[0].strip().upper()
                if sym and sym not in ('NA', 'NAN', 'NONE', '---'):
                    mapping[pr] = sym
        return mapping
    return mapping


def welch_deg_table(mat_gene_x_sample: pd.DataFrame, dis_cols: List[str], ctl_cols: List[str], sym_norm: Dict[str, str], log2_if_raw: bool = True) -> pd.DataFrame:
    df = mat_gene_x_sample[dis_cols + ctl_cols].apply(pd.to_numeric, errors='coerce')
    # Normalize symbols and collapse duplicates by mean variance-weighted / mean
    df.index = norm_gene_index(df.index.tolist(), sym_norm)
    df = df[~df.index.isin(['', 'NA', 'NAN', 'NONE', '---'])]
    df = df.groupby(level=0).mean()
    # Filter genes with too many NaNs
    n_d_ok = df[dis_cols].notna().sum(axis=1)
    n_c_ok = df[ctl_cols].notna().sum(axis=1)
    df = df[(n_d_ok >= max(3, int(0.6 * len(dis_cols)))) & (n_c_ok >= max(3, int(0.6 * len(ctl_cols))))]
    vals = df.to_numpy(dtype=np.float64)
    # Check if linear scale (max > 100)
    mx = np.nanpercentile(vals, 99.5)
    if log2_if_raw and mx > 50.0:
        vals = np.log2(np.clip(vals, 0.0, None) + 1.0)
    nd = len(dis_cols)
    xd, xc = vals[:, :nd], vals[:, nd:]
    md = np.nanmean(xd, axis=1)
    mc = np.nanmean(xc, axis=1)
    lfc = md - mc
    # Welch t-statistic
    sd = np.nanvar(xd, axis=1, ddof=1)
    sc = np.nanvar(xc, axis=1, ddof=1)
    n_d = np.sum(np.isfinite(xd), axis=1).astype(np.float64)
    n_c = np.sum(np.isfinite(xc), axis=1).astype(np.float64)
    se = np.sqrt(np.maximum(sd / np.maximum(n_d, 1.0) + sc / np.maximum(n_c, 1.0), 1e-12))
    # Regularized Welch t (tiny floor on SE to prevent single-gene spikes in small n)
    se_med = np.nanmedian(se[np.isfinite(se) & (se > 1e-8)])
    se_reg = np.sqrt(se * se + (0.05 * se_med) ** 2)
    t_stat = lfc / se_reg
    # Exact p-value via Welch-Satterthwaite df
    num_df = (sd / np.maximum(n_d, 1.0) + sc / np.maximum(n_c, 1.0)) ** 2
    den_df = (sd / np.maximum(n_d, 1.0)) ** 2 / np.maximum(n_d - 1.0, 1.0) + (sc / np.maximum(n_c, 1.0)) ** 2 / np.maximum(n_c - 1.0, 1.0)
    dof = np.clip(num_df / np.maximum(den_df, 1e-12), 2.0, 1e6)
    pval = 2.0 * stats.t.sf(np.abs(t_stat), df=dof)
    out = pd.DataFrame({'gene': df.index.to_numpy(), 'log2FC': lfc, 't_stat': t_stat, 'pval': pval})
    out = out[np.isfinite(out['t_stat']) & np.isfinite(out['log2FC'])].copy()
    # BH FDR
    order = np.argsort(out['pval'].to_numpy())
    p_sorted = out['pval'].to_numpy()[order]
    fdr_sorted = np.minimum.accumulate((p_sorted * len(p_sorted) / np.arange(1, len(p_sorted) + 1))[::-1])[::-1]
    fdr = np.empty_like(fdr_sorted)
    fdr[order] = np.clip(fdr_sorted, 0.0, 1.0)
    out['fdr'] = fdr
    return out.set_index('gene')


def build_geo_cohort_deg(spec: dict, sym_norm: Dict[str, str]) -> Tuple[pd.DataFrame, int, int]:
    gse_dir = BM2_RAW / spec['gse']
    fmt = spec.get('data_format', 'series_matrix')
    if fmt == 'series_matrix':
        meta, tbl, plat = parse_series_matrix(gse_dir / spec.get('matrix_file', 'matrix.txt.gz'))
        if spec.get('platform'):
            plat = spec['platform']
        pmap = load_probe_to_symbol(plat)
        assert len(pmap) > 1000, f'Empty probe map for {plat}'
        tbl.index = [pmap.get(p, '') for p in tbl.index]
        tbl = tbl[tbl.index != '']
    elif fmt == 'rnaseq_tar_txt':
        meta, _, _ = parse_series_matrix(gse_dir / 'matrix.txt.gz')
        frames = {}
        tags = {}
        for fp in sorted((gse_dir / 'extracted').glob('*.txt.gz')):
            m = re.match(r'^(GSM\d+)', fp.name)
            gsm = m.group(1) if m else fp.stem
            t = pd.read_csv(fp, sep='\t', compression='gzip')
            s = pd.Series(pd.to_numeric(t.iloc[:, 1], errors='coerce').values, index=t.iloc[:, 0].astype(str).str.upper().str.strip().values)
            s = s[~s.index.duplicated(keep='first')]
            frames[fp.name] = s
            tags[fp.name] = meta.get(gsm, [fp.name])
        tbl = pd.DataFrame(frames)
        meta = tags
    else:
        raise ValueError(f'Unknown fmt {fmt}')

    dis_cols, ctl_cols = [], []
    any_re = spec.get('any_re', '')
    for c in tbl.columns:
        joined = ' | '.join(meta.get(c, [c]))
        if any_re and not re.search(any_re, joined, re.I):
            continue
        is_d = bool(re.search(spec['disease_re'], joined, re.I))
        is_c = bool(re.search(spec['control_re'], joined, re.I))
        if is_d and not is_c:
            dis_cols.append(c)
        elif is_c and not is_d:
            ctl_cols.append(c)
    assert len(dis_cols) >= 3 and len(ctl_cols) >= 3, f'{spec["gse"]} insufficient groups: d={len(dis_cols)}, c={len(ctl_cols)}'
    deg = welch_deg_table(tbl, dis_cols, ctl_cols, sym_norm)
    return deg, len(dis_cols), len(ctl_cols)


def stouffer_consensus(deg_list: List[Tuple[str, pd.DataFrame, float]]) -> pd.DataFrame:
    """Combine signed z-scores across cohorts (weighted Stouffer meta-analysis) + mean log2FC."""
    # Restrict to genes observed in at least half (or >=2 if len>=2) cohorts
    all_genes = set()
    for _, d, _ in deg_list:
        all_genes.update(d.index.tolist())
    genes = sorted(all_genes)
    g2i = {g: i for i, g in enumerate(genes)}
    num_z = np.zeros(len(genes), dtype=np.float64)
    den_w2 = np.zeros(len(genes), dtype=np.float64)
    sum_lfc = np.zeros(len(genes), dtype=np.float64)
    sum_wl = np.zeros(len(genes), dtype=np.float64)
    cnt = np.zeros(len(genes), dtype=np.int32)
    for name, d, w in deg_list:
        idx = np.array([g2i[g] for g in d.index], dtype=np.int64)
        ts = d['t_stat'].to_numpy(dtype=np.float64)
        # Rank-normalized z within cohort (robust across microarray vs RNA-seq vs snRNA-seq!)
        z_t = (ts - np.median(ts)) / (np.std(ts) + 1e-8)
        z_t = np.clip(z_t, -6.0, 6.0)
        lfcs = d['log2FC'].to_numpy(dtype=np.float64)
        lfc_n = lfcs / (np.std(lfcs) + 1e-8)
        num_z[idx] += w * z_t
        den_w2[idx] += w * w
        sum_lfc[idx] += w * np.clip(lfc_n, -6.0, 6.0)
        sum_wl[idx] += w
        cnt[idx] += 1
    min_c = 2 if len(deg_list) >= 2 else 1
    keep = cnt >= min_c
    z_meta = np.where(den_w2 > 0, num_z / np.sqrt(np.maximum(den_w2, 1e-12)), 0.0)
    lfc_meta = np.where(sum_wl > 0, sum_lfc / np.maximum(sum_wl, 1e-12), 0.0)
    out = pd.DataFrame({
        'gene': np.array(genes)[keep],
        't_stat': z_meta[keep],
        'log2FC': lfc_meta[keep],
        'n_cohorts': cnt[keep],
    }).set_index('gene')
    return out.sort_values('t_stat', ascending=False)


def extract_sig_dict(deg: pd.DataFrame, name: str, meta: dict) -> dict:
    d_s = deg.sort_values('t_stat', ascending=False)
    genes_ord = d_s.index.tolist()
    t_vals = d_s['t_stat'].to_numpy(dtype=np.float64)
    lfc_vals = d_s['log2FC'].to_numpy(dtype=np.float64)
    # Keep top 500 up/down plus full gene score dict for coverage/barcode
    return {
        'name': name,
        'meta': meta,
        'n_genes_tested': int(len(genes_ord)),
        'up_100': genes_ord[:100],
        'down_100': genes_ord[-100:][::-1],
        'up_150': genes_ord[:150],
        'down_150': genes_ord[-150:][::-1],
        'up_200': genes_ord[:200],
        'down_200': genes_ord[-200:][::-1],
        'up_300': genes_ord[:300],
        'down_300': genes_ord[-300:][::-1],
        't_stat_map': {g: round(float(t), 4) for g, t in zip(genes_ord, t_vals)},
        'log2fc_map': {g: round(float(l), 4) for g, l in zip(genes_ord, lfc_vals)},
    }


def quantile_align_to_ref(vec: np.ndarray, ref_sorted: np.ndarray) -> np.ndarray:
    order = np.argsort(vec, kind='mergesort')
    out = np.empty_like(vec, dtype=np.float32)
    out[order] = ref_sorted.astype(np.float32)
    return out


def compute_kpmp_celltypes_and_whole(sym_norm: Dict[str, str], lm_genes: List[str], gtex_kid_mean: np.ndarray) -> Tuple[Dict[str, Tuple[pd.DataFrame, int, int]], Dict[str, np.ndarray], Dict[str, int]]:
    """Extract raw-UMI donor pseudobulk for KPMP cell types AND whole-kidney DKD/CKD."""
    t0 = time.time()
    print('[KPMP] Loading kpmp_4cd166f1.h5ad (raw counts)...', flush=True)
    adata = ad.read_h5ad(KPMP_PATH, backed='r')
    obs = adata.obs[['donor_id', 'subclass.l2', 'subclass.l1', 'condition.l1', 'condition.l2', 'disease']].copy()
    obs['donor_id'] = obs['donor_id'].astype(str)
    obs['subclass.l2'] = obs['subclass.l2'].astype(str)
    obs['condition.l2'] = obs['condition.l2'].astype(str)
    obs['condition.l1'] = obs['condition.l1'].astype(str)

    # Check raw vs X
    use_raw = adata.raw is not None
    var_names_raw = adata.raw.var['feature_name'].astype(str).tolist() if (use_raw and 'feature_name' in adata.raw.var.columns) else (
        adata.var['feature_name'].astype(str).tolist() if 'feature_name' in adata.var.columns else adata.var_names.astype(str).tolist()
    )
    genes_norm = norm_gene_index(var_names_raw, sym_norm)
    # Build deduplicated gene matrix index (keep first occurrence if symbol dup)
    seen_g: Dict[str, int] = {}
    keep_cols = []
    keep_syms = []
    for j, g in enumerate(genes_norm):
        if g not in seen_g and g not in ('', 'NAN', 'NONE'):
            seen_g[g] = len(keep_syms)
            keep_cols.append(j)
            keep_syms.append(g)
    keep_cols_arr = np.array(keep_cols, dtype=np.int64)
    G = len(keep_syms)
    print(f'  KPMP raw={use_raw}, unique mapped genes={G}', flush=True)

    # Define cell-type group masks: (label, case_mask, ctrl_mask, min_cells_per_donor)
    s2 = obs['subclass.l2']
    c1 = obs['condition.l1']
    c2 = obs['condition.l2']
    groups = {
        'aPT':        ((s2 == 'aPT') & c1.isin(['CKD', 'AKI']), (s2 == 'PT-S1/2') & (c1 == 'Ref'), 20),
        'Fibroblast': (s2.isin(['FIB', 'MYOF', 'aFIB']) & (c1 == 'CKD'), s2.isin(['FIB', 'M-FIB']) & (c1 == 'Ref'), 15),
        'Podocyte':   (s2.isin(['POD', 'dPOD']) & (c1 == 'CKD'), s2.isin(['POD', 'dPOD']) & (c1 == 'Ref'), 10),
        'Mesangial':  ((s2 == 'MC') & (c1 == 'CKD'), (s2 == 'MC') & (c1 == 'Ref'), 5),
        'GEnC':       ((s2 == 'EC-GC') & (c1 == 'CKD'), (s2 == 'EC-GC') & (c1 == 'Ref'), 10),
        # Whole-kidney disease groups for consensus signatures
        'KPMP_DKD_PT': ((s2.isin(['PT-S1/2', 'PT-S3', 'aPT', 'dPT'])) & (c2 == 'DKD'),
                        (s2.isin(['PT-S1/2', 'PT-S3', 'aPT', 'dPT'])) & (c2 == 'Ref'), 20),
        'KPMP_CKD_All': (c1 == 'CKD', c1 == 'Ref', 50),
    }
    # If MC donor count is very small, also inspect MC+VSMC/P
    for nm, (mc, mr, min_c) in groups.items():
        dc = obs.loc[mc, 'donor_id'].value_counts()
        dr = obs.loc[mr, 'donor_id'].value_counts()
        print(f'  group {nm}: case_cells={int(mc.sum())} ({int((dc>=min_c).sum())} donors>={min_c}), '
              f'ctrl_cells={int(mr.sum())} ({int((dr>=min_c).sum())} donors>={min_c})', flush=True)

    # Check if we need sparse fallback for Mesangial
    mc_case_don = int((obs.loc[groups['Mesangial'][0], 'donor_id'].value_counts() >= 5).sum())
    mc_ctrl_don = int((obs.loc[groups['Mesangial'][1], 'donor_id'].value_counts() >= 5).sum())
    if mc_case_don < 4 or mc_ctrl_don < 4:
        print(f'  [WARN] Pure MC donors low ({mc_case_don}/{mc_ctrl_don}), pooling MC + VSMC/P for Mesangial/VSM stromal axis!', flush=True)
        groups['Mesangial'] = (
            s2.isin(['MC', 'VSMC/P']) & (c1 == 'CKD'),
            s2.isin(['MC', 'VSMC/P']) & (c1 == 'Ref'),
            10,
        )

    # Collect union of cell indices needed across all groups -> read ONCE in chunks
    needed_mask = np.zeros(len(obs), dtype=bool)
    for mc, mr, _ in groups.values():
        needed_mask |= mc.to_numpy() | mr.to_numpy()
    needed_idx = np.where(needed_mask)[0]
    print(f'  Reading {len(needed_idx)} unique KPMP cells in chunks...', flush=True)

    # Build donor-group key per needed cell -> accumulate directly into pseudobulk matrix (no huge RAM spike!)
    # Create list of (bucket_id, cell_positions_in_adata)
    bucket_sums: Dict[str, np.ndarray] = {}
    bucket_counts: Dict[str, int] = {}
    group_bucket_keys: Dict[str, Tuple[List[str], List[str]]] = {}

    # Map each group to its donor buckets
    cell_to_buckets: Dict[int, List[str]] = {}
    for gname, (mc, mr, min_c) in groups.items():
        case_keys, ctrl_keys = [], []
        for label, mask_s, key_list in [('case', mc, case_keys), ('ctrl', mr, ctrl_keys)]:
            vc = obs.loc[mask_s, 'donor_id'].value_counts()
            valid_donors = set(vc[vc >= min_c].index.tolist())
            sub_idx = np.where(mask_s.to_numpy())[0]
            sub_d = obs['donor_id'].to_numpy()[sub_idx]
            for pos, d in zip(sub_idx, sub_d):
                if d in valid_donors:
                    bk = f'{gname}__{label}__{d}'
                    if bk not in bucket_sums:
                        bucket_sums[bk] = np.zeros(G, dtype=np.float64)
                        bucket_counts[bk] = 0
                        key_list.append(bk)
                    cell_to_buckets.setdefault(int(pos), []).append(bk)
        group_bucket_keys[gname] = (sorted(case_keys), sorted(ctrl_keys))

    all_pos = np.array(sorted(cell_to_buckets.keys()), dtype=np.int64)
    chunk_sz = 10000
    for s in range(0, len(all_pos), chunk_sz):
        e = min(s + chunk_sz, len(all_pos))
        pos_c = all_pos[s:e]
        X_sub = adata.raw.X[pos_c, :] if use_raw else adata.X[pos_c, :]
        if sparse.issparse(X_sub):
            X_sub = X_sub.tocsr()
            X_sub = X_sub[:, keep_cols_arr]
        else:
            X_sub = sparse.csr_matrix(X_sub[:, keep_cols_arr])
        # Sum per bucket within chunk via indicator matrix (very fast!)
        chunk_bks = sorted({bk for p in pos_c for bk in cell_to_buckets[int(p)]})
        bk2r = {bk: r for r, bk in enumerate(chunk_bks)}
        rows_ind, cols_ind = [], []
        for ci, p in enumerate(pos_c):
            for bk in cell_to_buckets[int(p)]:
                rows_ind.append(bk2r[bk])
                cols_ind.append(ci)
                bucket_counts[bk] += 1
        I_mat = sparse.csr_matrix((np.ones(len(rows_ind), dtype=np.float64), (rows_ind, cols_ind)), shape=(len(chunk_bks), len(pos_c)))
        summed = np.asarray((I_mat @ X_sub).todense(), dtype=np.float64)
        for bk, r in bk2r.items():
            bucket_sums[bk] += summed[r]
        if (s // chunk_sz) % 5 == 0:
            print(f'    chunk {e}/{len(all_pos)} processed ({time.time()-t0:.1f}s)', flush=True)
    adata.file.close()

    # Check if counts look log-normalized vs raw UMI
    sample_bk = next(iter(bucket_sums.keys()))
    max_val = float(np.max(bucket_sums[sample_bk] / max(bucket_counts[sample_bk], 1)))
    is_log_like = max_val < 15.0
    print(f'  Count check: max mean/cell={max_val:.2f} (is_log_like={is_log_like})', flush=True)

    def bk_to_log2cpm(bks: List[str]) -> np.ndarray:
        mat = np.stack([bucket_sums[b] for b in bks], axis=1)  # (G, n_donors)
        if not is_log_like:
            lib = np.maximum(mat.sum(axis=0, keepdims=True), 1.0)
            return np.log2(mat / lib * 1e6 + 1.0)
        else:
            cnts = np.array([bucket_counts[b] for b in bks], dtype=np.float64)[None, :]
            return mat / np.maximum(cnts, 1.0)

    ref_sorted = np.sort(gtex_kid_mean.astype(np.float64))
    g2r = {g: i for i, g in enumerate(keep_syms)}
    lm_pos = [g2r.get(g, g2r.get(REV_ALIAS_MAP.get(g, ''), -1)) for g in lm_genes]
    print(f'  KPMP landmark coverage for X0_978: {sum(p>=0 for p in lm_pos)}/{len(lm_genes)}')

    deg_results: Dict[str, Tuple[pd.DataFrame, int, int]] = {}
    x0_dict: Dict[str, np.ndarray] = {}
    cell_counts_out: Dict[str, int] = {}

    for gname, (case_bks, ctrl_bks) in group_bucket_keys.items():
        if len(case_bks) < 3 or len(ctrl_bks) < 3:
            raise RuntimeError(f'KPMP group {gname} has too few donors: case={len(case_bks)}, ctrl={len(ctrl_bks)}')
        mat_case = bk_to_log2cpm(case_bks)
        mat_ctrl = bk_to_log2cpm(ctrl_bks)
        mat_all = np.concatenate([mat_case, mat_ctrl], axis=1)
        # Keep expressed genes (mean log2CPM >= 0.5 in either group)
        expr_ok = (mat_case.mean(axis=1) >= 0.5) | (mat_ctrl.mean(axis=1) >= 0.5)
        df_sub = pd.DataFrame(
            mat_all[expr_ok],
            index=np.array(keep_syms)[expr_ok],
            columns=case_bks + ctrl_bks,
        )
        deg = welch_deg_table(df_sub, case_bks, ctrl_bks, sym_norm, log2_if_raw=False)
        deg_results[gname] = (deg, len(case_bks), len(ctrl_bks))
        cell_counts_out[gname] = int(sum(bucket_counts[b] for b in case_bks))
        # Build disease-state basal X0_978 quantile-aligned to GTEx Kidney-Cortex
        case_mean_all = mat_case.mean(axis=1)
        x0_raw = np.zeros(len(lm_genes), dtype=np.float32)
        for j, p in enumerate(lm_pos):
            x0_raw[j] = case_mean_all[p] if p >= 0 else gtex_kid_mean[j]
        x0_dict[gname] = quantile_align_to_ref(x0_raw, ref_sorted)
        # Also print raw marker expression sanity check for 5 core cell types!
        if gname in ('aPT', 'Fibroblast', 'Podocyte', 'Mesangial', 'GEnC'):
            chk_markers = ['HAVCR1', 'VCAM1', 'CUBN', 'COL1A1', 'PDGFRB', 'NPHS1', 'NPHS2', 'PODXL', 'PDGFRB', 'ACTA2', 'PECAM1', 'KDR', 'EMCN']
            m_vals = {m: round(float(case_mean_all[g2r[m]]), 2) for m in chk_markers if m in g2r}
            print(f'  [KPMP {gname}] n_d={len(case_bks)}/{len(ctrl_bks)}, tested={len(deg)}, raw markers={ {k: m_vals[k] for k in ["HAVCR1","COL1A1","NPHS2","PECAM1","ACTA2"] if k in m_vals} }', flush=True)

    return deg_results, x0_dict, cell_counts_out


def build_patient_cohorts(sym_norm: Dict[str, str], modules: Dict[str, List[str]]) -> None:
    print('\n[PATIENTS] Building individual human kidney biopsy cohorts...', flush=True)
    # 1. GSE142025 (DKD RNA-seq: 21 Advanced_DN, 6 Early_DN, 9 Control)
    gse_dir = BM2_RAW / 'GSE142025'
    meta, _, _ = parse_series_matrix(gse_dir / 'matrix.txt.gz')
    frames, stages, sids = {}, [], []
    for fp in sorted((gse_dir / 'extracted').glob('*.txt.gz')):
        m = re.match(r'^(GSM\d+)', fp.name)
        gsm = m.group(1) if m else fp.stem
        t = pd.read_csv(fp, sep='\t', compression='gzip')
        s = pd.Series(pd.to_numeric(t.iloc[:, 1], errors='coerce').values, index=norm_gene_index(t.iloc[:, 0].astype(str).tolist(), sym_norm))
        s = s.groupby(level=0).mean()
        tags = ' | '.join(meta.get(gsm, [fp.name]))
        if 'Advanced_DN' in tags:
            st = 'Advanced_DN'
        elif 'Early_DN' in tags:
            st = 'Early_DN'
        elif 'Control' in tags:
            st = 'Control'
        else:
            continue
        frames[gsm] = s
        stages.append(st)
        sids.append(gsm)
    df142 = pd.DataFrame(frames).dropna(how='all')
    df142 = df142.fillna(0.0)
    vals = df142.to_numpy(dtype=np.float64)
    if np.nanpercentile(vals, 99.5) > 50:
        vals = np.log2(np.clip(vals, 0.0, None) + 1.0)
    stages_arr = np.array(stages)
    ctl_m = stages_arr == 'Control'
    dis_m = ~ctl_m
    mu_c = vals[:, ctl_m].mean(axis=1, keepdims=True)
    sd_c = vals[:, ctl_m].std(axis=1, ddof=1, keepdims=True)
    # Keep genes with non-zero expression variance
    keep_g = (vals.mean(axis=1) > 1.0) & (sd_c.ravel() > 0.05)
    genes142 = df142.index.to_numpy()[keep_g]
    z142 = (vals[keep_g][:, dis_m] - mu_c[keep_g]) / (sd_c[keep_g] + 0.5)
    # Also compute pathway module scores per patient
    g2i_142 = {g: i for i, g in enumerate(genes142)}
    mod_scores_142 = {}
    for mod, mgenes in modules.items():
        idxs = [g2i_142[g] for g in mgenes if g in g2i_142]
        if idxs:
            mod_scores_142[mod] = z142[idxs, :].mean(axis=0).astype(np.float32)
    print(f'  GSE142025: genes={len(genes142)}, patients={int(dis_m.sum())} (Early={int((stages_arr=="Early_DN").sum())}, Adv={int((stages_arr=="Advanced_DN").sum())}), ctrl={int(ctl_m.sum())}')

    # 2. GSE211785 (Susztak/KPMP donor whole-kidney pseudobulk + exact eGFR & Fibrosis %!)
    pb = ad.read_h5ad(PB211_PATH)
    don = pd.read_parquet(ABEDINI_PATH)
    don['ID'] = don['ID'].astype(str)
    # Extract donor ID from sample_id (GSE211785_HK1584_DKD_...)
    pb_obs = pb.obs.copy()
    pb_obs['donor_id'] = pb_obs['sample_id'].astype(str).str.split('_').str[1]
    X_pb = pb.X.toarray() if sparse.issparse(pb.X) else np.asarray(pb.X, dtype=np.float64)
    # Weighted mean across cell types per donor using n_replicates_or_cells
    weights = np.maximum(pb_obs['n_replicates_or_cells'].fillna(1).to_numpy(dtype=np.float64), 1.0)
    # Check if X_pb is log or linear
    is_pb_log = float(np.nanpercentile(X_pb, 99.5)) < 25.0
    if is_pb_log:
        X_lin = np.expm1(np.clip(X_pb, 0, 20))
    else:
        X_lin = np.clip(X_pb, 0, None)
    don_ids_pb = sorted(set(pb_obs['donor_id']).intersection(set(don['ID'])))
    pb_dmat = np.zeros((X_pb.shape[1], len(don_ids_pb)), dtype=np.float64)
    for j, did in enumerate(don_ids_pb):
        rows = np.where(pb_obs['donor_id'].to_numpy() == did)[0]
        w = weights[rows][:, None]
        agg = (X_lin[rows] * w).sum(axis=0) / w.sum()
        pb_dmat[:, j] = np.log2(agg / max(agg.sum(), 1.0) * 1e6 + 1.0)
    g211_norm = norm_gene_index(pb.var_names.tolist(), sym_norm)
    df211 = pd.DataFrame(pb_dmat, index=g211_norm, columns=don_ids_pb).groupby(level=0).mean()
    don_idx = don.set_index('ID').loc[don_ids_pb].reset_index()
    is_ctl_211 = (don_idx['Group'] == 'Control').to_numpy()
    is_dis_211 = ~is_ctl_211
    v211 = df211.to_numpy(dtype=np.float64)
    mu_c2 = v211[:, is_ctl_211].mean(axis=1, keepdims=True)
    sd_c2 = v211[:, is_ctl_211].std(axis=1, ddof=1, keepdims=True)
    keep2 = (v211.mean(axis=1) > 1.5) & (sd_c2.ravel() > 0.05)
    genes211 = df211.index.to_numpy()[keep2]
    z211 = (v211[keep2][:, is_dis_211] - mu_c2[keep2]) / (sd_c2[keep2] + 0.5)
    g2i_211 = {g: i for i, g in enumerate(genes211)}
    mod_scores_211 = {}
    for mod, mgenes in modules.items():
        idxs = [g2i_211[g] for g in mgenes if g in g2i_211]
        if idxs:
            mod_scores_211[mod] = z211[idxs, :].mean(axis=0).astype(np.float32)
    don_dis = don_idx.loc[is_dis_211].reset_index(drop=True)
    print(f'  GSE211785: genes={len(genes211)}, patients={len(don_dis)} ({don_dis["Group"].value_counts().to_dict()}), ctrl={int(is_ctl_211.sum())}')

    # 3. GSE139061 (AKI/Kidney injury RNA-seq: 39 AKI vs 9 REF)
    df139 = pd.read_csv(BM2_RAW / 'GSE139061/processed_QN.csv.gz', index_col=0)
    df139.index = norm_gene_index(df139.index.tolist(), sym_norm)
    df139 = df139.groupby(level=0).mean()
    cols139 = df139.columns.astype(str).tolist()
    ctl139 = np.array(['REF' in c.upper() for c in cols139])
    dis139 = ~ctl139
    v139 = np.log2(np.clip(df139.to_numpy(dtype=np.float64), 0.0, None) + 1.0)
    mu_c3 = v139[:, ctl139].mean(axis=1, keepdims=True)
    sd_c3 = v139[:, ctl139].std(axis=1, ddof=1, keepdims=True)
    keep3 = (v139.mean(axis=1) > 1.0) & (sd_c3.ravel() > 0.05)
    genes139 = df139.index.to_numpy()[keep3]
    z139 = (v139[keep3][:, dis139] - mu_c3[keep3]) / (sd_c3[keep3] + 0.5)
    print(f'  GSE139061: genes={len(genes139)}, patients={int(dis139.sum())}, ctrl={int(ctl139.sum())}')

    # 4. GSE175759 (Completely external Tubulointerstitial CKD RNA-seq cohort with exact eGFR)
    hgnc_docs = json.loads((ROOT / 'data/raw/annotations/hgnc_complete_set.json').read_text())['response']['docs']
    ens2sym = {}
    for doc in hgnc_docs:
        sym = doc.get('symbol')
        eid = doc.get('ensembl_gene_id')
        if sym and eid:
            u = str(sym).upper().strip()
            ens2sym[str(eid).split('.')[0]] = sym_norm.get(u, u)
    g175_dir = BM2_RAW / 'GSE175759'
    meta175, _, _ = parse_series_matrix(g175_dir / 'matrix.txt.gz')
    frames175, ctl175_lst, egfr175_lst, diag175_lst, sid175_lst = {}, [], [], [], []
    for fp in sorted((g175_dir / 'extracted').glob('*.txt.gz')):
        m = re.match(r'^(GSM\d+)', fp.name)
        gsm = m.group(1) if m else fp.stem
        tags = ' | '.join(meta175.get(gsm, [fp.name]))
        if 'technical outlier: Yes' in tags:
            continue
        t = pd.read_csv(fp, sep='\t', compression='gzip')
        syms = [ens2sym.get(str(x).split('.')[0], '') for x in t.iloc[:, 0]]
        vals175 = pd.to_numeric(t.iloc[:, 1], errors='coerce').to_numpy()
        s = pd.Series(vals175, index=syms)
        s = s[s.index != ''].groupby(level=0).mean()
        frames175[gsm] = s
        ctl175_lst.append('diagnosis: Control' in tags)
        m_eg = re.search(r'estimated gfr.*?:\s*([0-9.]+)', tags, re.I)
        egfr175_lst.append(float(m_eg.group(1)) if m_eg else np.nan)
        m_dg = re.search(r'diagnosis:\s*([^|]+)', tags, re.I)
        diag175_lst.append(m_dg.group(1).strip() if m_dg else '')
        sid175_lst.append(gsm)
    df175 = pd.DataFrame(frames175).fillna(0.0)
    v175 = df175.to_numpy(dtype=np.float64)
    if np.nanpercentile(v175, 99.5) > 50:
        lib175 = np.maximum(v175.sum(axis=0, keepdims=True), 1.0)
        v175 = np.log2(v175 / lib175 * 1e6 + 1.0)
    ctl175 = np.array(ctl175_lst, dtype=bool)
    dis175 = ~ctl175
    mu_c4 = v175[:, ctl175].mean(axis=1, keepdims=True)
    sd_c4 = v175[:, ctl175].std(axis=1, ddof=1, keepdims=True)
    keep4 = (v175.mean(axis=1) > 1.0) & (sd_c4.ravel() > 0.05)
    genes175 = df175.index.to_numpy()[keep4]
    z175 = (v175[keep4][:, dis175] - mu_c4[keep4]) / (sd_c4[keep4] + 0.5)
    g2i_175 = {g: i for i, g in enumerate(genes175)}
    mod_scores_175 = {}
    for mod, mgenes in modules.items():
        idxs = [g2i_175[g] for g in mgenes if g in g2i_175]
        if idxs:
            mod_scores_175[mod] = z175[idxs, :].mean(axis=0).astype(np.float32)
    print(f'  GSE175759: genes={len(genes175)}, patients={int(dis175.sum())}, ctrl={int(ctl175.sum())}')

    np.savez_compressed(
        CACHE_DIR / 'patient_cohorts.npz',
        gse142_genes=genes142.astype(object),
        gse142_patient_ids=np.array(sids, dtype=object)[dis_m],
        gse142_stages=stages_arr[dis_m].astype(object),
        gse142_z=z142.astype(np.float32),
        gse142_mod_names=np.array(list(mod_scores_142.keys()), dtype=object),
        gse142_mod_mat=np.stack(list(mod_scores_142.values()), axis=0),
        gse211_genes=genes211.astype(object),
        gse211_patient_ids=don_dis['ID'].to_numpy(dtype=object),
        gse211_group=don_dis['Group'].to_numpy(dtype=object),
        gse211_egfr=don_dis['eGFR'].to_numpy(dtype=np.float32),
        gse211_fibrosis=don_dis['Fibrosis'].to_numpy(dtype=np.float32),
        gse211_age=don_dis['Age'].to_numpy(dtype=np.float32),
        gse211_z=z211.astype(np.float32),
        gse211_mod_names=np.array(list(mod_scores_211.keys()), dtype=object),
        gse211_mod_mat=np.stack(list(mod_scores_211.values()), axis=0),
        gse139_genes=genes139.astype(object),
        gse139_patient_ids=np.array(cols139, dtype=object)[dis139],
        gse139_z=z139.astype(np.float32),
        gse175_genes=genes175.astype(object),
        gse175_patient_ids=np.array(sid175_lst, dtype=object)[dis175],
        gse175_diag=np.array(diag175_lst, dtype=object)[dis175],
        gse175_egfr=np.array(egfr175_lst, dtype=np.float32)[dis175],
        gse175_z=z175.astype(np.float32),
        gse175_mod_names=np.array(list(mod_scores_175.keys()), dtype=object),
        gse175_mod_mat=np.stack(list(mod_scores_175.values()), axis=0),
    )


def main() -> None:
    t0 = time.time()
    sym_norm = load_hgnc_symbol_norm()
    modules = yaml.safe_load(RENAL_MODULES_YAML.read_text())['modules']
    core_df = pd.read_parquet(CORE_GENE_SPACE)
    lm_genes = core_df.iloc[:978]['gene_symbol'].astype(str).tolist()

    # Load GTEx v8 Kidney-Cortex reference X0_978
    dg = np.load(GTEX_ALIGNED, allow_pickle=True)
    kid_m = dg['tissues'].astype(str) == 'Kidney - Cortex'
    gtex_kid_mean = dg['Y_gtex_v8_2113'][kid_m, :978].mean(axis=0).astype(np.float32)

    # 1. KPMP cell-type & whole-kidney pseudobulk signatures + X0_978
    kpmp_degs, kpmp_x0, kpmp_cells = compute_kpmp_celltypes_and_whole(sym_norm, lm_genes, gtex_kid_mean)

    # 2. GEO bulk cohorts (full-transcriptome)
    geo_specs = {
        'DKD_RNAseq_GSE142025': {'gse': 'GSE142025', 'data_format': 'rnaseq_tar_txt', 'disease_re': 'Advanced_DN|Early_DN', 'control_re': 'Control|Normal'},
        'DKD_glom_GSE30528': {'gse': 'GSE30528', 'disease_re': 'diabetic kidney disease', 'control_re': 'control'},
        'DKD_tub_GSE30529': {'gse': 'GSE30529', 'disease_re': 'diabetic kidney disease', 'control_re': 'control'},
        'ERCB_DKD_glom_22945': {'gse': 'GSE104948', 'matrix_file': 'GPL22945.txt.gz', 'platform': 'GPL22945', 'disease_re': 'Diabetic Nephropathy', 'control_re': 'LD[0-9_]|Tumor Nephrectomy'},
        'ERCB_DKD_tub_22945': {'gse': 'GSE104954', 'matrix_file': 'GPL22945.txt.gz', 'platform': 'GPL22945', 'disease_re': 'Diabetic nephropathy', 'control_re': 'LD[0-9_]|Tumor nephrectomy'},
        'CKD_GSE66494': {'gse': 'GSE66494', 'disease_re': 'chronic kidney disease', 'control_re': 'normal kidney'},
        'LN_glom_GSE32591': {'gse': 'GSE32591', 'any_re': 'Glomeruli', 'disease_re': 'LN patient', 'control_re': 'control'},
        'LN_tub_GSE32591': {'gse': 'GSE32591', 'any_re': 'Tubulointerstitium', 'disease_re': 'LN patient', 'control_re': 'control'},
        'LN_GSE112943': {'gse': 'GSE112943', 'disease_re': 'lupus nephritis', 'control_re': 'Kidney Control'},
        'ERCB_LN_glom_GSE104948': {'gse': 'GSE104948', 'matrix_file': 'GPL24120.txt.gz', 'platform': 'GPL24120', 'disease_re': 'Systemic Lupus Erythematosus', 'control_re': 'LD_|Tumor Nephrectomy'},
        'ERCB_FSGS_glom_22945': {'gse': 'GSE104948', 'matrix_file': 'GPL22945.txt.gz', 'platform': 'GPL22945', 'disease_re': 'focal segmental .*sclerosis$', 'control_re': 'LD[0-9_]|Tumor Nephrectomy'},
        'ERCB_FSGS_glom_24120': {'gse': 'GSE104948', 'matrix_file': 'GPL24120.txt.gz', 'platform': 'GPL24120', 'disease_re': 'focal segmental .*sclerosis$', 'control_re': 'LD_|Tumor Nephrectomy'},
        'ERCB_FSGS_tub_22945': {'gse': 'GSE104954', 'matrix_file': 'GPL22945.txt.gz', 'platform': 'GPL22945', 'disease_re': 'focal segmental .*sclerosis$', 'control_re': 'LD[0-9_]|Tumor Nephrectomy'},
    }
    print('\n[GEO] Computing full-transcriptome Welch DEG tables...', flush=True)
    geo_degs: Dict[str, Tuple[pd.DataFrame, int, int]] = {}
    for cname, spec in geo_specs.items():
        deg, nd, nc = build_geo_cohort_deg(spec, sym_norm)
        geo_degs[cname] = (deg, nd, nc)
        print(f'  {cname}: n={nd} vs {nc}, genes={len(deg)}', flush=True)

    # 3. Also compute GSE211785 high-fibrosis (>=15%) vs control donor signature for CKD Fibrosis consensus
    pb = ad.read_h5ad(PB211_PATH)
    don = pd.read_parquet(ABEDINI_PATH)
    pb_obs = pb.obs.copy()
    pb_obs['donor_id'] = pb_obs['sample_id'].astype(str).str.split('_').str[1]
    X_pb = pb.X.toarray() if sparse.issparse(pb.X) else np.asarray(pb.X, dtype=np.float64)
    w_pb = np.maximum(pb_obs['n_replicates_or_cells'].fillna(1).to_numpy(dtype=np.float64), 1.0)
    X_lin = np.expm1(np.clip(X_pb, 0, 20)) if float(np.nanpercentile(X_pb, 99.5)) < 25.0 else np.clip(X_pb, 0, None)
    d_ids = sorted(set(pb_obs['donor_id']).intersection(set(don['ID'].astype(str))))
    pmat = np.zeros((X_pb.shape[1], len(d_ids)), dtype=np.float64)
    for j, did in enumerate(d_ids):
        r = np.where(pb_obs['donor_id'].to_numpy() == did)[0]
        ww = w_pb[r][:, None]
        agg = (X_lin[r] * ww).sum(axis=0) / ww.sum()
        pmat[:, j] = np.log2(agg / max(agg.sum(), 1.0) * 1e6 + 1.0)
    pdf = pd.DataFrame(pmat, index=pb.var_names.tolist(), columns=d_ids)
    don_m = don.set_index('ID').loc[d_ids]
    fib_hi = don_m[(don_m['Group'] != 'Control') & (don_m['Fibrosis'] >= 15)].index.tolist()
    fib_ctl = don_m[don_m['Group'] == 'Control'].index.tolist()
    deg_susztak_fib = welch_deg_table(pdf, fib_hi, fib_ctl, sym_norm, log2_if_raw=False)
    print(f'  Susztak_GSE211785_FibGe15: n={len(fib_hi)} vs {len(fib_ctl)}, genes={len(deg_susztak_fib)}', flush=True)

    # 4. Build Stouffer meta-consensus for the 4 diseases!
    disease_members = {
        'DKD': [
            # GSE142025 strictly held out as external zero-leakage patient cohort!
            ('DKD_tub_GSE30529', geo_degs['DKD_tub_GSE30529'][0], 1.0),
            ('DKD_glom_GSE30528', geo_degs['DKD_glom_GSE30528'][0], 0.8),
            ('ERCB_DKD_glom_22945', geo_degs['ERCB_DKD_glom_22945'][0], 0.8),
            ('ERCB_DKD_tub_22945', geo_degs['ERCB_DKD_tub_22945'][0], 0.8),
            ('KPMP_DKD_PT', kpmp_degs['KPMP_DKD_PT'][0], 1.2),
        ],
        'CKD_Fibrosis': [
            ('CKD_GSE66494', geo_degs['CKD_GSE66494'][0], 0.6),
            ('KPMP_CKD_All', kpmp_degs['KPMP_CKD_All'][0], 1.0),
            ('KPMP_Fibroblast', kpmp_degs['Fibroblast'][0], 1.2),
            ('KPMP_aPT', kpmp_degs['aPT'][0], 1.2),
            # GSE211785 strictly held out as external zero-leakage patient cohort!
        ],
        'LN': [
            ('LN_glom_GSE32591', geo_degs['LN_glom_GSE32591'][0], 1.2),
            ('LN_tub_GSE32591', geo_degs['LN_tub_GSE32591'][0], 1.2),
            ('LN_GSE112943', geo_degs['LN_GSE112943'][0], 1.0),
            ('ERCB_LN_glom_GSE104948', geo_degs['ERCB_LN_glom_GSE104948'][0], 1.0),
        ],
        'FSGS': [
            ('ERCB_FSGS_glom_22945', geo_degs['ERCB_FSGS_glom_22945'][0], 1.0),
            ('ERCB_FSGS_glom_24120', geo_degs['ERCB_FSGS_glom_24120'][0], 1.0),
            ('ERCB_FSGS_tub_22945', geo_degs['ERCB_FSGS_tub_22945'][0], 0.8),
            ('KPMP_Podocyte', kpmp_degs['Podocyte'][0], 1.0),
        ],
    }

    out_json = {'diseases': {}, 'kpmp_celltypes': {}, 'cohorts': {}}
    pos_controls = {
        'DKD': (['COL1A1', 'COL1A2', 'COL3A1', 'FN1', 'HAVCR1', 'LCN2', 'SPP1', 'TGFB1', 'TIMP1'], ['PPARGC1A', 'CPT1A', 'PPARA', 'SLC22A8', 'SLC34A1', 'CUBN', 'LRP2']),
        'CKD_Fibrosis': (['COL1A1', 'COL1A2', 'COL3A1', 'FN1', 'ACTA2', 'TGFB1', 'TIMP1', 'SERPINE1', 'HAVCR1'], ['PPARGC1A', 'CPT1A', 'PPARA', 'SLC22A8', 'CUBN', 'LRP2']),
        'LN': (['IFI27', 'IFI44', 'IFI44L', 'MX1', 'MX2', 'ISG15', 'STAT1', 'OAS1', 'OAS2', 'IFITM1'], []),
        'FSGS': (['COL1A1', 'COL3A1', 'FN1', 'SERPINE1', 'TIMP1', 'ACTA2', 'TGFB1'], ['NPHS1', 'NPHS2', 'PODXL', 'WT1', 'SYNPO', 'ACTN4']),
    }

    print('\n=== 4 MAJOR KIDNEY DISEASE CONSENSUS SIGNATURES ===', flush=True)
    for dname, members in disease_members.items():
        cdeg = stouffer_consensus(members)
        sd = extract_sig_dict(cdeg, dname, {'members': [m[0] for m in members]})
        out_json['diseases'][dname] = sd
        up_p, dn_p = pos_controls[dname]
        uh = [g for g in up_p if g in set(sd['up_300'])]
        dh = [g for g in dn_p if g in set(sd['down_300'])]
        print(f'  {dname}: tested={sd["n_genes_tested"]}, top300 pos_ctrl UP={uh}, DN={dh}')
        print(f'    top10 UP: {sd["up_150"][:10]}')
        print(f'    top10 DN: {sd["down_150"][:10]}')

    for ct in ['aPT', 'Fibroblast', 'Podocyte', 'Mesangial', 'GEnC']:
        deg, nd, nc = kpmp_degs[ct]
        out_json['kpmp_celltypes'][ct] = extract_sig_dict(deg, ct, {'n_case_donors': nd, 'n_ctrl_donors': nc, 'n_case_cells': kpmp_cells[ct]})

    for cname, (deg, nd, nc) in geo_degs.items():
        out_json['cohorts'][cname] = extract_sig_dict(deg, cname, {'n_dis': nd, 'n_ctl': nc})

    # Native gene-space coverage report!
    cg = pd.read_parquet(CORE_GENE_SPACE)
    lm978_set = set(norm_gene_index(cg.iloc[:978]['gene_symbol'].tolist(), sym_norm))
    m978 = np.load(ROOT / 'data/processed/human_kidney_perturb/measured_mask_978.npy')
    m1134 = np.load(ROOT / 'data/processed/human_kidney_perturb/measured_mask_1134.npy')
    ck_b = __import__('torch').load(RENCURE_CKPT / 'stageB_gse92743_b1b2_seed42.pt', map_location='cpu', weights_only=False) if False else None
    nonlm_all = cg.iloc[978:]  # exact order checked in step 4; approximate check here
    rc2070_set = set(norm_gene_index(cg['gene_symbol'].tolist(), sym_norm))
    gps_sel = set(norm_gene_index([x.strip() for x in (OUT_DIR / 'external/GPS/selected_genes_2198.csv').read_text().splitlines() if x.strip()], sym_norm))
    print('\n=== NATIVE GENE-SPACE COVERAGE OF TOP-300 DEGs ===')
    for dname, sd in out_json['diseases'].items():
        degs300 = set(sd['up_150']) | set(sd['down_150'])
        print(f'  {dname}: L1000/UniCure(978)={100*len(degs300 & lm978_set)/len(degs300):.1f}% | '
              f'GPS(2198)={100*len(degs300 & gps_sel)/len(degs300):.1f}% | '
              f'RenCure(~2113)={100*len(degs300 & rc2070_set)/len(degs300):.1f}%')

    (CACHE_DIR / 'disease_signatures.json').write_text(json.dumps(out_json))
    np.savez_compressed(
        CACHE_DIR / 'kpmp_celltype_x0.npz',
        lm_genes_978=np.array(lm_genes, dtype=object),
        Kidney_Cortex=gtex_kid_mean,
        KPMP_aPT=kpmp_x0['aPT'],
        KPMP_Fibroblast=kpmp_x0['Fibroblast'],
        KPMP_Podocyte=kpmp_x0['Podocyte'],
        KPMP_Mesangial=kpmp_x0['Mesangial'],
        KPMP_GEnC=kpmp_x0['GEnC'],
    )

    build_patient_cohorts(sym_norm, modules)
    print(f'\n[ALL DONE] in {time.time()-t0:.1f}s -> saved disease_signatures.json, kpmp_celltype_x0.npz, patient_cohorts.npz')


if __name__ == '__main__':
    main()
