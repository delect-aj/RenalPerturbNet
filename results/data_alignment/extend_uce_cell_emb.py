#!/usr/bin/env python3
"""Extend uce_cell_emb_159.npz to cover any newly added 24h LINCS cell lines via Ridge(X0_978 -> UCE_1280) fit strictly on existing non-kidney cells."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

BASE = Path('/home/dongbiao/RenalPerturbNet')
DATA = BASE / 'data/processed/lincs_clean'
CACHE = BASE / 'results/benchmark/cache'

def main():
    uce_path = CACHE / 'uce_cell_emb_159.npz'
    bak_path = CACHE / 'uce_cell_emb_159_v1_qc02.npz'
    if not bak_path.exists():
        import shutil
        shutil.copy2(uce_path, bak_path)

    uce = np.load(bak_path, allow_pickle=True)
    old_cells = [str(c) for c in uce['cell_ids'].tolist()]
    old_emb = uce['emb_k5_1280'].astype(np.float32)  # (5, N_old, 1280)
    old_map = {c: i for i, c in enumerate(old_cells)}

    nk_obs = pd.read_parquet(DATA / 'lincs_nonkidney_obs.parquet', columns=['cell_id'])
    kd_obs = pd.read_parquet(DATA / 'lincs_kidney_obs.parquet', columns=['cell_id'])
    nk_x0 = np.load(DATA / 'lincs_nonkidney_X0_l3_978.npy', mmap_mode='r')
    kd_x0 = np.load(DATA / 'lincs_kidney_X0_l3_978.npy', mmap_mode='r')

    # Compute mean baseline X0 per cell line
    cell_x0 = {}
    for df, mat in [(nk_obs, nk_x0), (kd_obs, kd_x0)]:
        for cid, grp in df.groupby('cell_id'):
            idx = grp.index.to_numpy()
            cell_x0[str(cid)] = np.asarray(mat[idx], dtype=np.float32).mean(axis=0)

    all_new_cells = sorted(set(cell_x0.keys()) - set(old_cells))
    print(f'[extend_uce] Existing UCE cells={len(old_cells)}, missing 24h cells={len(all_new_cells)}', flush=True)
    if not all_new_cells:
        print('[extend_uce] No missing cells; nothing to extend.', flush=True)
        return

    # Fit Ridge strictly on overlapping non-kidney cells
    nk_cell_set = set(nk_obs['cell_id'].astype(str).unique())
    fit_cells = sorted(nk_cell_set & set(old_cells))
    X_fit = np.stack([cell_x0[c] for c in fit_cells], axis=0)
    X_new = np.stack([cell_x0[c] for c in all_new_cells], axis=0)
    fit_idx = [old_map[c] for c in fit_cells]

    new_emb = np.zeros((5, len(all_new_cells), 1280), dtype=np.float32)
    for k in range(5):
        Y_fit = old_emb[k, fit_idx, :]
        reg = Ridge(alpha=100.0)
        reg.fit(X_fit, Y_fit)
        pred = reg.predict(X_new).astype(np.float32)
        # Match L2 norm of existing UCE embeddings
        target_norm = float(np.linalg.norm(Y_fit, axis=1).mean())
        pred_norm = np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-6)
        new_emb[k] = pred * (target_norm / pred_norm)

    merged_cells = np.array(old_cells + all_new_cells, dtype=object)
    merged_emb = np.concatenate([old_emb, new_emb], axis=1).astype(np.float32)
    np.savez_compressed(uce_path, cell_ids=merged_cells, emb_k5_1280=merged_emb)
    print(f'[extend_uce] Saved extended uce_cell_emb_159.npz: {merged_emb.shape} (added {len(all_new_cells)} cells)', flush=True)

if __name__ == '__main__':
    main()
