import json
from pathlib import Path
from Bio import Entrez

Entrez.email = "renalperturb@example.org"
query = (
    '("HK-2" OR "HK2" OR "RPTEC" OR "podocyte" OR "mesangial" OR '
    '"glomerular endothelial" OR "kidney organoid") AND '
    '("RNA-seq" OR "expression profiling by high throughput sequencing") AND '
    '("treated" OR "treatment" OR "inhibitor" OR "drug" OR "compound" OR "DMSO") AND '
    '"Homo sapiens"[Organism]'
)
h = Entrez.esearch(db="gds", term=query + " AND gse[Entry Type]", retmax=500)
rec = Entrez.read(h)
h.close()
ids = rec["IdList"]
print(f"Found {rec['Count']} GSE entries (fetched {len(ids)} IDs)")

summaries = []
for i in range(0, len(ids), 100):
    sh = Entrez.esummary(db="gds", id=",".join(ids[i:i+100]))
    summaries.extend(Entrez.read(sh))
    sh.close()

out = []
for s in summaries:
    out.append({
        "gse": str(s.get("Accession", "")),
        "title": str(s.get("title", "")),
        "n_samples": int(s.get("n_samples", 0) or 0),
        "gpl": str(s.get("GPL", "")),
        "supp": str(s.get("suppFile", "")),
        "ftplink": str(s.get("FTPLink", "")),
        "summary": str(s.get("summary", ""))[:500],
    })

dest = Path("/public/home/dongb/RenalPerturbNet/data/raw/geo_renal_perturb/entrez_gse_candidates.json")
dest.write_text(json.dumps(out, indent=2, ensure_ascii=False))
for row in out[:35]:
    print(f"  {row['gse']} (n={row['n_samples']}, supp={row['supp']}): {row['title'][:90]}")
