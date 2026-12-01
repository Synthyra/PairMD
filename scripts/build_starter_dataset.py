"""Build the unified, zero-leakage Synthyra/PairMD-Starter dataset and precompute frozen ESMC-300 embeddings.

Streams each source entry-by-entry (deleting raw archives immediately to protect disk), extracts
float32 N/CA/C/SC coordinates (exact SE(3) frames by default) plus mdCATH CA atomic forces, runs
unified MMseqs2 c30 + CATH/interface connected-component splitting, caches frozen ESMC-300
layer-23 (960-d) + ESMFold2-300 structure-stream (256-d) embeddings in bfloat16, and optionally
pushes the finished dataset to Hugging Face.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import h5py
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from pathlib import Path
from typing import Any

from pairmd.data.builders import (
    finalize_splits_and_manifest,
    ingest_atlas,
    ingest_dynarepo,
    ingest_mdcath,
    ingest_skempi2,
)
from pairmd.data.splits import ChainRecord, SystemRecord
from pairmd.embeddings import ESMC300StreamExtractor, canonical_sequence, sequence_sha256, write_embedding_cache


def ingest_db55_and_pinder_metadata(out_dir: Path) -> tuple[list[SystemRecord], dict[str, str]]:
    """Ingest DB5.5 unbound-bound benchmark table (CC BY 4.0) and PINDER-test anchor IDs."""
    records: list[SystemRecord] = []
    seqs: dict[str, str] = {}

    # 1. DB5.5 official table from Weng Lab (CC BY 4.0) + RCSB FASTA sequences.
    db55_rows: list[dict[str, Any]] = []
    try:
        import openpyxl

        resp = requests.get("https://zlab.wenglab.org/benchmark/Table_BM5.5.xlsx", timeout=25)
        if resp.status_code == 200:
            wb = openpyxl.load_workbook(io.BytesIO(resp.content), read_only=True, data_only=True)
            ws = wb.active
            header: list[str] = []
            for row in ws.iter_rows(values_only=True):
                vals = ["" if v is None else str(v).strip() for v in row]
                if not any(vals):
                    continue
                if not header and any("Complex" in v or "PDB" in v for v in vals):
                    header = vals
                    continue
                if header:
                    rec_d = {header[k]: vals[k] for k in range(min(len(header), len(vals)))}
                    complex_id = next((v for k, v in rec_d.items() if "Complex" in k or "PDB" in k), "")
                    m = re.match(r"^([0-9][A-Za-z0-9]{3})_([A-Za-z0-9]+):([A-Za-z0-9]+)$", complex_id)
                    if m:
                        db55_rows.append(
                            {
                                "complex_id": complex_id,
                                "pdb": m.group(1).upper(),
                                "ch_a": m.group(2),
                                "ch_b": m.group(3),
                                "category": next((v for k, v in rec_d.items() if "Diff" in k or "Cat" in k), ""),
                                "license_tag": "CC BY 4.0",
                            }
                        )
    except Exception:
        pass

    if db55_rows:
        pq.write_table(pa.Table.from_pylist(db55_rows), out_dir / "db55_manifest.parquet")

    # 2. PINDER-test de-leaked anchor manifest (CC BY 4.0) via PINDER public R2 index if reachable.
    pinder_rows: list[dict[str, Any]] = []
    try:
        from huggingface_hub import hf_hub_download

        for repo_candidate in ("pinder-org/pinder",):
            try:
                p_idx = hf_hub_download(repo_candidate, "index.1.csv.gz", repo_type="dataset")
                import gzip
                import csv

                with gzip.open(p_idx, "rt", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        if row.get("split") == "test":
                            pinder_rows.append(row)
                break
            except Exception:
                pass
    except Exception:
        pass

    if pinder_rows:
        pq.write_table(pa.Table.from_pylist(pinder_rows[:2000]), out_dir / "pinder_test_manifest.parquet")
        for row in pinder_rows[:500]:
            sa = canonical_sequence(row.get("receptor_seq", "") or row.get("seq_R", ""))
            sb = canonical_sequence(row.get("ligand_seq", "") or row.get("seq_L", ""))
            if len(sa) >= 20 and len(sb) >= 20 and len(sa) <= 2040 and len(sb) <= 2040:
                ha, hb = sequence_sha256(sa), sequence_sha256(sb)
                seqs[ha] = sa
                seqs[hb] = sb
                sid = f"pinder_test__{row.get('id', len(records))}"
                records.append(
                    SystemRecord(
                        system_id=sid,
                        source="pinder_test",
                        license_tag="CC BY 4.0",
                        is_pair=True,
                        chain_a=ChainRecord.build(f"{sid}:A", sa, source="pinder_test"),
                        chain_b=ChainRecord.build(f"{sid}:B", sb, source="pinder_test"),
                        interface_cluster=str(row.get("cluster_id", sid)),
                        anchor_split="test",
                    )
                )

    return records, seqs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Synthyra/PairMD-Starter dataset and ESMC-300 cache.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--hf-cache-dir", type=Path, default=None)
    parser.add_argument("--atlas-max", type=int, default=1390)
    parser.add_argument("--mdcath-max", type=int, default=200)
    parser.add_argument("--dynarepo-max", type=int, default=930)
    parser.add_argument("--max-frames", type=int, default=48)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push-hf", type=str, default=None, help="Public HF dataset repo ID (e.g. Synthyra/PairMD-Starter)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    traj_h5 = args.out_dir / "trajectories.h5"
    emb_h5 = args.out_dir / "embeddings_esmc300_l23_struct.h5"
    manifest_pq = args.out_dir / "manifest.parquet"
    skempi_pq = args.out_dir / "skempi2.parquet"

    all_records: list[SystemRecord] = []
    unique_seqs: dict[str, str] = {}

    with h5py.File(traj_h5, "a") as h5:
        print(f"[1/6] Ingesting DynaRepo Apache-2.0 complexes (max={args.dynarepo_max})...", flush=True)
        dr_recs = ingest_dynarepo(h5, max_entries=args.dynarepo_max, max_frames=args.max_frames, workers=args.workers)
        print(f"  DynaRepo ingested: {len(dr_recs)} systems ({sum(r.is_pair for r in dr_recs)} pairs)", flush=True)
        all_records.extend(dr_recs)

        print(f"[2/6] Ingesting mdCATH CC BY 4.0 domains with forces (max={args.mdcath_max})...", flush=True)
        mc_recs = ingest_mdcath(h5, max_domains=args.mdcath_max, max_frames=args.max_frames)
        print(f"  mdCATH ingested: {len(mc_recs)} force-labeled domains", flush=True)
        all_records.extend(mc_recs)

        print(f"[3/6] Ingesting ATLAS CC BY 4.0 monomer trajectories (max={args.atlas_max})...", flush=True)
        at_recs = ingest_atlas(h5, max_entries=args.atlas_max, max_frames=args.max_frames, workers=args.workers)
        print(f"  ATLAS ingested: {len(at_recs)} chains", flush=True)
        all_records.extend(at_recs)

    print("[4/6] Ingesting SKEMPI 2.0 kinetics/ddG + DB5.5 + PINDER-test anchors...", flush=True)
    sk_recs, sk_seqs = ingest_skempi2(skempi_pq)
    print(f"  SKEMPI 2.0 unique complexes: {len(sk_recs)}", flush=True)
    all_records.extend(sk_recs)
    unique_seqs.update(sk_seqs)

    pin_recs, pin_seqs = ingest_db55_and_pinder_metadata(args.out_dir)
    print(f"  PINDER-test anchors: {len(pin_recs)}", flush=True)
    all_records.extend(pin_recs)
    unique_seqs.update(pin_seqs)

    for rec in all_records:
        unique_seqs[rec.chain_a.seq_hash] = rec.chain_a.sequence
        if rec.chain_b is not None:
            unique_seqs[rec.chain_b.seq_hash] = rec.chain_b.sequence

    print(f"[5/6] Running unified zero-leakage MMseqs2 c30 + interface split across {len(all_records)} systems ({len(unique_seqs)} unique chains)...", flush=True)
    split_counts = finalize_splits_and_manifest(
        traj_h5,
        all_records,
        manifest_pq,
        skempi_parquet=skempi_pq,
        seed=args.seed,
        use_mmseqs=True,
    )
    print(f"  Unified split counts: {split_counts}", flush=True)

    print(f"[6/6] Precomputing frozen ESMC-300 layer-23 + ESMFold2-300 structure stream for {len(unique_seqs)} unique chains...", flush=True)
    extractor = ESMC300StreamExtractor(cache_dir=args.hf_cache_dir, device="cuda")
    n_written = write_embedding_cache(emb_h5, unique_seqs, extractor)
    elapsed_min = (time.perf_counter() - t0) / 60.0
    print(f"  Embedded {n_written} new unique chains in {elapsed_min:.1f} min total build time.", flush=True)

    stats = {
        "total_systems": len(all_records),
        "n_pairs": sum(r.is_pair for r in all_records),
        "n_monomers": sum(not r.is_pair for r in all_records),
        "n_unique_chains": len(unique_seqs),
        "by_source": {
            src: sum(1 for r in all_records if r.source == src)
            for src in sorted({r.source for r in all_records})
        },
        "split_counts": split_counts,
        "build_minutes": round(elapsed_min, 2),
    }
    (args.out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)

    if args.push_hf:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.push_hf, repo_type="dataset", private=False, exist_ok=True)
        card = _render_dataset_card(args.push_hf, stats)
        (args.out_dir / "README.md").write_text(card, encoding="utf-8")
        commit_info = api.upload_folder(
            folder_path=str(args.out_dir),
            repo_id=args.push_hf,
            repo_type="dataset",
            commit_message="Upload unified zero-leakage PairMD-Starter dataset and ESMC-300 L23+struct cache",
        )
        print(f"PUSHED TO HF: {args.push_hf} @ {commit_info.oid}", flush=True)
        (args.out_dir / "hf_revision.txt").write_text(str(commit_info.oid) + "\n", encoding="utf-8")


def _render_dataset_card(repo_id: str, stats: dict[str, Any]) -> str:
    src_lines = "\n".join(f"- `{k}`: {v} systems" for k, v in stats["by_source"].items())
    return f"""---
license: mit
task_categories:
  - other
tags:
  - biology
  - protein-dynamics
  - molecular-dynamics
  - esmc-300
  - protein-protein-interactions
pretty_name: PairMD-Starter
---

# {repo_id}

Unified, zero-leakage protein monomer and protein-protein complex coarse-grained molecular dynamics (MD) starter dataset with precomputed frozen `ESMC-300` layer-23 (`960-d`) and `ESMFold2-300` structure-stream (`256-d`) embeddings in `bfloat16`.

## At a Glance

- **Total systems:** {stats['total_systems']} ({stats['n_pairs']} protein pairs, {stats['n_monomers']} monomers)
- **Unique canonical chains embedded:** {stats['n_unique_chains']}
- **Splits (`unified_c30_interface_v1`):** `train={stats['split_counts'].get('train', 0)}`, `val={stats['split_counts'].get('val', 0)}`, `test={stats['split_counts'].get('test', 0)}`
- **Coordinate representation:** `float32` `N, C_alpha, C, SC` arrays (supporting native `SE(3)` rigid residue frames and 1-bead/2-bead CG models) plus `C_alpha` atomic forces (`mdCATH`).

## Sources and Licenses

Every entry carries an explicit per-row `license_tag` in `manifest.parquet` and `trajectories.h5`:
{src_lines}

- `ATLAS` (Vander Meersche et al., *NAR* 2024): `CC BY 4.0`
- `mdCATH` (Mirarchi et al., *Sci. Data* 2024): `CC BY 4.0`
- `DynaRepo` (Mokhtari et al., Inria, *NAR* 2026): `Apache-2.0` (filtered strictly to Apache-2.0 licensed entries via live REST API metadata)
- `SKEMPI 2.0` (Jankauskaite et al., *Bioinformatics* 2019): `CC BY 4.0`
- `DB5.5` (Vreven et al., 2015; Guest et al., 2021) and `PINDER` (Kovtun et al., 2024): `CC BY 4.0`

## Homology Leakage Control

All unique chains across every source were clustered jointly with `MMseqs2` (`--min-seq-id 0.30 -c 0.80`) and closed under CATH superfamily, complex co-occurrence, and interface-cluster edges via connected components (`src/pairmd/data/splits.py`). Entire connected components stay inside a single split, preventing sequence homology leakage, partner-overlap leakage, and monomer-to-complex transitivity leakage.

## Files

- `trajectories.h5`: `N, C_alpha, C, SC` coordinates (`float32`), optional `forces_ca` (`mdCATH`), per-residue `rmsf`, and pair summaries (`fnat_mean`, `irmsd_q50`, `irmsd_q90`).
- `embeddings_esmc300_l23_struct.h5`: Frozen `ESMC-300` layer-23 (`960-d`) and `ESMFold2-300` structure-stream (`256-d`) residue tensors stored as `bfloat16` (`uint16` raw bits), keyed by sequence SHA-256.
- `manifest.parquet`: System-level metadata, split assignment, cluster ID, sequence hashes, and license tags.
- `skempi2.parquet`: Experimental `k_on`, `k_off`, and `ddG` annotations aligned to unified cluster splits.
"""


if __name__ == "__main__":
    main()
