"""One-time indexing script (run locally or in Google Colab) to build the Hybrid RAG store."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import faiss
import numpy as np

from src.data_processor import load_all_chunks, load_txt_chunks
from src.rag_engine import EMBEDDING_MODEL_NAME, _load_embedder, ask_question, build_and_save_index


def refresh_txt_index(data_dir: Path, out_dir: Path, chunk_size: int, overlap: int) -> None:
    """Fast-refresh only [TXT] chunks while keeping existing [CSV] vectors and SQLite DBs."""
    index_path = out_dir / "energy.index"
    chunks_path = out_dir / "chunks.pkl"
    meta_path = out_dir / "metadata.json"
    if not index_path.exists() or not chunks_path.exists():
        raise FileNotFoundError("Existing vector_store not found. Run `python build_index.py` first.")

    old_index = faiss.read_index(str(index_path))
    with chunks_path.open("rb") as f:
        old_chunks: list[str] = pickle.load(f)

    csv_indices = [i for i, c in enumerate(old_chunks) if not c.startswith("[TXT]")]
    csv_chunks = [old_chunks[i] for i in csv_indices]
    csv_vecs = np.vstack([old_index.reconstruct(i) for i in csv_indices]).astype("float32") if csv_indices else np.empty((0, old_index.d), dtype="float32")

    txt_files = list(data_dir.glob("*.txt"))
    txt_chunks = load_txt_chunks(txt_files, chunk_size=chunk_size, overlap=overlap)
    model = _load_embedder(EMBEDDING_MODEL_NAME)
    txt_vecs = (
        np.ascontiguousarray(
            model.encode(txt_chunks, batch_size=64, convert_to_numpy=True, normalize_embeddings=True),
            dtype="float32",
        )
        if txt_chunks
        else np.empty((0, old_index.d), dtype="float32")
    )

    merged_chunks = txt_chunks + csv_chunks
    merged_vecs = np.vstack([v for v in (txt_vecs, csv_vecs) if len(v) > 0]).astype("float32")

    new_index = faiss.IndexFlatL2(merged_vecs.shape[1])
    new_index.add(merged_vecs)
    faiss.write_index(new_index, str(index_path))
    with chunks_path.open("wb") as f:
        pickle.dump(merged_chunks, f)

    prev_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    prev_meta.update(
        {
            "total_chunks": len(merged_chunks),
            "txt_chunks": len(txt_chunks),
            "csv_chunks": len(csv_chunks),
        }
    )
    meta_path.write_text(json.dumps(prev_meta, indent=2), encoding="utf-8")
    print(f"Refreshed {len(txt_chunks)} [TXT] chunks across {len(txt_files)} files (total vectors: {len(merged_chunks)}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean energy data and build FAISS + SQLite Hybrid RAG store.")
    parser.add_argument("--data-dir", default="Data", help="Path to the Data directory")
    parser.add_argument("--index-dir", default="vector_store", help="Output directory for FAISS index & SQLite DB")
    parser.add_argument("--chunk-size", type=int, default=500, help="TXT chunk size in characters")
    parser.add_argument("--overlap", type=int, default=100, help="TXT chunk overlap in characters")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional extra sampled daily CSV rows in FAISS (0 keeps FAISS focused on summaries & all customers)",
    )
    parser.add_argument(
        "--no-households",
        action="store_true",
        help="Skip generating per-customer chunks in FAISS",
    )
    parser.add_argument(
        "--no-sqlite",
        action="store_true",
        help="Skip generating vector_store/energy_records.db (FAISS-only mode)",
    )
    parser.add_argument(
        "--txt-only",
        action="store_true",
        help="Fast-refresh only Data/*.txt chunks while preserving existing CSV vectors and SQLite DBs",
    )
    parser.add_argument(
        "--test-query",
        default="What is MAC001862 daily usage and how can I reduce AC electricity?",
        help="Optional retrieval sanity-check query after building the index",
    )
    args = parser.parse_args()

    out_dir = Path(args.index_dir)
    if args.txt_only:
        t0 = time.perf_counter()
        refresh_txt_index(Path(args.data_dir), out_dir, args.chunk_size, args.overlap)
        print(f"  -> Completed TXT refresh in {time.perf_counter() - t0:.2f}s.")
        if args.test_query:
            res = ask_question(args.test_query, top_k=4, retrieve_only=True, index_dir=out_dir)
            for src in res["retrieved_sources"]:
                print(f"  #{src['rank']} [{src['source_type']}] (sim={src['similarity']}): {src['text'][:140]}...")
        return
    sqlite_path = None if args.no_sqlite else out_dir / "energy_records.db"
    summary_sqlite_path = None if args.no_sqlite else out_dir / "energy_summary.db"

    t0 = time.perf_counter()
    print(f"Step 1/2: Loading daily + half-hourly datasets from '{Path(args.data_dir).resolve()}'...")
    chunks, data_stats = load_all_chunks(
        data_dir=args.data_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        max_rows=args.max_rows,
        include_household_summaries=not args.no_households,
        sqlite_path=sqlite_path,
        summary_sqlite_path=summary_sqlite_path,
    )
    print(
        f"  -> Processed {data_stats['txt_chunks']} [TXT] chunks and "
        f"{data_stats['csv_chunks']} [CSV] chunks ({data_stats['total_chunks']} total) "
        f"in {time.perf_counter() - t0:.2f}s."
    )
    if data_stats.get("daily_rows"):
        print(
            f"  -> Covered {data_stats.get('daily_files', 0)} block files "
            f"({data_stats.get('halfhourly_files', 0)} full half-hourly + "
            f"{data_stats.get('daily_files', 0) - data_stats.get('halfhourly_files', 0)} daily-only), "
            f"{data_stats.get('unique_customers', 0):,} customers, "
            f"{data_stats['daily_rows']:,} daily records."
        )
    if data_stats.get("summary_db"):
        print(f"  -> Deployable Summary DB : {data_stats['summary_db']}")
    if data_stats.get("sqlite_db"):
        print(f"  -> Full Local Daily DB   : {data_stats['sqlite_db']}")

    extra_meta = {
        "unique_customers": int(data_stats.get("unique_customers", 0)),
        "daily_rows": int(data_stats.get("daily_rows", 0)),
        "halfhourly_blocks": int(data_stats.get("halfhourly_files", 0)),
        "monthly_rows": int(data_stats.get("monthly_rows", 0)),
        "hourly_rows": int(data_stats.get("hourly_rows", 0)),
        "sqlite_enabled": bool(data_stats.get("summary_db") or data_stats.get("sqlite_db")),
    }

    t1 = time.perf_counter()
    print(f"Step 2/2: Generating embeddings and saving FAISS index to '{out_dir.resolve()}'...")
    index_stats = build_and_save_index(chunks, index_dir=out_dir, extra_metadata=extra_meta)
    print(
        f"  -> Saved {index_stats['total_chunks']} vectors (dim={index_stats['dimension']}) "
        f"in {time.perf_counter() - t1:.2f}s."
    )
    print(f"  -> Index file : {index_stats['index_path']}")
    print(f"  -> Chunks file: {index_stats['chunks_path']}")

    if args.test_query:
        print(f"\nSanity Check Retrieval Query: '{args.test_query}'")
        res = ask_question(args.test_query, top_k=4, retrieve_only=True, index_dir=out_dir)
        for src in res["retrieved_sources"]:
            print(f"  #{src['rank']} [{src['source_type']}] (sim={src['similarity']}): {src['text'][:150]}...")


if __name__ == "__main__":
    main()

