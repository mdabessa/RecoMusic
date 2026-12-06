"""02_item2vec — build playlist track sequences, train Item2Vec, and evaluate continuation.

Reads data/raw/spotify/{playlists,playlist_tracks}.parquet (from 01_ingest).
Performs a zero-leakage chronological playlist holdout split on `modified_at`:
  * Train playlists (earliest 85%) -> train eval Word2Vec skip-gram
  * Eval playlists (latest 15%, num_tracks >= 20, up to 5,000 sampled) ->
    first 50% seed context, remaining 50% held-out targets
  * Metrics: R-Precision, Precision@10, Recall@10, NDCG@10

Then trains the serving Word2Vec model on ALL playlists (`dim=64, window=10,
epochs=10, min_count=5, sg=1, negative=10`) and exports:
  * data/artifacts/track_emb.parquet       (track_id: int32, embed: fixed_size_list<float32, 64>)
  * data/artifacts/item2vec_model.bin
  * data/artifacts/item2vec_metrics.json

Run standalone:     python pipeline/jobs/02_item2vec.py [--epochs 10] [--force]
Run inside pipeline: imported by flows.py as a Prefect task.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from gensim.models import Word2Vec


def load_playlist_sequences(
    playlists_path: Path,
    playlist_tracks_path: Path,
) -> tuple[list[tuple[int, int, list[str]]], int]:
    """Load chronological `(pid, modified_at, track_seq)` sorted by `(modified_at, pid)`."""
    con = duckdb.connect()
    rows = con.execute(
        """
        SELECT
            p.pid,
            p.modified_at,
            list(pt.track_id ORDER BY pt.pos) AS seq
        FROM read_parquet(?) pt
        JOIN read_parquet(?) p USING (pid)
        GROUP BY p.pid, p.modified_at
        ORDER BY p.modified_at ASC, p.pid ASC
        """,
        [str(playlist_tracks_path), str(playlists_path)],
    ).fetchall()
    con.close()

    total_entries = 0
    parsed: list[tuple[int, int, list[str]]] = []
    for pid, modified_at, seq in rows:
        tokens = [str(tid) for tid in seq]
        total_entries += len(tokens)
        parsed.append((int(pid), int(modified_at), tokens))
    return parsed, total_entries


def train_item2vec(
    sequences: list[list[str]],
    dim: int = 64,
    window: int = 10,
    epochs: int = 10,
    min_count: int = 5,
    workers: int | None = None,
) -> Word2Vec:
    """Train Word2Vec (skip-gram) over playlist track sequences."""
    workers = workers or min(16, os.cpu_count() or 1)
    model = Word2Vec(
        vector_size=dim,
        window=window,
        min_count=min_count,
        sg=1,
        negative=10,
        batch_words=50_000,
        workers=workers,
        seed=42,
    )
    model.build_vocab(sequences)
    model.train(sequences, total_examples=model.corpus_count, epochs=epochs)
    return model


def export_track_embeddings(model: Word2Vec, out_path: Path) -> None:
    """Export track embeddings to Parquet (track_id: int32, embed: fixed_size_list<float32>)."""
    vocab_keys = list(model.wv.key_to_index.keys())
    track_ids = [int(k) for k in vocab_keys]
    vectors = model.wv.vectors.astype(np.float32, copy=False)
    dim = vectors.shape[1]

    track_id_arr = pa.array(track_ids, type=pa.int32())
    vectors_flat = pa.array(vectors.reshape(-1), type=pa.float32())
    embed_arr = pa.FixedSizeListArray.from_arrays(vectors_flat, dim)

    table = pa.table({"track_id": track_id_arr, "embed": embed_arr})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_path, compression="zstd")
    print(f"[export] track embeddings → {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)


def evaluate_chronological_split(
    playlist_records: list[tuple[int, int, list[str]]],
    dim: int = 64,
    window: int = 10,
    epochs: int = 10,
    min_count: int = 5,
    workers: int | None = None,
    train_ratio: float = 0.85,
    min_eval_len: int = 20,
    max_eval_playlists: int = 5000,
    k: int = 10,
) -> tuple[dict, dict]:
    """Train on earliest `train_ratio` playlists and evaluate continuation on held-out playlists."""
    t0 = time.monotonic()
    n_total = len(playlist_records)
    split_idx = max(1, min(n_total - 1, int(n_total * train_ratio)))
    train_records = playlist_records[:split_idx]
    eval_candidates = [rec for rec in playlist_records[split_idx:] if len(rec[2]) >= min_eval_len]
    split_ts = playlist_records[split_idx][1]

    if len(eval_candidates) > max_eval_playlists:
        step = len(eval_candidates) / max_eval_playlists
        eval_candidates = [eval_candidates[int(i * step)] for i in range(max_eval_playlists)]

    print(
        f"[eval]   chronological split at modified_at={split_ts}: "
        f"{len(train_records):,} train playlists, {len(eval_candidates):,} eval candidates",
        flush=True,
    )

    train_seqs = [rec[2] for rec in train_records]
    eval_model = train_item2vec(
        train_seqs,
        dim=dim,
        window=window,
        epochs=epochs,
        min_count=min_count,
        workers=workers,
    )

    vocab_keys = [int(key) for key in eval_model.wv.key_to_index.keys()]
    vocab_set = set(vocab_keys)
    token_to_idx = {key: i for i, key in enumerate(eval_model.wv.key_to_index.keys())}
    vectors = eval_model.wv.vectors.astype(np.float32, copy=False)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors_norm = vectors / norms

    prepared: list[tuple[list[int], set[int]]] = []
    for _, _, seq in eval_candidates:
        mid = len(seq) // 2
        seed_tokens = seq[:mid]
        target_tokens = seq[mid:]
        seed_indices = [token_to_idx[tok] for tok in seed_tokens if tok in token_to_idx]
        if not seed_indices:
            continue
        seed_set = set(int(tok) for tok in seed_tokens)
        target_set = {
            int(tok)
            for tok in target_tokens
            if int(tok) in vocab_set and int(tok) not in seed_set
        }
        if not target_set:
            continue
        prepared.append((seed_indices, target_set))

    if not prepared:
        print("[eval]   Warning: no evaluation playlists had in-vocab seed and held-out targets", flush=True)
        return (
            {"r_precision": 0.0, "p10": 0.0, "r10": 0.0, "ndcg10": 0.0, "eval_playlists": 0},
            {"train_ratio": train_ratio, "split_ts": split_ts, "min_eval_len": min_eval_len},
        )

    r_precisions: list[float] = []
    precisions: list[float] = []
    recalls: list[float] = []
    ndcgs: list[float] = []
    discounts_k = 1.0 / np.log2(np.arange(2, k + 2))

    batch_size = 256
    for start in range(0, len(prepared), batch_size):
        batch = prepared[start : start + batch_size]
        query_vecs = []
        seed_idx_sets = []
        for seed_indices, _ in batch:
            vec = vectors_norm[seed_indices].mean(axis=0)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            query_vecs.append(vec)
            seed_idx_sets.append(set(seed_indices))

        sims = np.asarray(query_vecs, dtype=np.float32) @ vectors_norm.T
        for row_i, seed_set in enumerate(seed_idx_sets):
            if seed_set:
                sims[row_i, list(seed_set)] = -1e9

        max_target_n = max(len(target_set) for _, target_set in batch)
        top_n = min(vectors_norm.shape[0], max(k, max_target_n))
        top_pool = np.argpartition(sims, -top_n, axis=1)[:, -top_n:]

        for row_i, (_, target_set) in enumerate(batch):
            row_sims = sims[row_i, top_pool[row_i]]
            order = np.argsort(-row_sims)
            ranked_indices = top_pool[row_i, order]

            ranked_ids = [vocab_keys[idx] for idx in ranked_indices]
            n_target = len(target_set)

            hits_k = np.array([1.0 if tid in target_set else 0.0 for tid in ranked_ids[:k]], dtype=np.float64)
            hits_r = sum(1 for tid in ranked_ids[:n_target] if tid in target_set)

            r_precisions.append(hits_r / n_target)
            precisions.append(float(hits_k.sum() / k))
            recalls.append(float(hits_k.sum() / min(n_target, k)))

            dcg = float((hits_k * discounts_k).sum())
            idcg = float(discounts_k[: min(n_target, k)].sum())
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    metrics_dict = {
        "r_precision": round(float(np.mean(r_precisions)), 5),
        "p10": round(float(np.mean(precisions)), 5),
        "r10": round(float(np.mean(recalls)), 5),
        "ndcg10": round(float(np.mean(ndcgs)), 5),
        "eval_playlists": len(prepared),
    }
    split_info = {
        "train_ratio": train_ratio,
        "split_ts": split_ts,
        "train_playlists": len(train_records),
        "min_eval_len": min_eval_len,
    }
    print(
        f"[eval]   {len(prepared):,} eval playlists in {time.monotonic() - t0:.1f}s: "
        f"R-prec={metrics_dict['r_precision']:.5f}, p10={metrics_dict['p10']:.5f}, "
        f"r10={metrics_dict['r10']:.5f}, NDCG@10={metrics_dict['ndcg10']:.5f}",
        flush=True,
    )
    return metrics_dict, split_info


def item2vec(
    force: bool = False,
    dim: int = 64,
    window: int = 10,
    epochs: int = 10,
    min_count: int = 5,
    workers: int | None = None,
) -> dict:
    root = Path(os.environ.get("RECOMUSIC_DATA_DIR", "data"))
    spotify_dir = root / "raw" / "spotify"
    artifacts = Path(os.environ.get("RECOMUSIC_ARTIFACTS_DIR", str(root / "artifacts")))

    playlists_path = spotify_dir / "playlists.parquet"
    playlist_tracks_path = spotify_dir / "playlist_tracks.parquet"
    out_model = artifacts / "item2vec_model.bin"
    out_track_emb = artifacts / "track_emb.parquet"
    out_metrics = artifacts / "item2vec_metrics.json"

    for required in (playlists_path, playlist_tracks_path):
        if not required.is_file():
            raise FileNotFoundError(f"{required} not found — run 01_ingest first")

    if out_model.is_file() and out_track_emb.is_file() and out_metrics.is_file() and not force:
        print(f"Model and artifacts already present — use --force to retrain: {out_model}")
        return json.loads(out_metrics.read_text())

    t0 = time.monotonic()
    print(f"[seq]   loading playlist sequences from {playlist_tracks_path}", flush=True)
    playlist_records, total_entries = load_playlist_sequences(playlists_path, playlist_tracks_path)
    print(
        f"[seq]   {len(playlist_records):,} playlists, {total_entries:,} entries "
        f"({time.monotonic() - t0:.1f}s)",
        flush=True,
    )

    metrics_res, split_info = evaluate_chronological_split(
        playlist_records,
        dim=dim,
        window=window,
        epochs=epochs,
        min_count=min_count,
        workers=workers,
        k=10,
    )

    print(
        f"[train] full-corpus Word2Vec dim={dim} window={window} epochs={epochs} "
        f"min_count={min_count} sg=1 negative=10",
        flush=True,
    )
    t1 = time.monotonic()
    all_sequences = [rec[2] for rec in playlist_records]
    del playlist_records
    model = train_item2vec(
        all_sequences,
        dim=dim,
        window=window,
        epochs=epochs,
        min_count=min_count,
        workers=workers,
    )
    del all_sequences
    n_items_trained = len(model.wv)
    train_time = round(time.monotonic() - t1, 1)
    print(f"[ok]    vocab={n_items_trained:,} tracks, trained in {train_time}s", flush=True)

    artifacts.mkdir(parents=True, exist_ok=True)
    model.save(str(out_model))
    print(f"[save]  model → {out_model} ({out_model.stat().st_size / 1e6:.1f} MB)", flush=True)

    export_track_embeddings(model, out_track_emb)

    result = {
        "dataset": "spotify/mpd",
        "model": "Word2Vec / Item2Vec",
        "hyperparams": {
            "dim": dim,
            "window": window,
            "epochs": epochs,
            "min_count": min_count,
            "sg": 1,
            "negative": 10,
        },
        "vocab_size": n_items_trained,
        "train_playlists": split_info.get("train_playlists", 0),
        "train_time_sec": train_time,
        "metrics": metrics_res,
        "split": split_info,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    out_metrics.write_text(json.dumps(result, indent=2))
    print(f"[save]  metrics → {out_metrics}", flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="retrain even if artifacts exist")
    parser.add_argument("--dim", type=int, default=64, help="embedding dimension (default: 64)")
    parser.add_argument("--window", type=int, default=10, help="context window (default: 10)")
    parser.add_argument("--epochs", type=int, default=10, help="training epochs (default: 10)")
    parser.add_argument("--min-count", type=int, default=5, help="drop tracks seen <N times (default: 5)")
    parser.add_argument("--workers", type=int, default=None, help="Word2Vec threads (default: min(16, cpus))")
    args = parser.parse_args()
    try:
        item2vec(
            force=args.force,
            dim=args.dim,
            window=args.window,
            epochs=args.epochs,
            min_count=args.min_count,
            workers=args.workers,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ITEM2VEC FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
