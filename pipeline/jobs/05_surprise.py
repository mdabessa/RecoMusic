"""05_surprise — serendipity playlist continuation: relevance + novelty + diversity scoring.

Reads:
  data/raw/spotify/playlists.parquet
  data/raw/spotify/playlist_tracks.parquet
  data/raw/spotify/tracks.parquet
  data/artifacts/track_emb.parquet
  data/artifacts/playlists_index.parquet
  (optional) data/raw/spotify/audio_features.parquet

For each serving playlist in `playlists_index.parquet`:
  1. Generate top-M (`--candidate-pool`, default 150) unseen candidates from Item2Vec
  2. Score relevance (Item2Vec cosine similarity to playlist centroid),
     novelty (9-dim audio feature distance when `audio_features.parquet` exists,
     else `0.5 * (1 - cos(cand, centroid)) + 0.5 * (1 - log1p(pop)/max_log_pop)`),
     and diversity (`1 - max_h cos(cand, seed_track_h)`)
  3. Prefer candidates from unseen artists (`is_new_artist == True`), backfilling
     only if fewer than `top_k` new-artist candidates exist
  4. Per-playlist min-max normalize relevance, novelty, diversity to [0, 1] and
     combine: `score = alpha * rel_norm + beta * nov_norm + gamma * div_norm`

Evaluates Baseline vs Surprise (`@10` and `@20`) on the chronological playlist
holdout split (`modified_at >= split_ts` from `item2vec_metrics.json`, first-half
seed -> second-half ground truth) and exports:
  data/artifacts/surprise/part-000.parquet ... part-099.parquet   (key: pid % 100)
  data/artifacts/surprise_manifest.json
  data/artifacts/surprise_metrics.json

Run standalone:     python pipeline/jobs/05_surprise.py [--force]
Run inside pipeline: imported by flows.py as a Prefect task.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ALPHA = 0.5
BETA = 0.3
GAMMA = 0.2

NOVELTY_THRESHOLD = 0.5
RELEVANCE_THRESHOLD = 0.5
MAX_DIVERSITY_HISTORY = 200

SURPRISE_SCHEMA = pa.schema(
    [
        ("pid", pa.int32()),
        ("track_id", pa.int32()),
        ("track_uri", pa.string()),
        ("track_name", pa.string()),
        ("artist_id", pa.int32()),
        ("artist_name", pa.string()),
        ("album_name", pa.string()),
        ("duration_ms", pa.int32()),
        ("score", pa.float32()),
        ("relevance", pa.float32()),
        ("novelty", pa.float32()),
        ("diversity", pa.float32()),
        ("rank", pa.int32()),
        ("is_new_artist", pa.bool_()),
        ("is_novel", pa.bool_()),
        ("is_relevant", pa.bool_()),
        ("is_serendipitous", pa.bool_()),
    ]
)


def _load_embeddings(emb_path: Path) -> tuple[np.ndarray, dict[int, int], list[int]]:
    """Load L2-normalized Item2Vec track embeddings."""
    table = pq.read_table(emb_path)
    track_ids = table.column("track_id").to_numpy()
    combined = table.column("embed").combine_chunks()
    dim = int(combined.type.list_size)
    vals = combined.values.to_numpy(zero_copy_only=False)

    e = vals.reshape(len(track_ids), dim).astype(np.float32, copy=False)
    norms = np.linalg.norm(e, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    e = e / norms

    track_to_idx = {int(tid): i for i, tid in enumerate(track_ids)}
    idx_to_track = [int(tid) for tid in track_ids]
    return e, track_to_idx, idx_to_track


def _load_audio_features(
    audio_path: Path,
) -> tuple[np.ndarray | None, dict[int, int]]:
    """Load optional standardized 9-dim audio feature vectors if present."""
    if not audio_path.is_file():
        return None, {}
    table = pq.read_table(audio_path, columns=["track_id", "embed"])
    tids = table.column("track_id").to_numpy()
    combined = table.column("embed").combine_chunks()
    dim = int(combined.type.list_size)
    vals = combined.values.to_numpy(zero_copy_only=False)
    e = vals.reshape(len(tids), dim).astype(np.float32, copy=False)
    norms = np.linalg.norm(e, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    e = e / norms
    return e, {int(tid): i for i, tid in enumerate(tids)}


def _load_track_metadata(
    tracks_path: Path,
) -> tuple[dict[int, tuple[str, str, int, str, str, int, int]], float]:
    """Load track metadata + `max_log_pop` for popularity debiasing."""
    table = pq.read_table(
        tracks_path,
        columns=[
            "track_id",
            "track_uri",
            "track_name",
            "artist_id",
            "artist_name",
            "album_name",
            "duration_ms",
            "playlist_count",
        ],
    )
    tids = table.column("track_id").to_pylist()
    uris = table.column("track_uri").to_pylist()
    tnames = table.column("track_name").to_pylist()
    aids = table.column("artist_id").to_pylist()
    anames = table.column("artist_name").to_pylist()
    albums = table.column("album_name").to_pylist()
    durs = table.column("duration_ms").to_pylist()
    pcounts = table.column("playlist_count").to_pylist()

    meta: dict[int, tuple[str, str, int, str, str, int, int]] = {}
    max_pop = 1
    for tid, uri, tname, aid, aname, album, dur, pcnt in zip(
        tids, uris, tnames, aids, anames, albums, durs, pcounts
    ):
        pcnt_i = max(0, int(pcnt))
        if pcnt_i > max_pop:
            max_pop = pcnt_i
        meta[int(tid)] = (uri, tname, int(aid), aname, album, int(dur), pcnt_i)

    max_log_pop = max(1.0, math.log1p(max_pop))
    return meta, max_log_pop


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo <= 1e-12:
        return np.ones_like(arr, dtype=np.float32) * 0.5
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _generate_candidates_batch(
    playlists: list[tuple[int, list[int]]],
    vectors: np.ndarray,
    track_to_idx: dict[int, int],
    idx_to_track: list[int],
    candidate_pool: int,
    batch_size: int = 256,
) -> dict[int, tuple[np.ndarray, list[tuple[int, float]]]]:
    """Return `pid -> (centroid_vec, [(cand_tid, raw_rel), ...])` for each playlist."""
    out: dict[int, tuple[np.ndarray, list[tuple[int, float]]]] = {}
    k_eff = min(candidate_pool, vectors.shape[0])

    for start in range(0, len(playlists), batch_size):
        batch = playlists[start : start + batch_size]
        query_vecs: list[np.ndarray] = []
        seen_sets: list[set[int]] = []

        for _, seq in batch:
            indices = [track_to_idx[tid] for tid in seq if tid in track_to_idx]
            seen_sets.append(set(indices))
            if indices:
                vec = vectors[indices].mean(axis=0)
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vec = vec / norm
                query_vecs.append(vec.astype(np.float32, copy=False))
            else:
                query_vecs.append(np.zeros(vectors.shape[1], dtype=np.float32))

        q_mat = np.asarray(query_vecs, dtype=np.float32)
        sims = q_mat @ vectors.T
        for row_i, seen_set in enumerate(seen_sets):
            if seen_set:
                sims[row_i, list(seen_set)] = -1e9

        top_pool = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]
        for row_i, (pid, _) in enumerate(batch):
            row_sims = sims[row_i, top_pool[row_i]]
            order = np.argsort(-row_sims)
            ranked = top_pool[row_i, order]
            cands: list[tuple[int, float]] = []
            for idx in ranked:
                sim_val = float(sims[row_i, idx])
                if sim_val <= -1e8:
                    continue
                cands.append((idx_to_track[int(idx)], _clamp01(sim_val)))
            out[pid] = (query_vecs[row_i], cands)

    return out


def _score_playlist_candidates(
    pid: int,
    seed_seq: list[int],
    centroid: np.ndarray,
    cands: list[tuple[int, float]],
    vectors: np.ndarray,
    track_to_idx: dict[int, int],
    track_meta: dict[int, tuple[str, str, int, str, str, int, int]],
    max_log_pop: float,
    audio_vectors: np.ndarray | None,
    audio_to_idx: dict[int, int],
    top_k: int,
    alpha: float,
    beta: float,
    gamma: float,
) -> tuple[list[dict], list[dict]]:
    """Compute `(surprise_rows, baseline_rows)` with metadata & component scores."""
    if not cands:
        return [], []

    seed_artists = {track_meta[tid][2] for tid in seed_seq if tid in track_meta}
    seed_emb_indices = [track_to_idx[tid] for tid in seed_seq[-MAX_DIVERSITY_HISTORY:] if tid in track_to_idx]
    seed_emb_mat = vectors[seed_emb_indices] if seed_emb_indices else None

    audio_centroid: np.ndarray | None = None
    seed_audio_mat: np.ndarray | None = None
    if audio_vectors is not None and audio_to_idx:
        a_indices = [audio_to_idx[tid] for tid in seed_seq[-MAX_DIVERSITY_HISTORY:] if tid in audio_to_idx]
        if a_indices:
            seed_audio_mat = audio_vectors[a_indices]
            ac = seed_audio_mat.mean(axis=0)
            ac_norm = float(np.linalg.norm(ac))
            if ac_norm > 0:
                audio_centroid = (ac / ac_norm).astype(np.float32)

    cand_records: list[dict] = []
    rels = np.empty(len(cands), dtype=np.float32)
    novs = np.empty(len(cands), dtype=np.float32)
    divs = np.empty(len(cands), dtype=np.float32)

    for i, (tid, rel_val) in enumerate(cands):
        uri, tname, aid, aname, album, dur, pop = track_meta[tid]
        is_new_artist = aid not in seed_artists

        # Relevance: clamped Item2Vec cosine similarity
        rel_f = float(rel_val)

        # Novelty & Diversity: use 9-dim audio space when available, else Item2Vec + log-pop debias
        a_idx = audio_to_idx.get(tid) if audio_vectors is not None else None
        if a_idx is not None and audio_centroid is not None and seed_audio_mat is not None:
            avec = audio_vectors[a_idx]
            nov_f = _clamp01(1.0 - float(np.dot(avec, audio_centroid)))
            div_f = _clamp01(1.0 - float(np.max(seed_audio_mat @ avec)))
        else:
            pop_novelty = 1.0 - min(1.0, math.log1p(pop) / max_log_pop)
            nov_f = _clamp01(0.5 * (1.0 - rel_f) + 0.5 * pop_novelty)
            t_idx = track_to_idx[tid]
            if seed_emb_mat is not None:
                max_hist_cos = _clamp01(float(np.max(seed_emb_mat @ vectors[t_idx])))
                div_f = _clamp01(1.0 - max_hist_cos)
            else:
                div_f = 1.0 - rel_f

        rels[i] = rel_f
        novs[i] = nov_f
        divs[i] = div_f
        cand_records.append(
            {
                "pid": pid,
                "track_id": tid,
                "track_uri": uri,
                "track_name": tname,
                "artist_id": aid,
                "artist_name": aname,
                "album_name": album,
                "duration_ms": dur,
                "relevance": rel_f,
                "novelty": nov_f,
                "diversity": div_f,
                "is_new_artist": is_new_artist,
                "is_novel": False,
                "is_relevant": rel_f >= RELEVANCE_THRESHOLD,
                "is_serendipitous": False,
            }
        )

    rel_norm = _minmax_norm(rels)
    nov_norm = _minmax_norm(novs)
    div_norm = _minmax_norm(divs)
    scores = alpha * rel_norm + beta * nov_norm + gamma * div_norm

    for i, rec in enumerate(cand_records):
        rec["score"] = float(scores[i])
        is_novel = (
            float(rec["novelty"]) >= NOVELTY_THRESHOLD
            if audio_vectors is not None
            else float(nov_norm[i]) >= 0.5
        )
        rec["is_novel"] = is_novel
        rec["is_serendipitous"] = bool(rec["is_new_artist"]) and is_novel and bool(rec["is_relevant"])

    # Baseline top-K (pure Item2Vec order, annotated with novelty/diversity/new_artist)
    baseline_rows = [dict(rec, rank=rank_i) for rank_i, rec in enumerate(cand_records[:top_k], start=1)]

    # Surprise top-K: prefer unseen artists before backfilling
    new_artist_rows = [dict(rec) for rec in cand_records if rec["is_new_artist"]]
    seen_artist_rows = [dict(rec) for rec in cand_records if not rec["is_new_artist"]]
    new_artist_rows.sort(key=lambda r: -r["score"])
    if len(new_artist_rows) >= top_k:
        chosen = new_artist_rows[:top_k]
    else:
        seen_artist_rows.sort(key=lambda r: -r["score"])
        chosen = new_artist_rows + seen_artist_rows[: top_k - len(new_artist_rows)]

    for rank_i, rec in enumerate(chosen, start=1):
        rec["rank"] = rank_i

    return chosen, baseline_rows


def _compute_list_metrics(
    recs: list[dict],
    target_tids: set[int],
    baseline_tid_set: set[int],
    k: int,
) -> dict[str, float]:
    """Compute ranking, novelty, diversity, and serendipity metrics at cutoff k."""
    top_recs = recs[:k]
    if not top_recs:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "ndcg": 0.0,
            "r_precision": 0.0,
            "novelty": 0.0,
            "diversity": 0.0,
            "new_artist_rate": 0.0,
            "serendipity": 0.0,
            "unexpected_hit_rate": 0.0,
            "predicted_serendipity": 0.0,
        }

    discounts = 1.0 / np.log2(np.arange(2, len(top_recs) + 2))
    hits = np.array([1.0 if r["track_id"] in target_tids else 0.0 for r in top_recs], dtype=np.float64)
    n_pos = len(target_tids)
    precision = float(hits.sum() / k)
    recall = float(hits.sum() / min(n_pos, k)) if n_pos > 0 else 0.0
    dcg = float((hits * discounts).sum())
    idcg = float((1.0 / np.log2(np.arange(2, min(n_pos, k) + 2))).sum()) if n_pos > 0 else 0.0
    ndcg = dcg / idcg if idcg > 0 else 0.0

    r_cutoff = min(n_pos, len(recs))
    r_prec = (
        sum(1 for r in recs[:r_cutoff] if r["track_id"] in target_tids) / n_pos
        if n_pos > 0
        else 0.0
    )

    novs = [r["novelty"] for r in top_recs]
    divs = [r["diversity"] for r in top_recs]
    new_arts = [1.0 if r["is_new_artist"] else 0.0 for r in top_recs]
    ser_hits = [
        (1.0 if r["track_id"] in target_tids else 0.0)
        * float(r["novelty"])
        * (1.0 if r["is_new_artist"] else 0.0)
        for r in top_recs
    ]
    unexp_hits = [
        1.0 if (r["track_id"] in target_tids and r["track_id"] not in baseline_tid_set) else 0.0
        for r in top_recs
    ]
    pred_ser = [max(0.0, float(r["relevance"])) * float(r["novelty"]) for r in top_recs]

    return {
        "precision": precision,
        "recall": recall,
        "ndcg": ndcg,
        "r_precision": float(r_prec),
        "novelty": float(np.mean(novs)) if novs else 0.0,
        "diversity": float(np.mean(divs)) if divs else 0.0,
        "new_artist_rate": float(np.mean(new_arts)),
        "serendipity": float(sum(ser_hits) / k),
        "unexpected_hit_rate": float(sum(unexp_hits) / k),
        "predicted_serendipity": float(np.mean(pred_ser)),
    }


def evaluate_surprise_split(
    playlists_path: Path,
    playlist_tracks_path: Path,
    item2vec_metrics_path: Path,
    vectors: np.ndarray,
    track_to_idx: dict[int, int],
    idx_to_track: list[int],
    track_meta: dict[int, tuple[str, str, int, str, str, int, int]],
    max_log_pop: float,
    audio_vectors: np.ndarray | None,
    audio_to_idx: dict[int, int],
    candidate_pool: int,
    alpha: float,
    beta: float,
    gamma: float,
    batch_size: int,
    max_eval_playlists: int = 2000,
) -> tuple[dict, int, dict]:
    """Evaluate Baseline vs Surprise on the chronological eval split (at_10 & at_20)."""
    split_ts = 0
    min_eval_len = 20
    if item2vec_metrics_path.is_file():
        m = json.loads(item2vec_metrics_path.read_text())
        split_ts = int(m.get("split", {}).get("split_ts", 0))
        min_eval_len = int(m.get("split", {}).get("min_eval_len", 20))

    con = duckdb.connect()
    if split_ts == 0:
        row = con.execute(
            "SELECT QUANTILE_CONT(modified_at, 0.85)::BIGINT FROM read_parquet(?)",
            [str(playlists_path)],
        ).fetchone()
        split_ts = int(row[0]) if row and row[0] is not None else 0

    eval_rows = con.execute(
        """
        SELECT p.pid, list(pt.track_id ORDER BY pt.pos) AS seq
        FROM read_parquet(?) p
        JOIN read_parquet(?) pt USING (pid)
        WHERE p.modified_at >= ?
          AND p.num_tracks >= ?
        GROUP BY p.pid
        ORDER BY p.pid ASC
        """,
        [str(playlists_path), str(playlist_tracks_path), split_ts, min_eval_len],
    ).fetchall()
    con.close()

    if len(eval_rows) > max_eval_playlists:
        step = len(eval_rows) / max_eval_playlists
        eval_rows = [eval_rows[int(i * step)] for i in range(max_eval_playlists)]

    eval_seeds: list[tuple[int, list[int]]] = []
    eval_targets: dict[int, set[int]] = {}
    vocab_set = set(track_to_idx.keys())
    for pid, seq in eval_rows:
        tids = [int(t) for t in seq]
        mid = len(tids) // 2
        seed = tids[:mid]
        seed_set = set(seed)
        target = {t for t in tids[mid:] if t in vocab_set and t not in seed_set}
        if not target or not any(t in vocab_set for t in seed):
            continue
        pid_int = int(pid)
        eval_seeds.append((pid_int, seed))
        eval_targets[pid_int] = target

    cand_map = _generate_candidates_batch(
        eval_seeds,
        vectors=vectors,
        track_to_idx=track_to_idx,
        idx_to_track=idx_to_track,
        candidate_pool=candidate_pool,
        batch_size=batch_size,
    )

    cutoffs = (10, 20)
    max_k = max(cutoffs)
    metric_names = (
        "precision",
        "recall",
        "ndcg",
        "r_precision",
        "novelty",
        "diversity",
        "new_artist_rate",
        "serendipity",
        "unexpected_hit_rate",
        "predicted_serendipity",
    )
    agg: dict[int, dict[str, dict[str, list[float]]]] = {
        k: {"baseline": {m: [] for m in metric_names}, "surprise": {m: [] for m in metric_names}}
        for k in cutoffs
    }

    evaluated = 0
    for pid, seed in eval_seeds:
        centroid, cands = cand_map.get(pid, (None, []))
        if centroid is None or not cands:
            continue
        target = eval_targets[pid]
        surprise_rows, baseline_rows = _score_playlist_candidates(
            pid=pid,
            seed_seq=seed,
            centroid=centroid,
            cands=cands,
            vectors=vectors,
            track_to_idx=track_to_idx,
            track_meta=track_meta,
            max_log_pop=max_log_pop,
            audio_vectors=audio_vectors,
            audio_to_idx=audio_to_idx,
            top_k=max_k,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
        if not surprise_rows or not baseline_rows:
            continue
        evaluated += 1
        for k in cutoffs:
            base_tids = {r["track_id"] for r in baseline_rows[:k]}
            b_m = _compute_list_metrics(baseline_rows, target, base_tids, k)
            s_m = _compute_list_metrics(surprise_rows, target, base_tids, k)
            for key, val in b_m.items():
                agg[k]["baseline"][key].append(val)
            for key, val in s_m.items():
                agg[k]["surprise"][key].append(val)

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for k in cutoffs:
        summary[f"at_{k}"] = {}
        for mode in ("baseline", "surprise"):
            summary[f"at_{k}"][mode] = {
                f"{m}_at_{k}" if m != "r_precision" else "r_precision": (
                    round(float(np.mean(agg[k][mode][m])), 5) if agg[k][mode][m] else 0.0
                )
                for m in metric_names
            }

    split_meta = {"split_ts": split_ts, "min_eval_len": min_eval_len}
    return summary, evaluated, split_meta


def write_partitioned_surprise(
    results: list[dict],
    out_dir: Path,
    n_partitions: int = 100,
) -> dict:
    """Write surprise recommendations into `part-000.parquet`..`part-099.parquet` keyed by `pid % N`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_file in out_dir.glob("*.parquet"):
        old_file.unlink()

    buckets: dict[int, list[dict]] = {p: [] for p in range(n_partitions)}
    for row in results:
        buckets[row["pid"] % n_partitions].append(row)

    for p in range(n_partitions):
        rows = buckets[p]
        if rows:
            table = pa.table(
                {
                    "pid": pa.array([r["pid"] for r in rows], type=pa.int32()),
                    "track_id": pa.array([r["track_id"] for r in rows], type=pa.int32()),
                    "track_uri": pa.array([r["track_uri"] for r in rows], type=pa.string()),
                    "track_name": pa.array([r["track_name"] for r in rows], type=pa.string()),
                    "artist_id": pa.array([r["artist_id"] for r in rows], type=pa.int32()),
                    "artist_name": pa.array([r["artist_name"] for r in rows], type=pa.string()),
                    "album_name": pa.array([r["album_name"] for r in rows], type=pa.string()),
                    "duration_ms": pa.array([r["duration_ms"] for r in rows], type=pa.int32()),
                    "score": pa.array([r["score"] for r in rows], type=pa.float32()),
                    "relevance": pa.array([r["relevance"] for r in rows], type=pa.float32()),
                    "novelty": pa.array([r["novelty"] for r in rows], type=pa.float32()),
                    "diversity": pa.array([r["diversity"] for r in rows], type=pa.float32()),
                    "rank": pa.array([r["rank"] for r in rows], type=pa.int32()),
                    "is_new_artist": pa.array([r["is_new_artist"] for r in rows], type=pa.bool_()),
                    "is_novel": pa.array([r["is_novel"] for r in rows], type=pa.bool_()),
                    "is_relevant": pa.array([r["is_relevant"] for r in rows], type=pa.bool_()),
                    "is_serendipitous": pa.array([r["is_serendipitous"] for r in rows], type=pa.bool_()),
                },
                schema=SURPRISE_SCHEMA,
            )
        else:
            table = SURPRISE_SCHEMA.empty_table()
        pq.write_table(table, out_dir / f"part-{p:03d}.parquet", compression="zstd")

    total_bytes = sum(f.stat().st_size for f in out_dir.glob("*.parquet"))
    n_non_empty = sum(1 for rows in buckets.values() if rows)
    return {
        "n_playlists": len({r["pid"] for r in results}),
        "n_recs": len(results),
        "n_partitions": n_non_empty,
        "partition_key": "pid % N",
        "n_partitions_requested": n_partitions,
        "total_bytes": total_bytes,
    }


def surprise(
    force: bool = False,
    top_k: int = 20,
    candidate_pool: int = 150,
    n_partitions: int = 100,
    alpha: float = ALPHA,
    beta: float = BETA,
    gamma: float = GAMMA,
    batch_size: int = 256,
) -> dict:
    """Compute serendipity recommendations & validation metrics for Spotify MPD."""
    root = Path(os.environ.get("RECOMUSIC_DATA_DIR", "data"))
    spotify_dir = root / "raw" / "spotify"
    artifacts = Path(os.environ.get("RECOMUSIC_ARTIFACTS_DIR", str(root / "artifacts")))

    playlists_path = spotify_dir / "playlists.parquet"
    playlist_tracks_path = spotify_dir / "playlist_tracks.parquet"
    tracks_path = spotify_dir / "tracks.parquet"
    audio_path = spotify_dir / "audio_features.parquet"
    emb_path = artifacts / "track_emb.parquet"
    index_path = artifacts / "playlists_index.parquet"
    item2vec_metrics_path = artifacts / "item2vec_metrics.json"
    out_dir = artifacts / "surprise"
    manifest_path = artifacts / "surprise_manifest.json"
    metrics_path = artifacts / "surprise_metrics.json"

    for required in (playlists_path, playlist_tracks_path, tracks_path, emb_path, index_path):
        if not required.is_file():
            raise FileNotFoundError(f"{required} not found — run earlier pipeline jobs first")

    if manifest_path.is_file() and metrics_path.is_file() and not force:
        print(f"[05_surprise] artifacts already present — use --force to regenerate: {metrics_path}")
        return json.loads(metrics_path.read_text())

    t0 = time.monotonic()
    vectors, track_to_idx, idx_to_track = _load_embeddings(emb_path)
    track_meta, max_log_pop = _load_track_metadata(tracks_path)
    audio_vectors, audio_to_idx = _load_audio_features(audio_path)
    content_space = "audio_features" if audio_vectors is not None else "item2vec_pop_debias"
    print(
        f"[05_surprise] loaded {len(idx_to_track):,} Item2Vec vectors, content_space={content_space}",
        flush=True,
    )

    # 1. Validation on chronological eval split
    val_summary, n_eval, split_meta = evaluate_surprise_split(
        playlists_path=playlists_path,
        playlist_tracks_path=playlist_tracks_path,
        item2vec_metrics_path=item2vec_metrics_path,
        vectors=vectors,
        track_to_idx=track_to_idx,
        idx_to_track=idx_to_track,
        track_meta=track_meta,
        max_log_pop=max_log_pop,
        audio_vectors=audio_vectors,
        audio_to_idx=audio_to_idx,
        candidate_pool=candidate_pool,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        batch_size=batch_size,
    )
    b10 = val_summary["at_10"]["baseline"]
    s10 = val_summary["at_10"]["surprise"]
    print(
        f"[05_surprise] eval ({n_eval:,} playlists) @10 baseline: "
        f"nov={b10['novelty_at_10']:.4f} div={b10['diversity_at_10']:.4f} "
        f"new_art={b10['new_artist_rate_at_10']:.4f} p10={b10['precision_at_10']:.5f}",
        flush=True,
    )
    print(
        f"[05_surprise] eval ({n_eval:,} playlists) @10 surprise: "
        f"nov={s10['novelty_at_10']:.4f} div={s10['diversity_at_10']:.4f} "
        f"new_art={s10['new_artist_rate_at_10']:.4f} p10={s10['precision_at_10']:.5f}",
        flush=True,
    )

    # 2. Load exact serving playlists from playlists_index.parquet
    con = duckdb.connect()
    srv_rows = con.execute(
        """
        SELECT idx.pid, list(pt.track_id ORDER BY pt.pos) AS seq
        FROM read_parquet(?) idx
        JOIN read_parquet(?) pt USING (pid)
        GROUP BY idx.pid
        ORDER BY idx.pid ASC
        """,
        [str(index_path), str(playlist_tracks_path)],
    ).fetchall()
    con.close()

    serving_seqs = [(int(pid), [int(t) for t in seq]) for pid, seq in srv_rows]
    cand_map = _generate_candidates_batch(
        serving_seqs,
        vectors=vectors,
        track_to_idx=track_to_idx,
        idx_to_track=idx_to_track,
        candidate_pool=candidate_pool,
        batch_size=batch_size,
    )

    all_results: list[dict] = []
    for pid, seed_seq in serving_seqs:
        centroid, cands = cand_map.get(pid, (None, []))
        if centroid is None or not cands:
            continue
        surprise_rows, _ = _score_playlist_candidates(
            pid=pid,
            seed_seq=seed_seq,
            centroid=centroid,
            cands=cands,
            vectors=vectors,
            track_to_idx=track_to_idx,
            track_meta=track_meta,
            max_log_pop=max_log_pop,
            audio_vectors=audio_vectors,
            audio_to_idx=audio_to_idx,
            top_k=top_k,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
        all_results.extend(surprise_rows)

    manifest = write_partitioned_surprise(all_results, out_dir, n_partitions=n_partitions)
    elapsed_sec = round(time.monotonic() - t0, 1)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    manifest.update(
        {
            "top_k": top_k,
            "candidate_pool": candidate_pool,
            "content_space": content_space,
            "weights": {"alpha": alpha, "beta": beta, "gamma": gamma},
            "elapsed_sec": elapsed_sec,
            "timestamp": timestamp,
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2))

    s_at_k = val_summary[f"at_{top_k}"]["surprise"]
    metrics = {
        "novelty_at_k": s_at_k[f"novelty_at_{top_k}"],
        "serendipity_at_k": s_at_k[f"serendipity_at_{top_k}"],
        "predicted_serendipity_at_k": s_at_k[f"predicted_serendipity_at_{top_k}"],
        "precision_at_k": s_at_k[f"precision_at_{top_k}"],
        "recall_at_k": s_at_k[f"recall_at_{top_k}"],
        "ndcg_at_k": s_at_k[f"ndcg_at_{top_k}"],
        "diversity_at_k": s_at_k[f"diversity_at_{top_k}"],
        "new_artist_rate_at_k": s_at_k[f"new_artist_rate_at_{top_k}"],
        "unexpected_hit_rate_at_k": s_at_k[f"unexpected_hit_rate_at_{top_k}"],
        "k": top_k,
        "eval_playlists": n_eval,
        "content_space": content_space,
        "validation": val_summary,
        "split": split_meta,
        "weights": {"alpha": alpha, "beta": beta, "gamma": gamma},
        "candidate_pool": candidate_pool,
        "n_playlists": manifest["n_playlists"],
        "elapsed_sec": elapsed_sec,
        "timestamp": timestamp,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(
        f"[05_surprise] complete: {manifest['n_playlists']:,} playlists, {manifest['n_recs']:,} recs "
        f"({manifest['total_bytes'] / 1e6:.2f} MB) in {elapsed_sec}s",
        flush=True,
    )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="regenerate even if artifacts exist")
    parser.add_argument("--top-k", type=int, default=20, help="recommendations per playlist (default: 20)")
    parser.add_argument("--candidate-pool", type=int, default=150, help="Item2Vec candidate pool size (default: 150)")
    parser.add_argument("--partitions", type=int, default=100, help="number of output partitions (default: 100)")
    parser.add_argument("--alpha", type=float, default=ALPHA, help="relevance weight (default: 0.5)")
    parser.add_argument("--beta", type=float, default=BETA, help="novelty weight (default: 0.3)")
    parser.add_argument("--gamma", type=float, default=GAMMA, help="diversity weight (default: 0.2)")
    parser.add_argument("--batch-size", type=int, default=256, help="candidate generation batch size (default: 256)")
    args = parser.parse_args()
    try:
        surprise(
            force=args.force,
            top_k=args.top_k,
            candidate_pool=args.candidate_pool,
            n_partitions=args.partitions,
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
            batch_size=args.batch_size,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"05_SURPRISE FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
