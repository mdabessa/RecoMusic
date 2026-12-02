"""05_surprise — serendipity recommendations: relevance + novelty + diversity scoring.

Reads (from previous jobs):
  data/raw/listens.parquet              listen events (user history & temporal split)
  data/raw/artist_item_mapping.parquet  item_id -> artist_id
  data/raw/embeddings.parquet           128-dim audio embeddings (content space)
  data/artifacts/track_emb.parquet      Item2Vec 64-dim embeddings (preference space)

For each user with >= --min-train-len played listens:
  1. Generate top-M candidates from Item2Vec preference embeddings (unseen tracks)
  2. Build user content profile = play-count-weighted, L2-normalized mean of
     history audio embeddings
  3. Compute novelty (1 - cosine_sim to user content centroid) and diversity
     (1 - max cosine_sim to history tracks), apply new-artist preference filter
  4. Per-user min-max normalize relevance, novelty, diversity to [0, 1] and
     combine: score = alpha * rel_norm + beta * nov_norm + gamma * div_norm
  5. Evaluate Surprise vs Baseline on the official temporal split (@10 and @20)

Exports:
  data/artifacts/surprise/part-000.parquet ... part-099.parquet
      partitioned by (user_id // 100) % N for DuckDB-WASM HTTP range requests
  data/artifacts/surprise_manifest.json
  data/artifacts/surprise_metrics.json

Run standalone:     python jobs/05_surprise.py [--force] [--min-train-len 20]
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


# Temporal split constants (must match 02_item2vec.py)
LAST_TS = 26_000_000
TEST_SIZE = 86_400
GAP_SIZE = 1_800
TEST_TS = LAST_TS - TEST_SIZE
TRAIN_TS = TEST_TS - GAP_SIZE

# Scoring weights (defaults from plan section 5.3)
ALPHA = 0.5  # relevance weight
BETA = 0.3   # novelty weight
GAMMA = 0.2  # diversity weight

# Flag thresholds & caps
NOVELTY_THRESHOLD = 0.5
RELEVANCE_THRESHOLD = 0.5
MAX_DIVERSITY_HISTORY = 500


def load_track_embeddings(emb_path: Path) -> tuple[np.ndarray, dict[int, int], list[int]]:
    """Load Item2Vec track embeddings from parquet and L2-normalize."""
    table = pq.read_table(emb_path)
    item_ids = table.column("item_id").to_numpy()
    combined = table.column("embed").combine_chunks()
    dim = int(combined.type.list_size)
    vals = combined.values.to_numpy()

    e = vals.reshape(len(item_ids), dim).astype(np.float32, copy=False)
    norms = np.linalg.norm(e, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    e = e / norms

    item_to_idx = {int(k): i for i, k in enumerate(item_ids)}
    idx_to_item = [int(k) for k in item_ids]
    return e, item_to_idx, idx_to_item


def load_user_histories(
    listens_path: Path,
    min_train_len: int = 20,
    num_recent: int = 20,
    max_ts: int | None = None,
) -> tuple[list[int], dict[int, list[int]], dict[int, dict[int, int]]]:
    """Load per-user recent items and item play-count maps via DuckDB.

    Returns:
      valid_uids: sorted list of users with >= min_train_len played listens
      recent_by_uid: uid -> last `num_recent` played item_ids (may repeat)
      counts_by_uid: uid -> {item_id: play_count} over all played listens
    """
    con = duckdb.connect()
    ts_filter = "AND timestamp < ?" if max_ts is not None else ""
    params_valid: list[object] = [str(listens_path)]
    if max_ts is not None:
        params_valid.append(max_ts)
    params_valid.append(min_train_len)

    con.execute(
        f"""
        CREATE TEMP TABLE valid_users AS
        SELECT uid
        FROM read_parquet(?)
        WHERE played_ratio_pct >= 50 {ts_filter}
        GROUP BY uid
        HAVING count(*) >= ?
        """,
        params_valid,
    )

    valid_uids = sorted(
        int(r[0]) for r in con.execute("SELECT uid FROM valid_users ORDER BY uid").fetchall()
    )
    if not valid_uids:
        con.close()
        return [], {}, {}

    params_recent: list[object] = [num_recent, str(listens_path)]
    if max_ts is not None:
        params_recent.append(max_ts)

    recent_rows = con.execute(
        f"""
        SELECT l.uid, list(l.item_id ORDER BY l.timestamp DESC)[1:?] AS recent_items
        FROM read_parquet(?) l
        INNER JOIN valid_users v ON l.uid = v.uid
        WHERE l.played_ratio_pct >= 50 {ts_filter}
        GROUP BY l.uid
        """,
        params_recent,
    ).fetchall()
    recent_by_uid = {int(uid): [int(it) for it in items] for uid, items in recent_rows}

    params_counts: list[object] = [str(listens_path)]
    if max_ts is not None:
        params_counts.append(max_ts)

    count_rows = con.execute(
        f"""
        SELECT l.uid, l.item_id, count(*)::INTEGER AS plays
        FROM read_parquet(?) l
        INNER JOIN valid_users v ON l.uid = v.uid
        WHERE l.played_ratio_pct >= 50 {ts_filter}
        GROUP BY l.uid, l.item_id
        """,
        params_counts,
    ).fetchall()
    con.close()

    counts_by_uid: dict[int, dict[int, int]] = {uid: {} for uid in valid_uids}
    for uid, item_id, plays in count_rows:
        counts_by_uid[int(uid)][int(item_id)] = int(plays)

    return valid_uids, recent_by_uid, counts_by_uid


def load_test_targets(listens_path: Path, test_ts: int = TEST_TS) -> dict[int, set[int]]:
    """Load held-out positive test items per user at timestamp >= test_ts."""
    con = duckdb.connect()
    rows = con.execute(
        """
        SELECT uid, list(DISTINCT item_id) AS target_items
        FROM read_parquet(?)
        WHERE timestamp >= ? AND played_ratio_pct >= 50
        GROUP BY uid
        """,
        [str(listens_path), test_ts],
    ).fetchall()
    con.close()
    return {int(uid): {int(it) for it in items} for uid, items in rows if items}


def generate_candidates(
    user_ids: list[int],
    recent_by_uid: dict[int, list[int]],
    counts_by_uid: dict[int, dict[int, int]],
    i2v_vectors: np.ndarray,
    item_to_idx: dict[int, int],
    idx_to_item: list[int],
    candidate_pool: int = 100,
    batch_size: int = 256,
) -> dict[int, list[tuple[int, float]]]:
    """Generate top-M unseen Item2Vec candidates with relevance scores per user."""
    dim = i2v_vectors.shape[1]
    profiles = np.zeros((len(user_ids), dim), dtype=np.float32)
    valid_profile = np.zeros(len(user_ids), dtype=bool)

    for i, uid in enumerate(user_ids):
        recent = recent_by_uid.get(uid, [])
        idxs = [item_to_idx[it] for it in recent if it in item_to_idx]
        if idxs:
            vec = i2v_vectors[idxs].mean(axis=0)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                profiles[i] = vec / norm
                valid_profile[i] = True

    candidates: dict[int, list[tuple[int, float]]] = {}
    pool_k = min(candidate_pool, len(idx_to_item))

    for batch_start in range(0, len(user_ids), batch_size):
        batch_end = min(batch_start + batch_size, len(user_ids))
        batch_uids = user_ids[batch_start:batch_end]
        batch_profiles = profiles[batch_start:batch_end]
        batch_valid = valid_profile[batch_start:batch_end]

        if not batch_valid.any():
            continue

        sims = batch_profiles @ i2v_vectors.T  # (B, n_items)
        for bi, uid in enumerate(batch_uids):
            if not batch_valid[bi]:
                continue
            played_items = counts_by_uid.get(uid, {})
            seen_idxs = [item_to_idx[it] for it in played_items if it in item_to_idx]
            if seen_idxs:
                sims[bi, seen_idxs] = -1e9

        top_idx = np.argpartition(sims, -pool_k, axis=1)[:, -pool_k:]
        for bi, uid in enumerate(batch_uids):
            if not batch_valid[bi]:
                candidates[uid] = []
                continue
            row = top_idx[bi]
            order = np.argsort(-sims[bi, row])
            candidates[uid] = [
                (int(idx_to_item[row[j]]), float(sims[bi, row[j]]))
                for j in order
                if sims[bi, row[j]] > -1e8
            ]

    return candidates


def load_artist_mapping_for_items(items: set[int], mapping_path: Path) -> dict[int, int]:
    """Load item_id -> min(artist_id) filtered to needed items via DuckDB."""
    if not items:
        return {}
    needed_tbl = pa.table({"item_id": pa.array(sorted(items), type=pa.uint32())})
    con = duckdb.connect()
    con.register("needed_items", needed_tbl)
    rows = con.execute(
        """
        SELECT m.item_id, MIN(m.artist_id) AS artist_id
        FROM read_parquet(?) m
        INNER JOIN needed_items n ON m.item_id = n.item_id
        GROUP BY m.item_id
        """,
        [str(mapping_path)],
    ).fetchall()
    con.close()
    return {int(item_id): int(artist_id) for item_id, artist_id in rows}


def load_audio_embeddings_for_items(
    items: set[int],
    embeddings_path: Path,
) -> tuple[np.ndarray, dict[int, int], list[int]]:
    """Stream embeddings.parquet once with vectorized searchsorted filtering."""
    if not items:
        return np.empty((0, 0), dtype=np.float32), {}, []

    needed_arr = np.array(sorted(items), dtype=np.int64)
    pf = pq.ParquetFile(embeddings_path)
    matched_ids: list[np.ndarray] = []
    matched_vecs: list[np.ndarray] = []
    dim: int | None = None

    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["item_id", "embed"])
        eids = t.column("item_id").to_numpy().astype(np.int64, copy=False)
        lo = np.searchsorted(needed_arr, eids)
        lo_c = np.minimum(lo, needed_arr.size - 1)
        mask = (lo < needed_arr.size) & (needed_arr[lo_c] == eids)
        if mask.any():
            emb_col = t.column("embed").combine_chunks()
            offsets = emb_col.offsets.to_numpy()
            if dim is None:
                dim = int(offsets[1] - offsets[0])
            vals = emb_col.values.to_numpy(zero_copy_only=False).reshape(-1, dim)
            matched_ids.append(eids[mask])
            matched_vecs.append(vals[mask].astype(np.float32, copy=False))
        if (rg + 1) % 10 == 0 or rg == pf.num_row_groups - 1:
            print(f"[05_surprise]   audio embeddings row group {rg + 1}/{pf.num_row_groups}", flush=True)

    if not matched_ids:
        return np.empty((0, 0), dtype=np.float32), {}, []

    all_ids = np.concatenate(matched_ids)
    vectors = np.concatenate(matched_vecs, axis=0).astype(np.float32, copy=False)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors = vectors / norms

    item_to_idx: dict[int, int] = {}
    idx_to_item: list[int] = []
    unique_rows: list[int] = []
    for row_i, raw_id in enumerate(all_ids):
        iid = int(raw_id)
        if iid not in item_to_idx:
            item_to_idx[iid] = len(idx_to_item)
            idx_to_item.append(iid)
            unique_rows.append(row_i)

    if len(unique_rows) != len(all_ids):
        vectors = vectors[unique_rows]

    return vectors, item_to_idx, idx_to_item


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize a 1D array to [0, 1]; return 0.5 if constant."""
    if arr.size == 0:
        return arr
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < 1e-12:
        return np.full_like(arr, 0.5, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def _build_user_audio_profile(
    history_counts: dict[int, int],
    content_vectors: np.ndarray,
    content_item_to_idx: dict[int, int],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return (L2-normalized weighted centroid, capped history audio matrix)."""
    pairs = [
        (content_item_to_idx[it], float(cnt))
        for it, cnt in history_counts.items()
        if it in content_item_to_idx
    ]
    if not pairs:
        return None, None

    idxs = np.array([p[0] for p in pairs], dtype=np.int64)
    weights = np.array([p[1] for p in pairs], dtype=np.float32)

    hist_all = content_vectors[idxs]
    centroid = (hist_all * weights[:, None]).sum(axis=0) / float(weights.sum())
    c_norm = float(np.linalg.norm(centroid))
    if c_norm > 0:
        centroid = centroid / c_norm

    if len(pairs) > MAX_DIVERSITY_HISTORY:
        top_hist = np.argpartition(weights, -MAX_DIVERSITY_HISTORY)[-MAX_DIVERSITY_HISTORY:]
        hist_mat = hist_all[top_hist]
    else:
        hist_mat = hist_all

    return centroid.astype(np.float32, copy=False), hist_mat


def _score_user_candidates(
    uid: int,
    cands: list[tuple[int, float]],
    history_counts: dict[int, int],
    item_to_artist: dict[int, int],
    content_vectors: np.ndarray,
    content_item_to_idx: dict[int, int],
    top_k: int,
    alpha: float,
    beta: float,
    gamma: float,
) -> tuple[list[dict], np.ndarray | None]:
    """Score and rank candidates for one user, returning (top_k_recs, user_centroid)."""
    if not cands:
        return [], None

    seen_artists = {item_to_artist[it] for it in history_counts if it in item_to_artist}
    centroid, hist_mat = _build_user_audio_profile(
        history_counts, content_vectors, content_item_to_idx
    )

    # Graceful fallback if user has no audio embeddings in history
    if centroid is None or hist_mat is None:
        fallback_recs: list[dict] = []
        for rank_i, (item_id, rel) in enumerate(cands[:top_k], start=1):
            artist_id = item_to_artist.get(item_id)
            is_new_art = (artist_id is None) or (artist_id not in seen_artists)
            is_novel = is_new_art
            is_rel = rel >= RELEVANCE_THRESHOLD
            fallback_recs.append(
                {
                    "user_id": uid,
                    "item_id": item_id,
                    "artist_id": artist_id,
                    "score": float(rel),
                    "relevance": float(rel),
                    "novelty": 1.0,
                    "diversity": 1.0,
                    "rank": rank_i,
                    "is_new_artist": is_new_art,
                    "is_novel": is_novel,
                    "is_relevant": is_rel,
                    "is_serendipitous": is_novel and is_rel,
                }
            )
        return fallback_recs, None

    valid_cands: list[tuple[int, float, int | None, bool, int]] = []
    for item_id, rel in cands:
        c_idx = content_item_to_idx.get(item_id)
        if c_idx is None:
            continue
        artist_id = item_to_artist.get(item_id)
        is_new_art = (artist_id is None) or (artist_id not in seen_artists)
        valid_cands.append((item_id, rel, artist_id, is_new_art, c_idx))

    if not valid_cands:
        return [], centroid

    cand_vecs = content_vectors[[c[4] for c in valid_cands]]  # (M, 128)
    rels = np.array([c[1] for c in valid_cands], dtype=np.float32)
    novs = np.clip(1.0 - (cand_vecs @ centroid), 0.0, 2.0).astype(np.float32)
    sims_hist = cand_vecs @ hist_mat.T  # (M, H)
    divs = np.clip(1.0 - np.max(sims_hist, axis=1), 0.0, 2.0).astype(np.float32)

    rel_norm = _minmax_norm(rels)
    nov_norm = _minmax_norm(novs)
    div_norm = _minmax_norm(divs)
    scores = alpha * rel_norm + beta * nov_norm + gamma * div_norm

    new_artist_rows: list[dict] = []
    seen_artist_rows: list[dict] = []
    for i, (item_id, rel, artist_id, is_new_art, _) in enumerate(valid_cands):
        nov_f = float(novs[i])
        div_f = float(divs[i])
        rel_f = float(rel)
        is_novel = (nov_f >= NOVELTY_THRESHOLD) and is_new_art
        is_rel = rel_f >= RELEVANCE_THRESHOLD
        row = {
            "user_id": uid,
            "item_id": item_id,
            "artist_id": artist_id,
            "score": float(scores[i]),
            "relevance": rel_f,
            "novelty": nov_f,
            "diversity": div_f,
            "is_new_artist": is_new_art,
            "is_novel": is_novel,
            "is_relevant": is_rel,
            "is_serendipitous": is_novel and is_rel,
        }
        if is_new_art:
            new_artist_rows.append(row)
        else:
            seen_artist_rows.append(row)

    # Apply new-artist preference filter, backfilling from seen-artist pool if < top_k
    new_artist_rows.sort(key=lambda r: -r["score"])
    if len(new_artist_rows) >= top_k:
        chosen = new_artist_rows[:top_k]
    else:
        seen_artist_rows.sort(key=lambda r: -r["score"])
        chosen = new_artist_rows + seen_artist_rows[: top_k - len(new_artist_rows)]

    for rank_i, row in enumerate(chosen, start=1):
        row["rank"] = rank_i

    return chosen, centroid


def _compute_list_metrics(
    recs: list[dict],
    target_items: set[int],
    baseline_item_set: set[int],
    k: int,
) -> dict[str, float]:
    """Compute ranking, novelty, diversity, and serendipity metrics at cutoff k."""
    top_recs = recs[:k]
    if not top_recs:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "ndcg": 0.0,
            "novelty": 0.0,
            "diversity": 0.0,
            "new_artist_rate": 0.0,
            "serendipity": 0.0,
            "unexpected_hit_rate": 0.0,
            "predicted_serendipity": 0.0,
        }

    discounts = 1.0 / np.log2(np.arange(2, len(top_recs) + 2))
    hits = np.array([1.0 if r["item_id"] in target_items else 0.0 for r in top_recs], dtype=np.float64)
    n_pos = len(target_items)
    precision = float(hits.sum() / k)
    recall = float(hits.sum() / min(n_pos, k)) if n_pos > 0 else 0.0
    dcg = float((hits * discounts).sum())
    idcg = float((1.0 / np.log2(np.arange(2, min(n_pos, k) + 2))).sum()) if n_pos > 0 else 0.0
    ndcg = dcg / idcg if idcg > 0 else 0.0

    novs = [r["novelty"] for r in top_recs if r["novelty"] is not None]
    divs = [r["diversity"] for r in top_recs if r["diversity"] is not None]
    new_arts = [1.0 if r["is_new_artist"] else 0.0 for r in top_recs]

    ser_hits = [
        (1.0 if r["item_id"] in target_items else 0.0)
        * (float(r["novelty"]) if r["novelty"] is not None else 0.0)
        * (1.0 if r["is_new_artist"] else 0.0)
        for r in top_recs
    ]
    unexp_hits = [
        1.0 if (r["item_id"] in target_items and r["item_id"] not in baseline_item_set) else 0.0
        for r in top_recs
    ]
    pred_ser = [
        max(0.0, float(r["relevance"])) * (float(r["novelty"]) if r["novelty"] is not None else 0.0)
        for r in top_recs
    ]

    return {
        "precision": precision,
        "recall": recall,
        "ndcg": ndcg,
        "novelty": float(np.mean(novs)) if novs else 0.0,
        "diversity": float(np.mean(divs)) if divs else 0.0,
        "new_artist_rate": float(np.mean(new_arts)),
        "serendipity": float(sum(ser_hits) / k),
        "unexpected_hit_rate": float(sum(unexp_hits) / k),
        "predicted_serendipity": float(np.mean(pred_ser)),
    }


def evaluate_surprise_validation(
    eval_uids: list[int],
    train_counts_by_uid: dict[int, dict[int, int]],
    test_dict: dict[int, set[int]],
    val_candidates: dict[int, list[tuple[int, float]]],
    item_to_artist: dict[int, int],
    content_vectors: np.ndarray,
    content_item_to_idx: dict[int, int],
    alpha: float,
    beta: float,
    gamma: float,
    cutoffs: tuple[int, ...] = (10, 20),
) -> tuple[dict, int]:
    """Evaluate Baseline Item2Vec vs Surprise on the official temporal split."""
    max_k = max(cutoffs)
    agg: dict[int, dict[str, dict[str, list[float]]]] = {
        k: {
            "baseline": {m: [] for m in (
                "precision", "recall", "ndcg", "novelty", "diversity",
                "new_artist_rate", "serendipity", "unexpected_hit_rate", "predicted_serendipity",
            )},
            "surprise": {m: [] for m in (
                "precision", "recall", "ndcg", "novelty", "diversity",
                "new_artist_rate", "serendipity", "unexpected_hit_rate", "predicted_serendipity",
            )},
        }
        for k in cutoffs
    }

    evaluated = 0
    for uid in eval_uids:
        cands = val_candidates.get(uid, [])
        if not cands:
            continue
        hist_counts = train_counts_by_uid.get(uid, {})
        target = test_dict.get(uid, set())
        if not target:
            continue

        surprise_recs, centroid = _score_user_candidates(
            uid=uid,
            cands=cands,
            history_counts=hist_counts,
            item_to_artist=item_to_artist,
            content_vectors=content_vectors,
            content_item_to_idx=content_item_to_idx,
            top_k=max_k,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
        if not surprise_recs:
            continue

        # Build baseline top-max_k list with audio novelty/diversity annotations
        seen_artists = {item_to_artist[it] for it in hist_counts if it in item_to_artist}
        _, hist_mat = (
            (centroid, None)
            if centroid is None
            else _build_user_audio_profile(hist_counts, content_vectors, content_item_to_idx)
        )
        baseline_recs: list[dict] = []
        for item_id, rel in cands[:max_k]:
            artist_id = item_to_artist.get(item_id)
            is_new_art = (artist_id is None) or (artist_id not in seen_artists)
            nov_val: float | None = None
            div_val: float | None = None
            c_idx = content_item_to_idx.get(item_id)
            if c_idx is not None and centroid is not None and hist_mat is not None:
                vec = content_vectors[c_idx]
                nov_val = float(np.clip(1.0 - float(np.dot(vec, centroid)), 0.0, 2.0))
                div_val = float(np.clip(1.0 - float(np.max(hist_mat @ vec)), 0.0, 2.0))
            baseline_recs.append(
                {
                    "item_id": item_id,
                    "relevance": float(rel),
                    "novelty": nov_val,
                    "diversity": div_val,
                    "is_new_artist": is_new_art,
                }
            )

        evaluated += 1
        for k in cutoffs:
            base_items = {r["item_id"] for r in baseline_recs[:k]}
            b_m = _compute_list_metrics(baseline_recs, target, base_items, k)
            s_m = _compute_list_metrics(surprise_recs, target, base_items, k)
            for key, val in b_m.items():
                agg[k]["baseline"][key].append(val)
            for key, val in s_m.items():
                agg[k]["surprise"][key].append(val)

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for k in cutoffs:
        summary[f"at_{k}"] = {}
        for model_name in ("baseline", "surprise"):
            summary[f"at_{k}"][model_name] = {
                f"{m}_at_{k}": round(float(np.mean(vals)), 5) if vals else 0.0
                for m, vals in agg[k][model_name].items()
            }

    return summary, evaluated


def write_partitioned_surprise(
    results: list[dict],
    out_dir: Path,
    n_partitions: int = 100,
) -> dict:
    """Write surprise recommendations to (user_id // 100) % N parquet shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_shard in out_dir.glob("part-*.parquet"):
        old_shard.unlink()

    partitions: dict[int, list[dict]] = {p: [] for p in range(n_partitions)}
    for r in results:
        p = (r["user_id"] // 100) % n_partitions
        partitions[p].append(r)

    schema = pa.schema(
        [
            ("user_id", pa.uint32()),
            ("item_id", pa.uint32()),
            ("artist_id", pa.uint32()),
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

    t0 = time.monotonic()
    for p in range(n_partitions):
        rows = partitions[p]
        if not rows:
            continue
        table = pa.table(
            {
                "user_id": pa.array([r["user_id"] for r in rows], type=pa.uint32()),
                "item_id": pa.array([r["item_id"] for r in rows], type=pa.uint32()),
                "artist_id": pa.array([r["artist_id"] for r in rows], type=pa.uint32()),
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
            schema=schema,
        )
        pq.write_table(table, out_dir / f"part-{p:03d}.parquet")

    n_written = sum(1 for rows in partitions.values() if rows)
    total_bytes = sum(f.stat().st_size for f in out_dir.glob("part-*.parquet"))
    print(
        f"[05_surprise] wrote {len(results):,} rows to {n_written} partitions "
        f"({total_bytes / 1e6:.2f} MB) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )

    return {
        "n_users": len({r["user_id"] for r in results}),
        "n_recs": len(results),
        "n_partitions": n_written,
        "partition_key": "(user_id // 100) % N",
        "n_partitions_requested": n_partitions,
        "total_bytes": total_bytes,
    }


def surprise(
    force: bool = False,
    min_train_len: int = 20,
    num_recent: int = 20,
    top_k: int = 20,
    candidate_pool: int = 100,
    n_partitions: int = 100,
    alpha: float = ALPHA,
    beta: float = BETA,
    gamma: float = GAMMA,
    batch_size: int = 256,
) -> dict:
    """Main entry point for serendipity validation + partitioned artifact export."""
    root = Path(os.environ.get("RECOMUSIC_DATA_DIR", "data"))
    raw = root / "raw"
    artifacts = Path(os.environ.get("RECOMUSIC_ARTIFACTS_DIR", str(root / "artifacts")))

    listens_path = raw / "listens.parquet"
    mapping_path = raw / "artist_item_mapping.parquet"
    embeddings_path = raw / "embeddings.parquet"
    track_emb_path = artifacts / "track_emb.parquet"

    out_dir = artifacts / "surprise"
    manifest_path = artifacts / "surprise_manifest.json"
    metrics_path = artifacts / "surprise_metrics.json"

    for required in (listens_path, mapping_path, embeddings_path, track_emb_path):
        if not required.is_file():
            raise FileNotFoundError(f"{required} not found — run earlier pipeline stages first")

    has_shards = out_dir.is_dir() and any(out_dir.glob("part-*.parquet"))
    if metrics_path.is_file() and manifest_path.is_file() and has_shards and not force:
        print(f"[05_surprise] artifacts already present — use --force to regenerate: {out_dir}")
        return json.loads(metrics_path.read_text())

    t0 = time.monotonic()

    # 1. Load Item2Vec preference embeddings
    print(f"[05_surprise] loading Item2Vec embeddings from {track_emb_path}", flush=True)
    i2v_vectors, i2v_item_to_idx, i2v_idx_to_item = load_track_embeddings(track_emb_path)
    print(f"[05_surprise] loaded {len(i2v_idx_to_item):,} Item2Vec vectors (dim={i2v_vectors.shape[1]})", flush=True)

    # 2. Load temporal validation split (matches 02_item2vec.py) + full serving histories
    t_hist = time.monotonic()
    val_train_uids, val_recent, val_counts = load_user_histories(
        listens_path, min_train_len=min_train_len, num_recent=num_recent, max_ts=TRAIN_TS
    )
    test_dict = load_test_targets(listens_path, test_ts=TEST_TS)
    eval_uids = [uid for uid in val_train_uids if uid in test_dict]

    serving_uids, srv_recent, srv_counts = load_user_histories(
        listens_path, min_train_len=min_train_len, num_recent=num_recent, max_ts=None
    )
    print(
        f"[05_surprise] histories loaded in {time.monotonic() - t_hist:.1f}s: "
        f"{len(eval_uids):,} eval users, {len(serving_uids):,} serving users",
        flush=True,
    )

    # 3. Generate wider candidate pools from Item2Vec
    t_cand = time.monotonic()
    val_candidates = generate_candidates(
        eval_uids, val_recent, val_counts,
        i2v_vectors, i2v_item_to_idx, i2v_idx_to_item,
        candidate_pool=candidate_pool, batch_size=batch_size,
    )
    srv_candidates = generate_candidates(
        serving_uids, srv_recent, srv_counts,
        i2v_vectors, i2v_item_to_idx, i2v_idx_to_item,
        candidate_pool=candidate_pool, batch_size=batch_size,
    )
    del i2v_vectors, i2v_item_to_idx, i2v_idx_to_item, val_recent, srv_recent
    print(f"[05_surprise] generated top-{candidate_pool} candidates in {time.monotonic() - t_cand:.1f}s", flush=True)

    # 4. Collect union of all needed items (validation + serving)
    all_needed_items: set[int] = set()
    for uid in eval_uids:
        all_needed_items.update(val_counts[uid].keys())
        all_needed_items.update(it for it, _ in val_candidates.get(uid, []))
    for uid in serving_uids:
        all_needed_items.update(srv_counts[uid].keys())
        all_needed_items.update(it for it, _ in srv_candidates.get(uid, []))
    print(f"[05_surprise] union of needed items: {len(all_needed_items):,}", flush=True)

    # 5. Load filtered artist mapping + single-pass audio embeddings
    t_map = time.monotonic()
    item_to_artist = load_artist_mapping_for_items(all_needed_items, mapping_path)
    print(
        f"[05_surprise] mapped {len(item_to_artist):,}/{len(all_needed_items):,} items to artists "
        f"in {time.monotonic() - t_map:.1f}s",
        flush=True,
    )

    t_emb = time.monotonic()
    content_vectors, content_item_to_idx, content_idx_to_item = load_audio_embeddings_for_items(
        all_needed_items, embeddings_path
    )
    print(
        f"[05_surprise] loaded {len(content_idx_to_item):,} audio embeddings "
        f"in {time.monotonic() - t_emb:.1f}s",
        flush=True,
    )

    # 6. Temporal validation evaluation (Baseline vs Surprise at @10 and @20)
    t_val = time.monotonic()
    cutoffs = tuple(sorted({10, top_k}))
    val_summary, n_eval = evaluate_surprise_validation(
        eval_uids=eval_uids,
        train_counts_by_uid=val_counts,
        test_dict=test_dict,
        val_candidates=val_candidates,
        item_to_artist=item_to_artist,
        content_vectors=content_vectors,
        content_item_to_idx=content_item_to_idx,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        cutoffs=cutoffs,
    )
    del val_counts, val_candidates, test_dict
    print(f"[05_surprise] validation evaluation ({n_eval:,} users) done in {time.monotonic() - t_val:.1f}s", flush=True)

    at_k_key = f"at_{top_k}"
    s_at_k = val_summary[at_k_key]["surprise"]
    b_at_k = val_summary[at_k_key]["baseline"]
    print(
        f"[05_surprise] @{top_k} baseline: p={b_at_k[f'precision_at_{top_k}']:.5f} "
        f"nov={b_at_k[f'novelty_at_{top_k}']:.4f} new_art={b_at_k[f'new_artist_rate_at_{top_k}']:.4f} "
        f"ser={b_at_k[f'serendipity_at_{top_k}']:.5f}",
        flush=True,
    )
    print(
        f"[05_surprise] @{top_k} surprise: p={s_at_k[f'precision_at_{top_k}']:.5f} "
        f"nov={s_at_k[f'novelty_at_{top_k}']:.4f} new_art={s_at_k[f'new_artist_rate_at_{top_k}']:.4f} "
        f"ser={s_at_k[f'serendipity_at_{top_k}']:.5f}",
        flush=True,
    )

    # 7. Score serving recommendations for all valid users
    t_srv = time.monotonic()
    all_results: list[dict] = []
    for uid in serving_uids:
        cands = srv_candidates.get(uid, [])
        if not cands:
            continue
        user_recs, _ = _score_user_candidates(
            uid=uid,
            cands=cands,
            history_counts=srv_counts[uid],
            item_to_artist=item_to_artist,
            content_vectors=content_vectors,
            content_item_to_idx=content_item_to_idx,
            top_k=top_k,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
        all_results.extend(user_recs)
    print(
        f"[05_surprise] scored {len(all_results):,} serving recs in {time.monotonic() - t_srv:.1f}s",
        flush=True,
    )

    # 8. Write partitioned parquet shards + manifests + metrics
    manifest = write_partitioned_surprise(all_results, out_dir, n_partitions=n_partitions)
    elapsed_sec = round(time.monotonic() - t0, 1)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    manifest["top_k"] = top_k
    manifest["candidate_pool"] = candidate_pool
    manifest["weights"] = {"alpha": alpha, "beta": beta, "gamma": gamma}
    manifest["elapsed_sec"] = elapsed_sec
    manifest["timestamp"] = timestamp
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[05_surprise] manifest -> {manifest_path}", flush=True)

    # Remove obsolete flat surprise.parquet if left over from earlier run
    flat_legacy = artifacts / "surprise.parquet"
    if flat_legacy.is_file():
        flat_legacy.unlink()
        print(f"[05_surprise] removed legacy flat artifact {flat_legacy}", flush=True)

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
        "eval_users": n_eval,
        "validation": val_summary,
        "split": {
            "train_ts": TRAIN_TS,
            "test_ts": TEST_TS,
            "min_train_len": min_train_len,
        },
        "weights": {"alpha": alpha, "beta": beta, "gamma": gamma},
        "candidate_pool": candidate_pool,
        "n_users": manifest["n_users"],
        "elapsed_sec": elapsed_sec,
        "timestamp": timestamp,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"[05_surprise] metrics -> {metrics_path}", flush=True)

    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="regenerate even if artifacts exist")
    parser.add_argument("--min-train-len", type=int, default=20, help="min plays required (default: 20)")
    parser.add_argument("--num-recent", type=int, default=20, help="most recent tracks for profile (default: 20)")
    parser.add_argument("--top-k", type=int, default=20, help="recommendations per user (default: 20)")
    parser.add_argument("--candidate-pool", type=int, default=100, help="Item2Vec candidate pool size (default: 100)")
    parser.add_argument("--partitions", type=int, default=100, help="number of output partitions (default: 100)")
    parser.add_argument("--alpha", type=float, default=ALPHA, help="relevance weight (default: 0.5)")
    parser.add_argument("--beta", type=float, default=BETA, help="novelty weight (default: 0.3)")
    parser.add_argument("--gamma", type=float, default=GAMMA, help="diversity weight (default: 0.2)")
    parser.add_argument("--batch-size", type=int, default=256, help="candidate generation batch size (default: 256)")
    args = parser.parse_args()
    try:
        result = surprise(
            force=args.force,
            min_train_len=args.min_train_len,
            num_recent=args.num_recent,
            top_k=args.top_k,
            candidate_pool=args.candidate_pool,
            n_partitions=args.partitions,
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
            batch_size=args.batch_size,
        )
        elapsed = result.get("elapsed_sec")
        suffix = f" in {elapsed}s" if elapsed is not None else ""
        print(
            f"\n[05_surprise] complete: {result['n_users']} serving users, "
            f"{result['eval_users']} eval users{suffix}",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"05_SURPRISE FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
