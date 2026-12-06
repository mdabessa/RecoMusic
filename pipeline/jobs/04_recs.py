"""04_recs — top-20 Item2Vec playlist continuation recommendations partitioned by pid % 100.

Reads:
  data/raw/spotify/playlists.parquet
  data/raw/spotify/playlist_tracks.parquet
  data/raw/spotify/tracks.parquet
  data/artifacts/track_emb.parquet

Selects up to `--max-playlists` (default: 10,000) rich serving playlists
(`num_tracks >= --min-tracks`, `num_artists >= 5`, non-empty `name`, and
`>= 5` tracks in Item2Vec vocabulary), builds each playlist's L2-normalized
Item2Vec centroid, scores top-20 unseen tracks, joins real track/artist/album
metadata, and writes:
  data/artifacts/recs/part-000.parquet ... part-099.parquet   (key: pid % 100)
  data/artifacts/playlists_index.parquet
  data/artifacts/recs_manifest.json

Run standalone:     python pipeline/jobs/04_recs.py [--force] [--max-playlists 10000]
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

RECS_SCHEMA = pa.schema(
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
        ("rank", pa.int32()),
    ]
)


def load_track_embeddings(emb_path: Path) -> tuple[np.ndarray, dict[int, int], list[int]]:
    """Load Item2Vec track embeddings and L2-normalize."""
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


def load_track_metadata(tracks_path: Path) -> dict[int, tuple[str, str, int, str, str, int]]:
    """Load `track_id -> (track_uri, track_name, artist_id, artist_name, album_name, duration_ms)`."""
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
        ],
    )
    tids = table.column("track_id").to_pylist()
    uris = table.column("track_uri").to_pylist()
    tnames = table.column("track_name").to_pylist()
    aids = table.column("artist_id").to_pylist()
    anames = table.column("artist_name").to_pylist()
    albums = table.column("album_name").to_pylist()
    durs = table.column("duration_ms").to_pylist()

    return {
        int(tid): (uri, tname, int(aid), aname, album, int(dur))
        for tid, uri, tname, aid, aname, album, dur in zip(
            tids, uris, tnames, aids, anames, albums, durs
        )
    }


def select_serving_playlists(
    playlists_path: Path,
    playlist_tracks_path: Path,
    vocab_tids: set[int],
    min_tracks: int = 20,
    min_artists: int = 5,
    min_vocab_tracks: int = 5,
    max_playlists: int = 10_000,
) -> list[tuple[int, str, int, int, int, list[int]]]:
    """Select rich serving playlists ordered by popularity & length."""
    con = duckdb.connect()
    rows = con.execute(
        """
        SELECT
            p.pid,
            p.name,
            p.num_tracks,
            p.num_artists,
            p.num_followers,
            list(pt.track_id ORDER BY pt.pos) AS seq
        FROM read_parquet(?) p
        JOIN read_parquet(?) pt USING (pid)
        WHERE p.num_tracks >= ?
          AND p.num_artists >= ?
          AND length(trim(p.name)) > 0
        GROUP BY p.pid, p.name, p.num_tracks, p.num_artists, p.num_followers
        ORDER BY p.num_followers DESC, p.num_tracks DESC, p.pid ASC
        """,
        [str(playlists_path), str(playlist_tracks_path), min_tracks, min_artists],
    ).fetchall()
    con.close()

    selected: list[tuple[int, str, int, int, int, list[int]]] = []
    for pid, name, num_tracks, num_artists, num_followers, seq in rows:
        tids = [int(t) for t in seq]
        in_vocab = sum(1 for t in tids if t in vocab_tids)
        if in_vocab < min_vocab_tracks:
            continue
        selected.append((int(pid), str(name), int(num_tracks), int(num_artists), int(num_followers), tids))
        if len(selected) >= max_playlists:
            break

    return selected


def compute_recs_for_playlists(
    serving_playlists: list[tuple[int, str, int, int, int, list[int]]],
    vectors: np.ndarray,
    track_to_idx: dict[int, int],
    idx_to_track: list[int],
    track_meta: dict[int, tuple[str, str, int, str, str, int]],
    top_k: int = 20,
    batch_size: int = 256,
) -> list[dict]:
    """Compute top-K unseen recommendations per serving playlist."""
    results: list[dict] = []
    n_total = len(serving_playlists)
    t0 = time.monotonic()

    for start in range(0, n_total, batch_size):
        batch = serving_playlists[start : start + batch_size]
        query_vecs: list[np.ndarray] = []
        seen_idx_sets: list[set[int]] = []

        for _, _, _, _, _, seq in batch:
            indices = [track_to_idx[tid] for tid in seq if tid in track_to_idx]
            seen_idx_sets.append(set(indices))
            vec = vectors[indices].mean(axis=0)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            query_vecs.append(vec.astype(np.float32, copy=False))

        sims = np.asarray(query_vecs, dtype=np.float32) @ vectors.T
        for row_i, seen_set in enumerate(seen_idx_sets):
            if seen_set:
                sims[row_i, list(seen_set)] = -1e9

        k_eff = min(top_k, vectors.shape[0])
        top_pool = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]

        for row_i, (pid, _, _, _, _, _) in enumerate(batch):
            row_sims = sims[row_i, top_pool[row_i]]
            order = np.argsort(-row_sims)
            ranked_indices = top_pool[row_i, order]

            for rank_i, cand_idx in enumerate(ranked_indices, start=1):
                score_val = float(sims[row_i, cand_idx])
                if score_val <= -1e8:
                    continue
                tid = idx_to_track[int(cand_idx)]
                uri, tname, aid, aname, album, dur = track_meta[tid]
                results.append(
                    {
                        "pid": pid,
                        "track_id": tid,
                        "track_uri": uri,
                        "track_name": tname,
                        "artist_id": aid,
                        "artist_name": aname,
                        "album_name": album,
                        "duration_ms": dur,
                        "score": score_val,
                        "rank": rank_i,
                    }
                )

        if (start + batch_size) % 2048 == 0 or start + len(batch) >= n_total:
            print(
                f"[04_recs] scored {min(start + len(batch), n_total):,}/{n_total:,} playlists "
                f"({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    return results


def write_partitioned_recs(results: list[dict], out_dir: Path, n_partitions: int = 100) -> dict:
    """Write recommendations into `part-000.parquet`..`part-099.parquet` keyed by `pid % N`."""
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
                    "rank": pa.array([r["rank"] for r in rows], type=pa.int32()),
                },
                schema=RECS_SCHEMA,
            )
        else:
            table = RECS_SCHEMA.empty_table()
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


def write_playlists_index(
    serving_playlists: list[tuple[int, str, int, int, int, list[int]]],
    track_meta: dict[int, tuple[str, str, int, str, str, int]],
    out_path: Path,
    seed_preview_count: int = 8,
) -> None:
    """Export `playlists_index.parquet` for instant browser-side title search & seed preview."""
    seed_lists: list[list[str]] = []
    for _, _, _, _, _, seq in serving_playlists:
        preview: list[str] = []
        for tid in seq[:seed_preview_count]:
            meta = track_meta.get(tid)
            if meta is not None:
                preview.append(f"{meta[1]} — {meta[3]}")
        seed_lists.append(preview)

    table = pa.table(
        {
            "pid": pa.array([p[0] for p in serving_playlists], type=pa.int32()),
            "name": pa.array([p[1] for p in serving_playlists], type=pa.string()),
            "num_tracks": pa.array([p[2] for p in serving_playlists], type=pa.int32()),
            "num_artists": pa.array([p[3] for p in serving_playlists], type=pa.int32()),
            "num_followers": pa.array([p[4] for p in serving_playlists], type=pa.int32()),
            "seed_tracks": pa.array(seed_lists, type=pa.list_(pa.string())),
        }
    )
    pq.write_table(table, out_path, compression="zstd")
    print(
        f"[04_recs] wrote {len(serving_playlists):,} playlists → {out_path} "
        f"({out_path.stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )


def recs(
    force: bool = False,
    min_tracks: int = 20,
    min_artists: int = 5,
    max_playlists: int = 10_000,
    top_k: int = 20,
    n_partitions: int = 100,
    batch_size: int = 256,
) -> dict:
    """Generate baseline Item2Vec recommendations & playlists_index.parquet."""
    root = Path(os.environ.get("RECOMUSIC_DATA_DIR", "data"))
    spotify_dir = root / "raw" / "spotify"
    artifacts = Path(os.environ.get("RECOMUSIC_ARTIFACTS_DIR", str(root / "artifacts")))

    playlists_path = spotify_dir / "playlists.parquet"
    playlist_tracks_path = spotify_dir / "playlist_tracks.parquet"
    tracks_path = spotify_dir / "tracks.parquet"
    emb_path = artifacts / "track_emb.parquet"
    out_dir = artifacts / "recs"
    index_path = artifacts / "playlists_index.parquet"
    manifest_path = artifacts / "recs_manifest.json"

    for required in (playlists_path, playlist_tracks_path, tracks_path, emb_path):
        if not required.is_file():
            raise FileNotFoundError(f"{required} not found — run earlier pipeline jobs first")

    if manifest_path.is_file() and index_path.is_file() and not force:
        print(f"[04_recs] recommendations already present — use --force to regenerate: {manifest_path}")
        return json.loads(manifest_path.read_text())

    t0 = time.monotonic()
    vectors, track_to_idx, idx_to_track = load_track_embeddings(emb_path)
    print(f"[04_recs] loaded {len(idx_to_track):,} track embeddings (dim={vectors.shape[1]})", flush=True)

    track_meta = load_track_metadata(tracks_path)
    serving_playlists = select_serving_playlists(
        playlists_path=playlists_path,
        playlist_tracks_path=playlist_tracks_path,
        vocab_tids=set(track_to_idx.keys()),
        min_tracks=min_tracks,
        min_artists=min_artists,
        max_playlists=max_playlists,
    )
    if not serving_playlists:
        raise RuntimeError("No serving playlists matched selection criteria")
    print(f"[04_recs] selected {len(serving_playlists):,} serving playlists", flush=True)

    results = compute_recs_for_playlists(
        serving_playlists=serving_playlists,
        vectors=vectors,
        track_to_idx=track_to_idx,
        idx_to_track=idx_to_track,
        track_meta=track_meta,
        top_k=top_k,
        batch_size=batch_size,
    )

    manifest = write_partitioned_recs(results, out_dir, n_partitions=n_partitions)
    write_playlists_index(serving_playlists, track_meta, index_path)

    manifest["top_k"] = top_k
    manifest["min_tracks"] = min_tracks
    manifest["elapsed_sec"] = round(time.monotonic() - t0, 1)
    manifest["timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"[04_recs] complete: {manifest['n_playlists']:,} playlists, {manifest['n_recs']:,} recs "
        f"({manifest['total_bytes'] / 1e6:.2f} MB) in {manifest['elapsed_sec']}s",
        flush=True,
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="regenerate even if artifacts exist")
    parser.add_argument("--min-tracks", type=int, default=20, help="min tracks per playlist (default: 20)")
    parser.add_argument("--min-artists", type=int, default=5, help="min unique artists per playlist (default: 5)")
    parser.add_argument("--max-playlists", type=int, default=10_000, help="max serving playlists (default: 10000)")
    parser.add_argument("--top-k", type=int, default=20, help="recommendations per playlist (default: 20)")
    parser.add_argument("--partitions", type=int, default=100, help="number of output partitions (default: 100)")
    parser.add_argument("--batch-size", type=int, default=256, help="scoring batch size (default: 256)")
    args = parser.parse_args()
    try:
        recs(
            force=args.force,
            min_tracks=args.min_tracks,
            min_artists=args.min_artists,
            max_playlists=args.max_playlists,
            top_k=args.top_k,
            n_partitions=args.partitions,
            batch_size=args.batch_size,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"04_RECS FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
