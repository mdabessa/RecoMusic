"""03_umap_artists — artist proximity map: weighted-mean Item2Vec embeddings reduced to 2D with UMAP.

Reads:
  data/raw/spotify/tracks.parquet
  data/raw/spotify/artists.parquet
  data/artifacts/track_emb.parquet

For every artist with `playlist_count >= --min-playlists` (default: 5) and at
least one track in `track_emb.parquet`:
  artist_vec = sum(playlist_count_i * emb_i) / sum(playlist_count_i)  (L2-normalized)

Reduced to 2D with UMAP (n_neighbors=30, min_dist=0.1, metric=cosine).

Exports:
  data/artifacts/artist_umap.parquet
    (artist_id, artist_uri, artist_name, x, y, playlist_count, track_count, top_tracks)
  data/artifacts/artist_map.png
  data/artifacts/artist_umap_manifest.json

Run standalone:     python pipeline/jobs/03_umap_artists.py [--force] [--min-playlists 5]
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

UMAP_DEFAULTS = dict(n_neighbors=30, min_dist=0.1, metric="cosine", seed=42)


def _load_track_embeddings(emb_path: Path) -> tuple[np.ndarray, dict[int, int]]:
    """Load Item2Vec track embeddings from Parquet as float32 matrix + lookup."""
    table = pq.read_table(emb_path)
    track_ids = table.column("track_id").to_numpy()
    combined = table.column("embed").combine_chunks()
    dim = int(combined.type.list_size)
    vals = combined.values.to_numpy(zero_copy_only=False)
    vecs = vals.reshape(len(track_ids), dim).astype(np.float32, copy=False)
    track_to_idx = {int(tid): i for i, tid in enumerate(track_ids)}
    return vecs, track_to_idx


def _plot_artist_map(
    x: np.ndarray,
    y: np.ndarray,
    playlist_counts: np.ndarray,
    artist_names: list[str],
    n_artists: int,
    out_png: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 10), dpi=120)
    sc = ax.scatter(
        x,
        y,
        s=5,
        c=np.log10(1.0 + playlist_counts),
        cmap="viridis",
        alpha=0.65,
        linewidths=0,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("log10(playlist_count + 1)")

    # Annotate top 15 most-featured artists (points are already sorted DESC)
    for idx in range(min(15, len(artist_names))):
        ax.annotate(
            artist_names[idx],
            (float(x[idx]), float(y[idx])),
            fontsize=7.5,
            alpha=0.9,
            xytext=(4, 3),
            textcoords="offset points",
        )

    ax.set_title(f"Spotify MPD artist proximity map — {n_artists:,} artists (UMAP, cosine)")
    ax.set_xlabel("umap-1")
    ax.set_ylabel("umap-2")
    ax.set_facecolor("white")
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot]  sanity-check scatter → {out_png}", flush=True)


def umap_artists(
    force: bool = False,
    min_playlists: int = 5,
    n_neighbors: int = UMAP_DEFAULTS["n_neighbors"],
    min_dist: float = UMAP_DEFAULTS["min_dist"],
    top_n: int = 5,
    seed: int = UMAP_DEFAULTS["seed"],
) -> dict:
    root = Path(os.environ.get("RECOMUSIC_DATA_DIR", "data"))
    spotify_dir = root / "raw" / "spotify"
    artifacts = Path(os.environ.get("RECOMUSIC_ARTIFACTS_DIR", str(root / "artifacts")))

    tracks_path = spotify_dir / "tracks.parquet"
    artists_path = spotify_dir / "artists.parquet"
    emb_path = artifacts / "track_emb.parquet"
    out_parquet = artifacts / "artist_umap.parquet"
    out_png = artifacts / "artist_map.png"
    out_manifest = artifacts / "artist_umap_manifest.json"

    for required in (tracks_path, artists_path, emb_path):
        if not required.is_file():
            raise FileNotFoundError(f"{required} not found — run 01_ingest and 02_item2vec first")

    if out_parquet.is_file() and out_png.is_file() and out_manifest.is_file() and not force:
        print(f"Artist map already present — use --force to recompute: {out_parquet}")
        return json.loads(out_manifest.read_text())

    t0 = time.monotonic()
    print(f"[03_umap] loading track embeddings from {emb_path}", flush=True)
    track_vecs, track_to_idx = _load_track_embeddings(emb_path)
    dim = track_vecs.shape[1]

    con = duckdb.connect()
    eligible_rows = con.execute(
        """
        SELECT artist_id, artist_uri, artist_name, playlist_count, track_count
        FROM read_parquet(?)
        WHERE playlist_count >= ?
        ORDER BY playlist_count DESC, artist_id ASC
        """,
        [str(artists_path), min_playlists],
    ).fetchall()

    if not eligible_rows:
        con.close()
        raise RuntimeError(f"No artists found with playlist_count >= {min_playlists}")

    artist_meta: dict[int, tuple[str, str, int, int]] = {}
    for aid, uri, name, pcount, tcount in eligible_rows:
        artist_meta[int(aid)] = (str(uri), str(name), int(pcount), int(tcount))

    track_rows = con.execute(
        """
        SELECT t.artist_id, t.track_id, t.track_name, t.playlist_count
        FROM read_parquet(?) t
        JOIN read_parquet(?) a USING (artist_id)
        WHERE a.playlist_count >= ?
        ORDER BY t.artist_id ASC, t.playlist_count DESC, t.track_id ASC
        """,
        [str(tracks_path), str(artists_path), min_playlists],
    ).fetchall()
    con.close()

    # Aggregate weighted embeddings + top distinct track names per artist
    eligible_ids = sorted(artist_meta.keys())
    aid_to_pos = {aid: i for i, aid in enumerate(eligible_ids)}
    acc = np.zeros((len(eligible_ids), dim), dtype=np.float32)
    wsum = np.zeros(len(eligible_ids), dtype=np.float64)
    top_tracks_map: dict[int, list[str]] = {}
    seen_names_map: dict[int, set[str]] = {}
    mapped_tracks = 0

    for aid, tid, tname, tplays in track_rows:
        aid_int = int(aid)
        tname_str = str(tname)

        names_list = top_tracks_map.setdefault(aid_int, [])
        seen_names = seen_names_map.setdefault(aid_int, set())
        if len(names_list) < top_n and tname_str and tname_str not in seen_names:
            names_list.append(tname_str)
            seen_names.add(tname_str)

        vec_idx = track_to_idx.get(int(tid))
        if vec_idx is not None:
            pos = aid_to_pos[aid_int]
            weight = float(max(1, int(tplays)))
            acc[pos] += weight * track_vecs[vec_idx]
            wsum[pos] += weight
            mapped_tracks += 1

    keep_mask = wsum > 0
    kept_aids = [aid for i, aid in enumerate(eligible_ids) if keep_mask[i]]
    if not kept_aids:
        raise RuntimeError("No eligible artists had tracks present in track_emb.parquet")

    acc = acc[keep_mask]
    wsum = wsum[keep_mask]
    acc = (acc / wsum[:, None]).astype(np.float32)
    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X = (acc / norms).astype(np.float32)
    del acc, track_vecs

    n_artists = len(kept_aids)
    effective_neighbors = min(n_neighbors, max(2, n_artists - 1))
    print(
        f"[03_umap] running UMAP n_neighbors={effective_neighbors} min_dist={min_dist} "
        f"metric=cosine on {n_artists:,} x {dim} ({mapped_tracks:,} embedded tracks)",
        flush=True,
    )
    t_umap = time.monotonic()
    import umap

    reducer = umap.UMAP(
        n_neighbors=effective_neighbors,
        min_dist=min_dist,
        metric="cosine",
        n_components=2,
        random_state=seed,
        n_jobs=os.cpu_count(),
    )
    coords = reducer.fit_transform(X)
    del X, reducer
    print(f"[03_umap] UMAP done in {time.monotonic() - t_umap:.1f}s", flush=True)

    # Sort by playlist_count DESC so top-N limits show the most prominent artists first
    playlist_counts = np.array([artist_meta[aid][2] for aid in kept_aids], dtype=np.int64)
    order = np.argsort(-playlist_counts, kind="mergesort")

    sorted_aids = np.array([kept_aids[i] for i in order], dtype=np.int32)
    sorted_uris = [artist_meta[int(aid)][0] for aid in sorted_aids]
    sorted_names = [artist_meta[int(aid)][1] for aid in sorted_aids]
    sorted_pcounts = playlist_counts[order]
    sorted_tcounts = np.array([artist_meta[int(aid)][3] for aid in sorted_aids], dtype=np.int32)
    sorted_x = coords[order, 0].astype(np.float32)
    sorted_y = coords[order, 1].astype(np.float32)
    sorted_top_tracks = [top_tracks_map.get(int(aid), []) for aid in sorted_aids]

    artifacts.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "artist_id": pa.array(sorted_aids, type=pa.int32()),
            "artist_uri": pa.array(sorted_uris, type=pa.string()),
            "artist_name": pa.array(sorted_names, type=pa.string()),
            "x": pa.array(sorted_x, type=pa.float32()),
            "y": pa.array(sorted_y, type=pa.float32()),
            "playlist_count": pa.array(sorted_pcounts, type=pa.int64()),
            "track_count": pa.array(sorted_tcounts, type=pa.int32()),
            "top_tracks": pa.array(sorted_top_tracks, type=pa.list_(pa.string())),
        }
    )
    pq.write_table(table, out_parquet, compression="zstd")
    print(f"[export] artist map → {out_parquet} ({out_parquet.stat().st_size / 1e6:.1f} MB)", flush=True)

    _plot_artist_map(sorted_x, sorted_y, sorted_pcounts, sorted_names, n_artists, out_png)

    manifest = {
        "n_artists": n_artists,
        "n_tracks_mapped": mapped_tracks,
        "min_playlists": min_playlists,
        "top_n_tracks": top_n,
        "umap_params": {
            "n_neighbors": effective_neighbors,
            "min_dist": min_dist,
            "metric": "cosine",
            "seed": seed,
        },
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out_manifest.write_text(json.dumps(manifest, indent=2))
    print(f"[save]  manifest → {out_manifest}", flush=True)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="recompute even if artifacts exist")
    parser.add_argument("--min-playlists", type=int, default=5, help="min playlist appearances per artist (default: 5)")
    parser.add_argument("--n-neighbors", type=int, default=UMAP_DEFAULTS["n_neighbors"], help="UMAP n_neighbors (default: 30)")
    parser.add_argument("--min-dist", type=float, default=UMAP_DEFAULTS["min_dist"], help="UMAP min_dist (default: 0.1)")
    parser.add_argument("--top-n", type=int, default=5, help="top track names per artist (default: 5)")
    parser.add_argument("--seed", type=int, default=UMAP_DEFAULTS["seed"], help="UMAP random state (default: 42)")
    args = parser.parse_args()
    try:
        umap_artists(
            force=args.force,
            min_playlists=args.min_playlists,
            n_neighbors=args.n_neighbors,
            min_dist=args.min_dist,
            top_n=args.top_n,
            seed=args.seed,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"UMAP_ARTISTS FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
