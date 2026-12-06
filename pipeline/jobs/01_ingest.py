"""01_ingest — parse Spotify MPD slices into normalized Parquet tables.

Reads `mpd.slice.*.json` files (or `.zip` archives containing them) from
`<DATA_DIR>/raw/mpd/` up to `--max-slices` (default: 50) and writes normalized
Parquet tables to `<DATA_DIR>/raw/spotify/`:

  * playlists.parquet        pid, name, modified_at, num_tracks, num_artists, num_followers, duration_ms
  * playlist_tracks.parquet  pid, pos, track_id, artist_id
  * tracks.parquet           track_id, track_uri, track_name, artist_id, artist_name, album_uri, album_name, duration_ms, playlist_count
  * artists.parquet          artist_id, artist_uri, artist_name, playlist_count, track_count

Optionally, when `--with-audio-features` is passed, streams
`ozefe/spotify_audio_features` from Hugging Face, joins on Base62 track ID, and
writes `audio_features.parquet`.

Run standalone:
  python pipeline/jobs/01_ingest.py [--max-slices 50] [--force] [--with-audio-features]
Run inside pipeline:
  imported by flows.py as a Prefect task.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SLICE_PATTERN = re.compile(r"mpd\.slice\.(\d+)-(\d+)\.json$")

AUDIO_FEATURES_BASE = (
    "https://huggingface.co/datasets/ozefe/spotify_audio_features/resolve/main/data"
)
AUDIO_FEATURE_SHARDS = [f"spotify_audio_features_{i}.parquet" for i in range(10)]
AUDIO_FEATURE_COLS = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]


def _slice_sort_key(name: str) -> tuple[int, int, str]:
    match = SLICE_PATTERN.search(name)
    if match:
        return (int(match.group(1)), int(match.group(2)), name)
    return (10**9, 10**9, name)


def _iter_slice_payloads(mpd_dir: Path, max_slices: int) -> list[tuple[str, bytes]]:
    """Collect up to `max_slices` slice paths (preferring loose JSON, else zip)."""
    json_files = sorted(
        (p for p in mpd_dir.rglob("mpd.slice.*.json") if p.is_file()),
        key=lambda p: _slice_sort_key(p.name),
    )
    if json_files:
        selected = json_files[:max_slices]
        return [(p.name, p.read_bytes()) for p in selected]

    zip_files = sorted(mpd_dir.glob("*.zip"))
    if zip_files:
        entries: list[tuple[Path, str]] = []
        for zp in zip_files:
            with zipfile.ZipFile(zp, "r") as zf:
                for member in zf.namelist():
                    if SLICE_PATTERN.search(member):
                        entries.append((zp, member))
        entries.sort(key=lambda item: _slice_sort_key(item[1]))
        if entries:
            selected_entries = entries[:max_slices]
            payloads: list[tuple[str, bytes]] = []
            by_zip: dict[Path, list[str]] = {}
            for zp, member in selected_entries:
                by_zip.setdefault(zp, []).append(member)
            for zp, members in by_zip.items():
                with zipfile.ZipFile(zp, "r") as zf:
                    for member in members:
                        payloads.append((Path(member).name, zf.read(member)))
            payloads.sort(key=lambda item: _slice_sort_key(item[0]))
            return payloads[:max_slices]

    raise FileNotFoundError(
        f"No mpd.slice.*.json files or .zip archives found in {mpd_dir}. "
        "Run `make download-mpd` (or place MPD slices in data/raw/mpd/) first."
    )


def _ingest_audio_features(
    spotify_dir: Path,
    track_uri_to_id: dict[str, int],
) -> dict:
    """Optionally download & join ozefe/spotify_audio_features onto ingested tracks."""
    import duckdb

    base62_to_track_id: dict[str, int] = {}
    for uri, tid in track_uri_to_id.items():
        base62 = uri.rsplit(":", 1)[-1]
        base62_to_track_id[base62] = tid

    cache_dir = spotify_dir / "_audio_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    matched_rows: dict[int, list[float]] = {}
    for shard_name in AUDIO_FEATURE_SHARDS:
        shard_path = cache_dir / shard_name
        if not shard_path.is_file():
            url = f"{AUDIO_FEATURES_BASE}/{shard_name}"
            print(f"[audio] downloading {url}", flush=True)
            tmp = shard_path.with_suffix(".parquet.part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(shard_path)

        cols_sql = ", ".join(["id"] + AUDIO_FEATURE_COLS)
        rows = con.execute(
            f"SELECT {cols_sql} FROM read_parquet(?)",
            [str(shard_path)],
        ).fetchall()
        for row in rows:
            tid = base62_to_track_id.get(str(row[0]))
            if tid is None or tid in matched_rows:
                continue
            vals = [float(v) if v is not None else 0.0 for v in row[1:]]
            matched_rows[tid] = vals

    con.close()

    out_path = spotify_dir / "audio_features.parquet"
    if not matched_rows:
        raise RuntimeError("No audio features matched ingested MPD tracks.")

    tids = np.array(sorted(matched_rows.keys()), dtype=np.int32)
    mat = np.array([matched_rows[int(tid)] for tid in tids], dtype=np.float32)

    means = mat.mean(axis=0, keepdims=True)
    stds = mat.std(axis=0, keepdims=True)
    stds[stds == 0] = 1.0
    z = (mat - means) / stds
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embed = (z / norms).astype(np.float32)

    arrays: list[pa.Array] = [pa.array(tids, type=pa.int32())]
    for col_idx in range(len(AUDIO_FEATURE_COLS)):
        arrays.append(pa.array(mat[:, col_idx], type=pa.float32()))
    embed_arr = pa.FixedSizeListArray.from_arrays(
        pa.array(embed.reshape(-1), type=pa.float32()),
        len(AUDIO_FEATURE_COLS),
    )
    arrays.append(embed_arr)

    table = pa.table(
        dict(zip(["track_id", *AUDIO_FEATURE_COLS, "embed"], arrays))
    )
    pq.write_table(table, out_path, compression="zstd")
    return {
        "audio_features_matched": int(len(tids)),
        "audio_features_bytes": out_path.stat().st_size,
    }


def ingest(
    max_slices: int = 50,
    force: bool = False,
    with_audio_features: bool = False,
) -> dict:
    """Stream Spotify MPD slices into normalized Parquet files under <DATA_DIR>/raw/spotify/."""
    if max_slices < 1:
        raise ValueError(f"max_slices must be >= 1, got {max_slices}")

    data_dir = Path(os.environ.get("RECOMUSIC_DATA_DIR", "data"))
    mpd_dir = data_dir / "raw" / "mpd"
    spotify_dir = data_dir / "raw" / "spotify"
    spotify_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = spotify_dir / "ingest.json"
    marker_path = spotify_dir / ".ingest-complete"
    required_files = [
        spotify_dir / "playlists.parquet",
        spotify_dir / "playlist_tracks.parquet",
        spotify_dir / "tracks.parquet",
        spotify_dir / "artists.parquet",
    ]

    if (
        not force
        and marker_path.is_file()
        and manifest_path.is_file()
        and all(f.is_file() for f in required_files)
    ):
        existing = json.loads(manifest_path.read_text())
        if existing.get("max_slices") == max_slices and (
            not with_audio_features or (spotify_dir / "audio_features.parquet").is_file()
        ):
            print(
                f"[01_ingest] already ingested {existing.get('n_slices')} slices "
                f"— use --force to re-ingest: {manifest_path}",
                flush=True,
            )
            return existing

    t0 = time.monotonic()

    # Collect slice paths without loading all bytes into memory at once
    loose_json = sorted(
        (p for p in mpd_dir.rglob("mpd.slice.*.json") if p.is_file()),
        key=lambda p: _slice_sort_key(p.name),
    )
    slice_sources: list[tuple[str, Path, str | None]] = []
    if loose_json:
        slice_sources = [(p.name, p, None) for p in loose_json[:max_slices]]
    else:
        zip_files = sorted(mpd_dir.glob("*.zip"))
        zip_entries: list[tuple[str, Path, str]] = []
        for zp in zip_files:
            with zipfile.ZipFile(zp, "r") as zf:
                for member in zf.namelist():
                    if SLICE_PATTERN.search(member):
                        zip_entries.append((Path(member).name, zp, member))
        zip_entries.sort(key=lambda item: _slice_sort_key(item[0]))
        slice_sources = zip_entries[:max_slices]

    if not slice_sources:
        raise FileNotFoundError(
            f"No mpd.slice.*.json files or .zip archives found in {mpd_dir}. "
            "Run `./venv/bin/python pipeline/jobs/download_mpd.py --max-slices 50` first."
        )

    print(
        f"[01_ingest] streaming {len(slice_sources)} MPD slices from {mpd_dir} → {spotify_dir}",
        flush=True,
    )

    playlists_schema = pa.schema(
        [
            ("pid", pa.int32()),
            ("name", pa.string()),
            ("modified_at", pa.int64()),
            ("num_tracks", pa.int32()),
            ("num_artists", pa.int32()),
            ("num_followers", pa.int32()),
            ("duration_ms", pa.int64()),
        ]
    )
    pt_schema = pa.schema(
        [
            ("pid", pa.int32()),
            ("pos", pa.int32()),
            ("track_id", pa.int32()),
            ("artist_id", pa.int32()),
        ]
    )

    playlists_tmp = spotify_dir / "playlists.parquet.tmp"
    pt_tmp = spotify_dir / "playlist_tracks.parquet.tmp"

    track_uri_to_id: dict[str, int] = {}
    track_uris: list[str] = []
    track_names: list[str] = []
    track_artist_ids: list[int] = []
    track_album_uris: list[str] = []
    track_album_names: list[str] = []
    track_durations: list[int] = []
    track_playlist_counts: list[int] = []

    artist_uri_to_id: dict[str, int] = {}
    artist_uris: list[str] = []
    artist_names: list[str] = []
    artist_playlist_counts: list[int] = []
    artist_track_counts: list[int] = []

    n_playlists = 0
    n_playlist_tracks = 0
    seen_pids: set[int] = set()

    zip_handles: dict[Path, zipfile.ZipFile] = {}
    pl_writer = pq.ParquetWriter(playlists_tmp, playlists_schema, compression="zstd")
    pt_writer = pq.ParquetWriter(pt_tmp, pt_schema, compression="zstd")

    try:
        for idx, (slice_name, src_path, member_name) in enumerate(slice_sources, start=1):
            if member_name is None:
                raw_bytes = src_path.read_bytes()
            else:
                zf = zip_handles.get(src_path)
                if zf is None:
                    zf = zipfile.ZipFile(src_path, "r")
                    zip_handles[src_path] = zf
                raw_bytes = zf.read(member_name)

            payload = json.loads(raw_bytes)
            playlists = payload.get("playlists", [])

            pids: list[int] = []
            names: list[str] = []
            modified_ats: list[int] = []
            num_tracks_list: list[int] = []
            num_artists_list: list[int] = []
            num_followers_list: list[int] = []
            durations_list: list[int] = []

            pt_pids: list[int] = []
            pt_pos: list[int] = []
            pt_track_ids: list[int] = []
            pt_artist_ids: list[int] = []

            for pl in playlists:
                pid = int(pl["pid"])
                if pid in seen_pids:
                    continue
                seen_pids.add(pid)

                raw_tracks = pl.get("tracks", [])
                pl_track_set: set[int] = set()
                pl_artist_set: set[int] = set()

                for tr in raw_tracks:
                    a_uri = str(tr["artist_uri"])
                    a_id = artist_uri_to_id.get(a_uri)
                    if a_id is None:
                        a_id = len(artist_uris)
                        artist_uri_to_id[a_uri] = a_id
                        artist_uris.append(a_uri)
                        artist_names.append(str(tr.get("artist_name", "")))
                        artist_playlist_counts.append(0)
                        artist_track_counts.append(0)

                    t_uri = str(tr["track_uri"])
                    t_id = track_uri_to_id.get(t_uri)
                    if t_id is None:
                        t_id = len(track_uris)
                        track_uri_to_id[t_uri] = t_id
                        track_uris.append(t_uri)
                        track_names.append(str(tr.get("track_name", "")))
                        track_artist_ids.append(a_id)
                        track_album_uris.append(str(tr.get("album_uri", "")))
                        track_album_names.append(str(tr.get("album_name", "")))
                        track_durations.append(int(tr.get("duration_ms", 0)))
                        track_playlist_counts.append(0)
                        artist_track_counts[a_id] += 1

                    pl_track_set.add(t_id)
                    pl_artist_set.add(a_id)

                    pt_pids.append(pid)
                    pt_pos.append(int(tr.get("pos", len(pt_pos))))
                    pt_track_ids.append(t_id)
                    pt_artist_ids.append(a_id)

                for t_id in pl_track_set:
                    track_playlist_counts[t_id] += 1
                for a_id in pl_artist_set:
                    artist_playlist_counts[a_id] += 1

                pids.append(pid)
                names.append(str(pl.get("name", "")))
                modified_ats.append(int(pl.get("modified_at", 0)))
                num_tracks_list.append(int(pl.get("num_tracks", len(raw_tracks))))
                num_artists_list.append(int(pl.get("num_artists", len(pl_artist_set))))
                num_followers_list.append(int(pl.get("num_followers", 0)))
                durations_list.append(int(pl.get("duration_ms", 0)))

            if pids:
                pl_table = pa.table(
                    {
                        "pid": pa.array(pids, type=pa.int32()),
                        "name": pa.array(names, type=pa.string()),
                        "modified_at": pa.array(modified_ats, type=pa.int64()),
                        "num_tracks": pa.array(num_tracks_list, type=pa.int32()),
                        "num_artists": pa.array(num_artists_list, type=pa.int32()),
                        "num_followers": pa.array(num_followers_list, type=pa.int32()),
                        "duration_ms": pa.array(durations_list, type=pa.int64()),
                    },
                    schema=playlists_schema,
                )
                pl_writer.write_table(pl_table)
                n_playlists += len(pids)

            if pt_pids:
                pt_table = pa.table(
                    {
                        "pid": pa.array(pt_pids, type=pa.int32()),
                        "pos": pa.array(pt_pos, type=pa.int32()),
                        "track_id": pa.array(pt_track_ids, type=pa.int32()),
                        "artist_id": pa.array(pt_artist_ids, type=pa.int32()),
                    },
                    schema=pt_schema,
                )
                pt_writer.write_table(pt_table)
                n_playlist_tracks += len(pt_pids)

            if idx % 10 == 0 or idx == len(slice_sources):
                print(
                    f"[01_ingest] slice {idx}/{len(slice_sources)} ({slice_name}): "
                    f"{n_playlists:,} playlists, {n_playlist_tracks:,} entries, "
                    f"{len(track_uris):,} tracks, {len(artist_uris):,} artists",
                    flush=True,
                )
    finally:
        pl_writer.close()
        pt_writer.close()
        for zf in zip_handles.values():
            zf.close()

    playlists_tmp.rename(spotify_dir / "playlists.parquet")
    pt_tmp.rename(spotify_dir / "playlist_tracks.parquet")

    tracks_table = pa.table(
        {
            "track_id": pa.array(range(len(track_uris)), type=pa.int32()),
            "track_uri": pa.array(track_uris, type=pa.string()),
            "track_name": pa.array(track_names, type=pa.string()),
            "artist_id": pa.array(track_artist_ids, type=pa.int32()),
            "artist_name": pa.array([artist_names[aid] for aid in track_artist_ids], type=pa.string()),
            "album_uri": pa.array(track_album_uris, type=pa.string()),
            "album_name": pa.array(track_album_names, type=pa.string()),
            "duration_ms": pa.array(track_durations, type=pa.int32()),
            "playlist_count": pa.array(track_playlist_counts, type=pa.int32()),
        }
    )
    pq.write_table(tracks_table, spotify_dir / "tracks.parquet", compression="zstd")

    artists_table = pa.table(
        {
            "artist_id": pa.array(range(len(artist_uris)), type=pa.int32()),
            "artist_uri": pa.array(artist_uris, type=pa.string()),
            "artist_name": pa.array(artist_names, type=pa.string()),
            "playlist_count": pa.array(artist_playlist_counts, type=pa.int64()),
            "track_count": pa.array(artist_track_counts, type=pa.int32()),
        }
    )
    pq.write_table(artists_table, spotify_dir / "artists.parquet", compression="zstd")

    manifest: dict = {
        "dataset": "spotify/mpd",
        "max_slices": max_slices,
        "n_slices": len(slice_sources),
        "slice_range": [slice_sources[0][0], slice_sources[-1][0]],
        "n_playlists": n_playlists,
        "n_playlist_tracks": n_playlist_tracks,
        "n_tracks": len(track_uris),
        "n_artists": len(artist_uris),
        "files": {
            name: {
                "bytes": (spotify_dir / name).stat().st_size,
                "rows": pq.ParquetFile(spotify_dir / name).metadata.num_rows,
            }
            for name in [
                "playlists.parquet",
                "playlist_tracks.parquet",
                "tracks.parquet",
                "artists.parquet",
            ]
        },
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    if with_audio_features:
        audio_info = _ingest_audio_features(spotify_dir, track_uri_to_id)
        manifest.update(audio_info)

    manifest_path.write_text(json.dumps(manifest, indent=2))
    marker_path.write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z"))

    total_mb = sum(f["bytes"] for f in manifest["files"].values()) / 1e6
    print(
        f"\n[01_ingest] complete: {n_playlists:,} playlists, {len(track_uris):,} tracks, "
        f"{len(artist_uris):,} artists ({total_mb:.1f} MB) in {manifest['elapsed_sec']}s → {spotify_dir}",
        flush=True,
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-slices", type=int, default=50, help="max MPD slices to ingest (default: 50)")
    parser.add_argument("--force", action="store_true", help="re-ingest even if cached")
    parser.add_argument(
        "--with-audio-features",
        action="store_true",
        help="also download and join ozefe/spotify_audio_features (~12.1 GB HF download)",
    )
    args = parser.parse_args()
    try:
        ingest(
            max_slices=args.max_slices,
            force=args.force,
            with_audio_features=args.with_audio_features,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"INGEST FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
