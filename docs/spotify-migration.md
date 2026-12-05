# Spotify MPD Migration Guide

Blueprint and operational runbook for migrating **RecoMusic** from anonymized Yambda-50M IDs to the **Spotify Million Playlist Dataset (MPD)** (with optional companion Spotify Audio Features) so all views display real playlist titles, track names, artist names, and album names.

---

## 1. Motivation & Scope

### Why migrate
Yambda-50M strips all text metadata and remaps `uid`, `item_id`, `artist_id`, and `album_id` to opaque numeric integers. Those identifiers cannot be resolved back to real track or artist names.

Switching to the **Spotify Million Playlist Dataset (MPD)** (ACM RecSys Challenge 2018) provides real-world `name` (playlist title), `track_name`, `artist_name`, `album_name`, `duration_ms`, and Spotify URIs across up to 1,000,000 user-curated playlists.

### What changes vs. what stays the same

| Layer | Stays the same | Changes for Spotify MPD |
|---|---|---|
| Serving architecture | Zero-backend static S3 + CloudFront + DuckDB-WASM | Artifact schemas include string metadata (`track_name`, `artist_name`, `album_name`, `name`) |
| Partitioning | 100 Parquet shards (`part-000.parquet`..`part-099.parquet`) | Partition key changes from `(user_id // 100) % 100` to `pid % 100` |
| ML core | Item2Vec (`gensim` Word2Vec), UMAP 2D, serendipity scoring | Sequences come from playlists (`pid`) instead of user listen timestamps |
| Artist UMAP | Weighted-mean embeddings + UMAP (`cosine`) + Plotly `scattergl` | Uses 100%-coverage Item2Vec artist vectors; tooltip & search use `artist_name` |
| Serendipity | `α·relevance + β·novelty + γ·diversity`, new-artist penalty | Content space uses joined 9-dim audio features when available, with Item2Vec centroid + log-popularity fallback |
| Infra / CI | Terraform (`s3.tf`, `cloudfront.tf`, `iam.tf`, `budgets.tf`), `Makefile` | Only `Makefile` ingest flags/targets adjusted if desired |

---

## 2. Data Acquisition & Local Staging

Place raw Spotify MPD files in `data/raw/mpd/` (gitignored). The ingest job will support both a prototype subset (`--max-slices 50` = 50,000 playlists, ~3.3M track entries) and the full 1,000-slice dataset (`1,000,000` playlists).

### Option A — Kaggle API (automated CLI)

1. Generate an API token (`kaggle.json`) from your Kaggle account settings and place it at `~/.kaggle/kaggle.json` (`chmod 600 ~/.kaggle/kaggle.json`).
2. Install or run the Kaggle CLI and download into `data/raw/mpd/`:
   ```bash
   pip install kaggle
   kaggle datasets download -d himanshuwagh/spotify-million -p data/raw/mpd/ --unzip
   ```
   (If downloaded as a `.zip` without `--unzip`, `01_ingest.py` can stream `mpd.slice.*.json` directly from the archive without extracting ~33 GB of JSON to disk.)

### Option B — AIcrowd Manual Download

1. Register / accept the competition rules on the AIcrowd Spotify Million Playlist Dataset page.
2. Download the dataset archive or slice files and place either the `.zip`/`.tar.gz` or extracted `mpd.slice.*.json` files under:
   ```text
   data/raw/mpd/
   ```

### Optional Companion Audio Features (open Hugging Face Parquet, no login)

To preserve an orthogonal **audio-content space** for `05_surprise.py` (danceability, energy, valence, tempo, acousticness, instrumentalness, speechiness, liveness, loudness):

- Source: `https://huggingface.co/datasets/ozefe/spotify_audio_features` (Parquet, Zstd-compressed).
- Join key: 22-character Spotify Base62 track ID extracted from `track_uri` (`track_uri.split(":")[-1]`).
- `01_ingest.py` will download/stream the audio features Parquet (when `--with-audio-features` is passed), filter down to tracks present in the ingested MPD slice subset, z-score standardize the 9 numeric audio features, L2-normalize them into `embed: fixed_size_list<float32, 9>`, and write `data/raw/spotify/audio_features.parquet`.
- Because external audio-feature dumps may not cover 100% of MPD tracks, `05_surprise.py` falls back gracefully when coverage is partial or missing (using Item2Vec centroid distance + log-popularity debiasing).

### Disk Space & Managing Existing Yambda Files

Current disk usage from the completed Yambda-50M baseline:
- `data/raw/` (~14 GB, dominated by `embeddings.parquet` at 13.8 GB)
- `data/artifacts/` (~374 MB)

Before running the Spotify ingest, archive or remove the old Yambda files if you want to reclaim disk space:

```bash
# Option 1: remove Yambda raw & artifact files (keeps .gitkeep files)
find data/raw -maxdepth 1 -type f ! -name '.gitkeep' -delete
rm -rf data/artifacts/recs data/artifacts/surprise
find data/artifacts -maxdepth 1 -type f ! -name '.gitkeep' -delete

# Option 2: move Yambda artifacts to a backup folder outside data/ if you want to compare later
mkdir -p ../RecoMusic-yambda-backup/{raw,artifacts}
mv data/raw/*.parquet data/raw/ingest.json data/raw/.ingest-complete ../RecoMusic-yambda-backup/raw/
mv data/artifacts/* ../RecoMusic-yambda-backup/artifacts/
```

---

## 3. Exact Schema Contracts

### 3.1 Normalized Raw Tables (`data/raw/spotify/`)

`01_ingest.py` parses `mpd.slice.*.json` incrementally (streaming slice-by-slice to keep RAM well under 4 GB) and writes normalized, dictionary-indexed Parquet tables:

#### `playlists.parquet`
| Column | Type | Notes |
|---|---|---|
| `pid` | `int32` | Playlist ID (`0..999,999`) |
| `name` | `string` | Playlist title (e.g. `"Throwbacks"`) |
| `modified_at` | `int64` | Unix epoch seconds (used for chronological split) |
| `num_tracks` | `int32` | Total tracks in playlist |
| `num_artists` | `int32` | Unique artists in playlist |
| `num_followers` | `int32` | Follower count |
| `duration_ms` | `int64` | Total playlist duration in ms |

#### `playlist_tracks.parquet`
| Column | Type | Notes |
|---|---|---|
| `pid` | `int32` | Foreign key → `playlists.pid` |
| `pos` | `int32` | 0-indexed position inside playlist |
| `track_id` | `int32` | Dense integer ID assigned at ingest |
| `artist_id` | `int32` | Dense integer ID assigned at ingest |

#### `tracks.parquet`
| Column | Type | Notes |
|---|---|---|
| `track_id` | `int32` | Primary key |
| `track_uri` | `string` | `spotify:track:<base62>` |
| `track_name` | `string` | Human-readable track title |
| `artist_id` | `int32` | Primary artist ID |
| `artist_name` | `string` | Human-readable artist name |
| `album_uri` | `string` | `spotify:album:<base62>` |
| `album_name` | `string` | Human-readable album title |
| `duration_ms` | `int32` | Track duration in ms |
| `playlist_count` | `int32` | Number of playlists containing this track |

#### `artists.parquet`
| Column | Type | Notes |
|---|---|---|
| `artist_id` | `int32` | Primary key |
| `artist_uri` | `string` | `spotify:artist:<base62>` |
| `artist_name` | `string` | Human-readable artist name |
| `playlist_count` | `int64` | Playlist appearances across ingested slices |
| `track_count` | `int32` | Distinct tracks in ingested slices |

#### `audio_features.parquet` *(optional)*
| Column | Type | Notes |
|---|---|---|
| `track_id` | `int32` | Foreign key → `tracks.track_id` |
| `danceability` | `float32` | Raw Spotify feature `[0, 1]` |
| `energy` | `float32` | Raw Spotify feature `[0, 1]` |
| `loudness` | `float32` | Raw Spotify feature (dB) |
| `speechiness` | `float32` | Raw Spotify feature `[0, 1]` |
| `acousticness` | `float32` | Raw Spotify feature `[0, 1]` |
| `instrumentalness` | `float32` | Raw Spotify feature `[0, 1]` |
| `liveness` | `float32` | Raw Spotify feature `[0, 1]` |
| `valence` | `float32` | Raw Spotify feature `[0, 1]` |
| `tempo` | `float32` | Raw Spotify feature (BPM) |
| `embed` | `fixed_size_list<float32, 9>` | Z-score standardized & L2-normalized vector |

#### Manifest & Marker
- `data/raw/spotify/ingest.json`: slice range, row counts (`playlists`, `playlist_tracks`, `tracks`, `artists`, `audio_features_matched`), `max_slices`, elapsed seconds.
- `data/raw/spotify/.ingest-complete`: completion marker for cache-skipping.

---

### 3.2 Frontend Serving Artifacts (`data/artifacts/`)

#### `playlists_index.parquet`
Queryable from DuckDB-WASM for instant playlist title search, follower/track stats, and displaying what is already in the selected playlist:

| Column | Type | Notes |
|---|---|---|
| `pid` | `int32` | Playlist ID (only playlists included in `recs/` & `surprise/`) |
| `name` | `string` | Playlist title |
| `num_tracks` | `int32` | Total track count |
| `num_artists` | `int32` | Distinct artist count |
| `num_followers` | `int32` | Follower count |
| `seed_tracks` | `list<string>` | First 5–10 seed tracks formatted as `"Track Name — Artist Name"` |

#### `artist_umap.parquet`
| Column | Type | Notes |
|---|---|---|
| `artist_id` | `int32` | Dense artist ID |
| `artist_uri` | `string` | `spotify:artist:<base62>` |
| `artist_name` | `string` | Real artist name (for tooltip, search, inspector) |
| `x` | `float32` | UMAP X coordinate |
| `y` | `float32` | UMAP Y coordinate |
| `playlist_count` | `int64` | Total playlist appearances (for coloring & default top-N filter) |
| `track_count` | `int32` | Distinct tracks by artist |
| `top_tracks` | `list<string>` | Top 5 track titles (`track_name`) ordered by playlist frequency |

#### `recs/part-000.parquet` .. `part-099.parquet` (partition key `pid % 100`)
| Column | Type | Notes |
|---|---|---|
| `pid` | `int32` | Playlist ID |
| `track_id` | `int32` | Recommended track ID |
| `track_uri` | `string` | `spotify:track:<base62>` |
| `track_name` | `string` | Track title |
| `artist_id` | `int32` | Artist ID (enables "Locate on Map" directly from Recs too) |
| `artist_name` | `string` | Artist name |
| `album_name` | `string` | Album title |
| `duration_ms` | `int32` | Track duration in ms |
| `score` | `float32` | Item2Vec cosine similarity to playlist seed centroid |
| `rank` | `int32` | `1..20` |

#### `surprise/part-000.parquet` .. `part-099.parquet` (partition key `pid % 100`)
| Column | Type | Notes |
|---|---|---|
| `pid` | `int32` | Playlist ID |
| `track_id` | `int32` | Recommended track ID |
| `track_uri` | `string` | `spotify:track:<base62>` |
| `track_name` | `string` | Track title |
| `artist_id` | `int32` | Artist ID |
| `artist_name` | `string` | Artist name |
| `album_name` | `string` | Album title |
| `duration_ms` | `int32` | Track duration in ms |
| `score` | `float32` | `alpha*rel_norm + beta*nov_norm + gamma*div_norm` |
| `relevance` | `float32` | Item2Vec preference cosine similarity |
| `novelty` | `float32` | Content/centroid distance + popularity debiasing |
| `diversity` | `float32` | Min distance to seed tracks |
| `rank` | `int32` | `1..20` |
| `is_new_artist` | `bool` | Artist absent from playlist seed |
| `is_novel` | `bool` | `novelty >= 0.5` |
| `is_relevant` | `bool` | `relevance >= 0.5` |
| `is_serendipitous` | `bool` | `is_novel && is_relevant && is_new_artist` |

---

## 4. File-by-File Migration Matrix

### Pipeline (`pipeline/jobs/`)

1. **`pipeline/jobs/01_ingest.py`**
   - Replace Yambda Hugging Face URLs with MPD ingestion from `data/raw/mpd/` (supports `--source local|kaggle`, `--max-slices 50`, `--with-audio-features`, `--force`).
   - Stream `mpd.slice.*.json` files (either directly from `.json` or inside `.zip`) into `data/raw/spotify/{playlists,playlist_tracks,tracks,artists}.parquet`.
   - Assign deterministic dense `track_id` and `artist_id` sorted or tracked cleanly so downstream numpy indexing stays compact.
   - Optionally fetch & filter `ozefe/spotify_audio_features` into `data/raw/spotify/audio_features.parquet`.

2. **`pipeline/jobs/02_item2vec.py`**
   - Read `data/raw/spotify/playlist_tracks.parquet` ordered by `(pid, pos)` instead of Yambda `listens.parquet`.
   - Train `gensim.models.Word2Vec` (`dim=64`, `window=10`, `epochs=10`, `min_count=5`, `sg=1`, `negative=10`) over playlist track sequences.
   - Chronological playlist holdout split using `playlists.modified_at`: train Item2Vec on earlier playlists (or evaluate held-out second half of recent playlists with `>= 20` tracks using first half as seed context, ensuring zero target leakage).
   - Export `data/artifacts/track_emb.parquet` (`track_id: uint32`, `embed: fixed_size_list<float32, 64>`) and `data/artifacts/item2vec_metrics.json` (`r_precision`, `p10`, `r10`, `ndcg10`, `eval_playlists`).

3. **`pipeline/jobs/03_umap_artists.py`**
   - Join `tracks.parquet` + `artists.parquet` + `track_emb.parquet`.
   - Compute `playlist_count`-weighted mean Item2Vec vector per artist (L2-normalized) for artists meeting `--min-playlists`.
   - Run UMAP (`n_neighbors=30`, `min_dist=0.1`, `metric="cosine"`, `seed=42`).
   - Export `data/artifacts/artist_umap.parquet` including `artist_name` and `top_tracks: list<string>` (real track names), plus `artist_map.png` and `artist_umap_manifest.json`.

4. **`pipeline/jobs/04_recs.py`**
   - Select target playlists with `>= --min-tracks` (e.g. `20`, capped at e.g. `10,000` playlists in prototype mode or configurable via `--max-playlists`).
   - Seed profile = L2-normalized mean of Item2Vec embeddings for the playlist's seed tracks (all tracks except held-out or full playlist minus self).
   - Score top-20 unseen tracks per playlist, join `tracks.parquet` to attach `track_uri`, `track_name`, `artist_id`, `artist_name`, `album_name`, `duration_ms`.
   - Partition by `pid % 100` into `data/artifacts/recs/part-000.parquet`..`part-099.parquet`.
   - Export `data/artifacts/playlists_index.parquet` (title, counts, `seed_tracks`) and `recs_manifest.json`.

5. **`pipeline/jobs/05_surprise.py`**
   - Generate top-M (`100`) Item2Vec candidates per playlist.
   - Compute novelty & diversity against `audio_features.parquet` where available, falling back seamlessly to Item2Vec centroid distance + log-popularity debiasing (`1 - log(1 + playlist_count) / max_log_pop` blended with embedding distance) when audio features are absent or missing for a track.
   - Apply new-artist preference filter (`artist_id` not in playlist's seed artists).
   - Join `tracks.parquet` metadata and write `data/artifacts/surprise/part-000.parquet`..`part-099.parquet` partitioned by `pid % 100`.
   - Evaluate Baseline vs Surprise (`novelty@k`, `diversity@k`, `new_artist_rate@k`, `serendipity@k`, `r_precision`) and export `surprise_metrics.json` & `surprise_manifest.json`.

6. **`Makefile`**
   - Update `ingest`, `item2vec`, `artist-map`, `recs`, `surprise` target help descriptions/flags (e.g. `MPD_SLICES ?= 50` passed as `--max-slices $(MPD_SLICES)` to `01_ingest.py`).

### Frontend (`frontend/src/`)

7. **`frontend/src/types.ts`**
   - Rename/add playlist-centric types: `PlaylistSummary` (`pid`, `name`, `num_tracks`, `num_artists`, `num_followers`, `seed_tracks`), `RecRow` & `SurpriseRow` (with `pid`, `track_id`, `track_uri`, `track_name`, `artist_id`, `artist_name`, `album_name`, `duration_ms`), `ArtistPoint` (with `artist_name`, `artist_uri`, `playlist_count`, `track_count`, `top_tracks: string[]`).
   - Update `RecsManifest`, `SurpriseManifest`, `Item2VecMetrics` (include `r_precision`), `ArtistUmapManifest`, and component prop interfaces (`pid: number`, `playlist: PlaylistSummary | null`).

8. **`frontend/src/lib/duckdb.ts`**
   - Update `computeShard(pid)` to `String(pid % 100).padStart(3, '0')`.
   - Add `fetchPlaylistsIndex()` and `searchPlaylists(query: string, limit?: number)` over `playlists_index.parquet`.
   - Update `fetchRecs(pid)`, `fetchSurprise(pid)`, `fetchArtistMap(limit)`, `fetchArtistsByIds(artistIds)`, and add `searchArtistsByName(query: string, limit?: number)` so the Artist Map supports typing `"Radiohead"` or `"Daft Punk"` instead of only numeric IDs.

9. **`frontend/src/App.tsx`**
   - Replace the numeric `User ID` input with a **Playlist Explorer / Selector**: search playlists by title (`"90s rock"`, `"chill"`, `"workout"`), quick-pick curated playlists with track count & follower chips, **"Random Playlist"** button, active `pid % 100` shard badge, and a collapsible **"Seed Tracks in Playlist"** strip showing real `"Track — Artist"` names from `playlists_index.parquet` so the recommendations have immediate musical context.

10. **`frontend/src/components/Recos.tsx`**
    - Render **Track Name**, **Artist Name**, **Album Name**, formatted **Duration (`m:ss`)**, Rank, and Similarity Score, plus a **"Locate on Map"** button per artist and text filter across track/artist/album names.

11. **`frontend/src/components/Surprise.tsx`**
    - Render real **Track Name**, **Artist Name**, **Album Name**, formatted **Duration**, **"Take me out of my bubble"** button, `Relevance / Novelty / Diversity` bars, badges (`Serendipitous`, `New Artist`, `Novel`, `Relevant`), **"Locate on Map"** (`artist_id` + `artist_name`), and Baseline vs Surprise validation strip.

12. **`frontend/src/components/ArtistMap.tsx`**
    - Plot 2D UMAP colored by `log10(playlist_count)` with real **`artist_name`** and real **`top_tracks`** titles in Plotly hover tooltips.
    - Replace numeric-only search with **Artist Name + ID search** (autocomplete / instant DuckDB `ILIKE` match on `artist_name`) and show real artist name + top tracks in the inspector panel.

### Documentation

13. **`README.md`**
    - Update dataset description, architecture diagram, `pid % 100` data contract, quickstart (`MPD_SLICES`), and Spotify MPD evaluation results table once pipeline metrics are recorded.

---

## 5. Step-by-Step Execution & Verification Checklist

- [x] **Step 0 — Plan & Migration Docs:** Update `plan.md` and create `docs/spotify-migration.md`.
- [ ] **Step 1 — Stage Raw MPD Data:** Download MPD into `data/raw/mpd/` (via Kaggle CLI or AIcrowd) and optionally archive/clean old Yambda files in `data/`.
- [ ] **Step 2 — Prototype Pipeline (`MPD_SLICES=50`):**
  - Run `01_ingest.py --max-slices 50` (and `--with-audio-features` if desired).
  - Run `02_item2vec.py`, `03_umap_artists.py`, `04_recs.py`, `05_surprise.py`.
  - Verify `playlists_index.parquet`, `artist_umap.parquet`, `recs/part-000..099.parquet`, `surprise/part-000..099.parquet`, and JSON manifests exist and contain real names.
- [ ] **Step 3 — Migrate Frontend:**
  - Update `types.ts`, `duckdb.ts`, `App.tsx`, `Recos.tsx`, `Surprise.tsx`, `ArtistMap.tsx`.
  - Verify `npx --prefix frontend tsc --noEmit` and `npm --prefix frontend run build` succeed cleanly.
- [ ] **Step 4 — Live Browser Verification on `localhost`:**
  - Search playlists by title, verify `recs/part-XXX.parquet` & `surprise/part-XXX.parquet` HTTP requests for `pid % 100`, verify real track/artist/album names across all tabs, test **"Take me out of my bubble"** + **"Locate on Map"** + Artist Name search on the UMAP scatter plot.
- [ ] **Step 5 — Scale-Up (Optional):**
  - Re-run with `MPD_SLICES=100` or `MPD_SLICES=1000` (full 1M playlists) once prototype behavior and AWS artifact budgets are confirmed, then proceed to Phase 5 (AWS Deploy).
