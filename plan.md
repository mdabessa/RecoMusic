# RecoMusic — Project Plan

A portfolio-grade music recommendation system built on the **Spotify Million Playlist Dataset (MPD)** (with optional companion Spotify Audio Features),
combining batch ML compute, a full React frontend, and AWS free-tier
serving via Terraform. Three flagship features:

1. **Recommend music** — personalized playlist continuation recommendations (Item2Vec baseline + ALS fallback)
2. **Serendipity** — "discover a distant track you'll probably like" (out-of-bubble discovery with real track & artist names)
3. **Artist proximity map** — 2D UMAP projection of artists from Item2Vec embeddings (with real artist names, search, and top track titles)

**Core architectural principle:** heavy compute runs **locally** (Docker, `local[*]`),
AWS is used **only to serve precomputed artifacts**. Zero backend servers,
zero Lambda, zero cold starts.

---

## 1. Goals & Non-Goals

### Goals

- End-to-end pipeline: raw data → trained models → static artifacts → public site
- Reproducible: `make pipeline && make up` from a clean clone
- Cheap to run, cheap to tear down: `make down` returns cost to $0
- Demonstrates: PySpark, ML, UMAP, DuckDB, React/TS, Terraform, CI/CD, IaC
- Honest evaluation (temporal split, novelty, serendipity metrics)

### Non-Goals

- Real-time serving / online learning
- User auth, accounts, or personal data
- Production SLAs, multi-region, HA
- Heavy infra (Kubernetes, EMR, SageMaker endpoints)

---

## 2. Dataset

**Spotify Million Playlist Dataset (MPD)** (ACM RecSys Challenge 2018) with optional companion Spotify Audio Features (`ozefe/spotify_audio_features` on Hugging Face).
Contains: `pid` (playlist ID `0..999,999`), `name` (playlist title), `modified_at`, `num_followers`, and ordered tracks with `pos`, `track_uri`, `track_name`, `artist_uri`, `artist_name`, `album_uri`, `album_name`, `duration_ms`.

- Full scale: 1,000 JSON slices (`mpd.slice.*.json`), 1M playlists, ~66M playlist-track entries, ~2.26M unique tracks, ~296K artists (~5.4 GB compressed / ~33 GB uncompressed JSON → ~1.5–2 GB normalized Parquet).
- Optional companion audio features: join on Base62 Spotify track ID (`track_uri.split(":")[-1]`) against an open Hugging Face Parquet dataset (e.g. `ozefe/spotify_audio_features`: `danceability`, `energy`, `valence`, `tempo`, `acousticness`, `instrumentalness`, `speechiness`, `liveness`, `loudness`) for orthogonal content-space serendipity & sonic descriptors, with a clean Item2Vec + popularity-debiasing fallback when audio features are absent.
- Why we migrated from Yambda-50M: Yambda anonymizes all identifiers and strips text metadata, leaving only numeric IDs in the UI; Spotify MPD preserves real playlist, track, artist, and album names.

**Migration path:** prototype on **MPD-50K / MPD-100K** (first 50–100 slices: 50K–100K playlists, ~3.3M–6.6M track entries; runs in minutes on 4 GB RAM) → scale to **MPD-1M** once pipeline & UI are verified.

---

## 3. Architecture

```text
┌──────────────────────────────────────────────────────────────────┐
│ PHASE 1 — COMPUTE (local, Docker Compose, $0)                    │
│                                                                  │
│   Spotify MPD slices (50K–1M playlists) + optional audio features  │
│         ↓                                                        │
│   Batch jobs (Docker / DuckDB + PySpark, local[4], 4GB)          │
│   01_ingest → 02_item2vec → 03_umap → 04_recs → 05_surprise      │
│         ↓                                                        │
│   Orchestration: Prefect 3 (local, dashboard :4200)              │
│         ↓                                                        │
│   Artifacts: playlists_index.parquet, artist_umap.parquet,       │
│              recs/part-*.parquet, surprise/part-*.parquet        │
└──────────────────────────────────────────────────────────────────┘
                         ↓ (aws s3 sync)
┌──────────────────────────────────────────────────────────────────┐
│ PHASE 2 — SERVING (AWS free tier)                                │
│                                                                  │
│   S3 (private) ── OAC ──→ CloudFront (single HTTPS URL)          │
│   │                        │                                     │
│   ├── /frontend/          ├── React + Vite + TS                  │
│   ├── /data/*.parquet     ├── DuckDB-WASM (browser SQL)          │
│   └── /data/recs/...      └── Plotly.js (artist map)             │
│                                                                  │
│   Zero backend. DuckDB-WASM uses HTTP range requests on S3.      │
└──────────────────────────────────────────────────────────────────┘
                         ↑
┌──────────────────────────────────────────────────────────────────┐
│ PHASE 0 — INFRA (Terraform + Makefile)                           │
│   make up   → terraform apply + s3 sync + CF invalidate          │
│   make down → terraform destroy (bucket included)                │
│   make cost → AWS Cost Explorer snapshot                         │
└──────────────────────────────────────────────────────────────────┘
```

---

## 4. Stack

| Layer            | Tool                        | Rationale                                    |
|------------------|-----------------------------|----------------------------------------------|
| Batch compute    | PySpark (local)             | Core learning target; runs in 4 GB           |
| Orchestration    | Prefect 3                   | Pythonic, 1 container, free dashboard        |
| Containers       | Docker Compose              | One command to run everything                |
| Artifact store   | S3 + Parquet                | DuckDB-WASM reads natively                   |
| Browser SQL      | DuckDB-WASM                 | HTTP range requests → no backend             |
| Frontend         | React + Vite + TypeScript   | Modern, fast HMR                             |
| Charts           | Plotly.js (+ deck.gl opt.)  | Great scatter; WebGL if needed               |
| IaC              | Terraform                   | As requested                                 |
| CI/CD            | GitHub Actions (OIDC)       | No stored AWS keys                           |
| Automation       | Makefile (root)             | `up / down / deploy / pipeline / cost`       |

**Explicitly rejected:** Lambda, API Gateway, ECS/Fargate, EMR, Glue,
NAT Gateway — all either overkill or outside free tier.

---

## 5. Features & ML Pipeline

### 5.1 Baseline recommendation (Playlist Continuation)

- **Model:** Item2Vec (gensim Word2Vec skip-gram over per-playlist track sequences, `dim=64`, `window=10`, `epochs=10`, `min_count=5`).
  Fallback: `pyspark.ml.recommendation.ALS` (implicit).
- **Evaluation:** chronological split on playlist `modified_at` (train/eval playlist holdout with zero leakage). For each evaluation playlist with `>= 20` tracks, use the first half as seed context and evaluate recovery of the held-out second half.
- **Metrics:** `R-Precision`, `precision@10`, `recall@10`, `NDCG@10`.

### 5.2 Artist proximity map

- Compute artist vector = playlist-appearance-weighted mean of its tracks'
  **Item2Vec embeddings** (100% artist coverage across MPD, capturing genre/scene/era proximity).
- Reduce to 2D with **UMAP** (`n_neighbors=30`, `min_dist=0.1`, `metric=cosine`).
- Export `artist_umap.parquet` (`artist_id`, `artist_uri`, `artist_name`, `x`, `y`, `playlist_count`, `track_count`, `top_tracks` as real track names).
- Frontend renders with Plotly scatter; hover shows artist name and top track titles.

### 5.3 Serendipity / "out-of-bubble" discovery

Two spaces matter: **preference** (playlist co-occurrence via Item2Vec) and
**content / novelty** (audio features when joined, or Item2Vec centroid distance + popularity debiasing). Serendipity = maximize both while fighting their natural conflict.

1. Seed context: first N tracks of the target playlist → Item2Vec preference centroid → top-M unseen continuation candidates (relevance)
2. Content / novelty space: standardized 9-dim Spotify audio features when joined via `audio_features.parquet`, with graceful fallback to Item2Vec centroid distance + log-popularity debiasing
3. Novelty filter: penalize/filter candidates whose `artist_id` already appears in the seed playlist
4. Final score = `α·relevance + β·novelty + γ·diversity`

**Optional stretch:** "bridge" recommendations — shortest path in the
artist similarity graph from the playlist's seed centroid to a distant cluster.
Frontend shows the "journey" (intermediate bridge tracks), not just the
destination.

**Metrics:** `novelty@k`, `diversity@k`, `new_artist_rate@k`, and `serendipity@k`.

---

## 6. Repository Layout

```text
RecoMusic/
├── Makefile
├── docker-compose.yml
├── plan.md
├── README.md
├── docs/
│   └── spotify-migration.md
├── pipeline/
│   ├── Dockerfile
│   ├── requirements.txt        # pyspark, prefect, umap-learn, duckdb, boto3
│   ├── flows.py                # Prefect @flow orchestrating the jobs
│   └── jobs/
│       ├── 01_ingest.py
│       ├── 02_item2vec.py
│       ├── 03_umap_artists.py
│       ├── 04_recs.py
│       └── 05_surprise.py
├── frontend/
│   ├── package.json
│   ├── vite.config.ts
│   └── src/
│       ├── lib/
│       │   └── duckdb.ts
│       ├── components/
│       │   ├── ArtistMap.tsx
│       │   ├── Recos.tsx
│       │   └── Surprise.tsx
│       └── App.tsx
├── infra/terraform/
│   ├── main.tf
│   ├── s3.tf
│   ├── cloudfront.tf
│   ├── iam.tf
│   ├── budgets.tf
│   └── outputs.tf
└── .github/workflows/
    └── deploy.yml
```

---

## 7. Phases & Tasks

### Phase 0 — Scaffolding

- [x] Create repo, `plan.md`, `README.md` with architecture diagram
- [x] `docker-compose.yml` with `spark` and `prefect` services
- [x] Root `Makefile` stubs (`pipeline`, `deploy`, `up`, `down`, `cost`)
- [x] `pipeline/Dockerfile` (Python 3.11 + PySpark 3.5 + Prefect 3)
- [x] `pip install` everything; smoke test `pyspark` import

### Phase 1 — Ingest + Baseline ML (Yambda-50M baseline)

- [x] `01_ingest.py`: download Yambda-50M to `./data/raw`, cache, sanity-check row counts
- [x] `02_item2vec.py`: build per-user sequences → train Word2Vec (dim=64, window=10, epochs=10)
- [x] Evaluation job: temporal split, `p10/r10/NDCG@10`
- [x] Persist `track_emb.parquet`, `item2vec_metrics.json`
- [x] **Milestone: baseline metrics recorded (Yambda-50M)**

### Phase 2 — Artist Map (Yambda-50M baseline)

- [x] `03_umap_artists.py`: aggregate embeddings per artist, UMAP 2D
- [x] Export `artist_umap.parquet`
- [x] Static local plot (matplotlib) as sanity check
- [x] **Milestone: artist map rendered locally (Yambda-50M)**

### Phase 3 — Serendipity (Yambda-50M baseline)

- [x] `04_recs.py`: top-20 per user, partition by `user_id % 100` (actually `(user_id // 100) % 100` due to Yambda user IDs being multiples of 100)
- [x] `05_surprise.py`: implement relevance + novelty + diversity scoring
- [x] Metrics: `novelty@k`, `serendipity@k` on validation
- [x] Partition parquet outputs by `user_id % N` for DuckDB range requests (`(user_id // 100) % 100` for both `recs/` and `surprise/`)
- [x] **Milestone: core ML features complete (Yambda-50M)**

### Phase 4 — Frontend (Yambda-50M baseline)

- [x] Vite + React + TS scaffold; DuckDB-WASM init
- [x] `ArtistMap.tsx` (Plotly scatter, hover tooltip)
- [x] `Recos.tsx` (list from DuckDB query on partition parquet)
- [x] `Surprise.tsx` ("Take me out of my bubble" button)
- [x] Run frontend against **local** parquet files (no AWS yet)
- [x] **Milestone: fully functional site on localhost (Yambda-50M)**

### Phase 4.5 — Spotify MPD Migration

- [x] Update `plan.md` and author `docs/spotify-migration.md` migration blueprint
- [x] Acquire Spotify MPD slices into `data/raw/mpd/` (Kaggle CLI `himanshuwagh/spotify-million` or AIcrowd) + optional audio features (`ozefe/spotify_audio_features`)
- [x] Migrate `01_ingest.py`: parse/stream MPD slices into normalized Parquet (`data/raw/spotify/{playlists,playlist_tracks,tracks,artists}.parquet`, optional `audio_features.parquet`)
- [x] Migrate `02_item2vec.py`: train Item2Vec on playlist sequences; evaluate zero-leakage playlist continuation (`R-Precision`, `p@10`, `r@10`, `NDCG@10`)
- [x] Migrate `03_umap_artists.py`: weighted-mean Item2Vec artist vectors → UMAP 2D with real `artist_name` and `top_tracks` titles
- [x] Migrate `04_recs.py` & `05_surprise.py`: export `playlists_index.parquet` + `pid % 100` sharded `recs/` and `surprise/` with `track_name`, `artist_name`, `album_name`, `duration_ms`
- [x] Migrate frontend (`types.ts`, `duckdb.ts`, `App.tsx`, `Recos.tsx`, `Surprise.tsx`, `ArtistMap.tsx`) to playlist search by title, real track/artist/album names, artist-name search on map, and `pid % 100` sharding
- [x] Update `README.md` (architecture, schema, new Spotify MPD evaluation results)
- [x] **Milestone: full Spotify MPD site running on localhost with real track, artist, and playlist names**

### Phase 5 — AWS Deploy

- [ ] Bootstrap: create state bucket `reco-music-tfstate` (versioned, encrypted)
- [ ] `s3.tf`, `cloudfront.tf` (OAC, PriceClass_100), `budgets.tf`, `outputs.tf`
- [ ] `terraform init && terraform apply` from `infra/terraform/`
- [ ] `make deploy`: build frontend → sync to S3 → invalidate CloudFront
- [ ] Verify public URL, verify DuckDB-WASM range requests in DevTools
- [ ] **Milestone: public URL live on AWS**

### Phase 6 — CI/CD + Polish

- [ ] GitHub Actions: build + `aws s3 sync` + invalidate, using **OIDC** (no long-lived keys)
- [ ] `terraform` step in CI optional (guard behind manual approval)
- [ ] Prefect deployment for full pipeline (scheduled weekly)
- [ ] `README.md`: GIF of the site, architecture, quickstart, results table
- [ ] `make down` dry-run — confirm everything is destroyed, cost returns to $0
- [ ] **Milestone: portfolio-ready**

---

## 8. Terraform (key resources)

- **State:** S3 backend, versioned, encrypted, one-time manual bootstrap
- **Bucket:** `force_destroy = true` (allows clean `destroy`)
- **CloudFront:** OAC to S3, `PriceClass_100`, default cert, `redirect-to-https`
- **IAM:** role for GitHub Actions via OIDC (no access keys in repo)
- **Budgets:** $5/month alert emailed on 80% threshold

Deliberately **not** created: VPC, NAT, Lambda, API Gateway, RDS, ECS.

---

## 9. Frontend ↔ Data Contract

DuckDB-WASM reads parquet directly from CloudFront:

```ts
// fetch top-20 continuation recs (or surprise) for a playlist (pid)
const shard = String(pid % 100).padStart(3, "0");
await db.query(`
  SELECT
    pid, track_id, track_uri, track_name,
    artist_id, artist_name, album_name, duration_ms,
    score, rank
  FROM read_parquet(
    'https://<cf-domain>/data/recs/part-${shard}.parquet'
  )
  WHERE pid = ${pid}
  ORDER BY rank ASC
  LIMIT 20
`);
```

- `playlists_index.parquet` supports instant browser-side playlist search by title (`name`) and seed track preview (`seed_tracks`)
- Browser issues HTTP range requests → downloads only the relevant shard for `pid % 100`
- No backend, no cold start, no per-request cost
- Latency target: <200 ms end-to-end

---

## 10. Cost Model

| Scenario                    | Est. monthly cost |
| --------------------------- | ----------------- |
| First 12 months (free tier) | ~$0               |
| After free tier             | ~$1–3             |
| `make down`                 | $0 (immediate)    |

Hard ceiling: AWS Budgets alert at $5/month.

---

## 11. Risks & Mitigations

| Risk                                  | Mitigation                                                                          |
| ------------------------------------- | ----------------------------------------------------------------------------------- |
| 33 GB uncompressed MPD JSON / OOM     | Stream slices directly from zip/JSON into normalized Parquet; `local[4]`, 4 GB      |
| MPD download auth wall                | Support both `--source local` (manual/AIcrowd) and `--source kaggle` (`kaggle.json`) |
| Partial audio-feature coverage        | Artist UMAP uses Item2Vec (100% coverage); `05_surprise.py` falls back cleanly      |
| Popularity bias in recs               | Min-playlist filter on candidates; log-popularity debias                            |
| Data leakage in evaluation            | Chronological playlist holdout (`modified_at`) + first-half seed / second-half eval |
| CloudFront misconfig exposes bucket   | Enforce OAC; bucket policy denies public access                                     |
| Orphan resources after experiment     | `force_destroy` on bucket; `make down` in CI weekly                                 |
| DuckDB-WASM threads require COOP/COEP | Start single-threaded; add headers later if needed                                  |
| Free tier expiry surprise bill        | Budgets alert; `price_class_100`; no NAT/EMR/Lambda                                 |
| Terraform state corruption            | Versioned S3 backend + terraform state backups                                      |

---

## 12. Definition of Done

- [ ] `git clone && make pipeline && make up` produces a working public URL
- [ ] `make down` destroys all AWS resources; `make cost` shows $0
- [ ] README contains: architecture diagram, screenshot/GIF, eval table, quickstart
- [ ] Baseline metrics + novelty/serendipity metrics documented
- [ ] All three flagship features visible in UI: recs, surprise, artist map
- [ ] CI green on `main`; deploy workflow uses OIDC (no static AWS keys)
- [ ] `terraform plan` runs clean (no drift)

---

## 13. Stretch Goals (post-DoD)

- [ ] Scale prototype (MPD-50K/100K) to full MPD-1M (1,000 slices)
- [ ] "Bridge path" serendipity (multi-hop in artist similarity graph)
- [ ] Time slider on artist map (decade-of-career drift)
- [ ] Item2Vec vs ALS vs LightFM comparison table
- [ ] Optional small backend (FastAPI + DuckDB) if dynamic queries become needed
- [ ] Blog post / dev.to write-up with lessons learned