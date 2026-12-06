# RecoMusic

A portfolio-grade music recommendation system built on the **Spotify Million Playlist Dataset (MPD)**. Heavy compute runs locally; AWS serves only precomputed static artifacts.

> Status: **Phase 4.5 complete** (Spotify MPD 50-slice migration complete & verified on localhost with real track, artist, album, and playlist names; next: Phase 5 AWS Deploy) — see [Roadmap](#roadmap). The plan of record lives in [plan.md](./plan.md).

---

## Flagship features

1. **Recommend music** — personalized top-20 playlist continuation (Item2Vec baseline, ALS fallback)
2. **Serendipity** — "discover a distant track you'll probably like": high relevance *and* high novelty across unseen artists
3. **Artist proximity map** — 2D UMAP projection of artists from Item2Vec embeddings with artist-name search and top track titles

## Architecture

```text
┌──────────────────────────────────────────────────────────────────┐
│ PHASE 1 — COMPUTE (local, Docker Compose, $0)                    │
│                                                                  │
│   Spotify MPD slices (50K–1M playlists) + optional audio features  │
│         ↓                                                        │
│   Batch jobs (DuckDB + Gensim + UMAP / PySpark, local)           │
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

**Core architectural principle:** heavy compute runs **locally** (Docker, `local[*]`),
AWS is used **only to serve precomputed artifacts**. No backend servers, no Lambda,
no cold starts.

## Stack

| Layer          | Tool                      | Rationale                                |
|----------------|---------------------------|------------------------------------------|
| Batch compute  | PySpark (local)           | Core learning target; runs in 4 GB       |
| Orchestration  | Prefect 3                 | Pythonic, 1 container, free dashboard    |
| Containers     | Docker Compose            | One command to run everything            |
| Artifact store | S3 + Parquet              | DuckDB-WASM reads natively               |
| Browser SQL    | DuckDB-WASM               | HTTP range requests → no backend         |
| Frontend       | React + Vite + TypeScript | Modern, fast HMR                         |
| Charts         | Plotly.js                 | Great scatter; WebGL when needed         |
| IaC            | Terraform                 | Reproducible, destroyable infrastructure |
| CI/CD          | GitHub Actions (OIDC)     | No stored AWS keys                       |
| Automation     | Makefile (root)           | `up / down / deploy / pipeline / cost`   |

Explicitly rejected: Lambda, API Gateway, ECS/Fargate, EMR, Glue, NAT Gateway —
all either overkill or outside the free tier.

## Dataset

**Spotify Million Playlist Dataset (MPD)** (ACM RecSys Challenge 2018) with optional companion audio features (`ozefe/spotify_audio_features`).
Ships `pid` (playlist ID), `name` (playlist title), `modified_at`, `num_followers`, and ordered tracks with `track_uri`, `track_name`, `artist_uri`, `artist_name`, `album_uri`, `album_name`, and `duration_ms`.

Current local prototype runs on **50 MPD slices** (`50,000` playlists, `3,344,374` playlist-track entries, `461,880` unique tracks, `80,483` artists), keeping real track, artist, album, and playlist names across the entire pipeline and UI.
Migration path: prototype on `MPD_SLICES=50` → scale to `100` or all `1,000` slices (`1M` playlists) via `make download-mpd MPD_SLICES=1000`. See [docs/spotify-migration.md](./docs/spotify-migration.md).

## ML approach

- **Baseline recs** — Item2Vec (Word2Vec skip-gram over per-playlist track sequences,
  `dim=64`, `window=10`, `epochs=10`, `min_count=5`); ALS fallback. Evaluated on a
  zero-leakage chronological holdout split on `modified_at` (`R-Precision`,
  `precision@10`, `recall@10`, `NDCG@10`; first half seed → second half targets
  for playlists with $\ge 20$ tracks).
- **Artist map** — artist vector = playlist-count-weighted mean of its tracks'
  Item2Vec embeddings, reduced to 2D with UMAP (`n_neighbors=30`, `min_dist=0.1`,
  `metric=cosine`). Exports `artist_name` and `top_tracks` titles.
- **Serendipity** — `score = α·relevance + β·novelty + γ·diversity`, re-ranked
  from the top-150 Item2Vec candidates, preferring artists absent from the
  playlist's seed tracks (`is_new_artist`), combining Item2Vec centroid distance
  with log-popularity debiasing (or 9-dim audio features when `audio_features.parquet`
  is joined). Measured with `novelty@k`, `diversity@k`, `new_artist_rate@k`, and `serendipity@k`.

## Data contract (frontend ↔ DuckDB-WASM)

Recs and surprise recommendations are written partitioned by `pid % 100` so the
browser fetches a single shard per playlist, alongside `playlists_index.parquet`
for instant title search and seed track previews:

```ts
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

The browser issues HTTP range requests and downloads only the relevant shard —
no backend, no cold start, no per-request cost. Latency target: <200 ms.

## Quickstart

The root [`Makefile`](./Makefile) is the single entrypoint (`make help` lists
every target). Requires Docker + Docker Compose; the deploy targets additionally
need Node.js, Terraform, and AWS credentials.

```bash
make smoke        # build the image and verify PySpark + a local Spark session
make download-mpd # download Spotify MPD slices (MPD_SLICES=50) via host Kaggle CLI
make pipeline     # stream slices, train models, write artifacts (local, $0)
make frontend     # run local Vite dev server against local Parquet artifacts
make up           # terraform apply + build frontend + s3 sync + CloudFront invalidation
make cost         # AWS Cost Explorer snapshot for the last 30 days
make down         # terraform destroy (bucket included) + stop containers → back to $0
```

| Target         | What it does                                                         |
|----------------|----------------------------------------------------------------------|
| `build`        | Build the pipeline Docker image                                      |
| `smoke`        | Verify `pyspark` import and a `local[2]` Spark session in the image  |
| `download-mpd` | Download Spotify MPD slices on host via `./venv/bin/kaggle`          |
| `ingest`       | Stream MPD slices to normalized Parquet under `data/raw/spotify/`    |
| `pipeline`     | Start Prefect, run `pipeline/flows.py` (ingest → models → artifacts) |
| `logs`         | Tail logs of the local pipeline services                             |
| `stop`         | Stop local containers, keeping volumes and `data/`                   |
| `frontend`     | Start the local Vite dev server serving local Parquet artifacts      |
| `up`           | `terraform apply`, then `deploy`                                     |
| `deploy`       | Build the frontend, `aws s3 sync` to S3, invalidate CloudFront       |
| `invalidate`   | Invalidate the CloudFront cache for `/*`                             |
| `down`         | `terraform destroy` and stop containers                              |
| `cost`         | AWS Cost Explorer snapshot (last 30 days, monthly granularity)       |
| `clean`        | Remove build output and caches; never touches `data/`                |

Targets for phases that are not implemented yet fail fast with a message naming
the missing piece — `pipeline` checks for `pipeline/flows.py`, and `up` /
`deploy` / `down` check for `infra/terraform` plus the `frontend/` package.

## Local pipeline containers

`docker-compose.yml` defines two services built from `pipeline/Dockerfile`
(Python 3.11, PySpark 3.5, Prefect 3, UMAP, DuckDB):

| Service   | Purpose                                                             |
|-----------|---------------------------------------------------------------------|
| `prefect` | Prefect 3 server — orchestration API and dashboard on `:4200`       |
| `spark`   | Long-lived Spark driver (`local[4]`, 4 GB) — jobs are exec'd into it |

Both mount `./data` at `/data` (dataset + artifacts) and `./pipeline` at `/app`,
so code edits do not require a rebuild. Jobs read `RECOMUSIC_DATA_DIR`,
`RECOMUSIC_ARTIFACTS_DIR`, and `PREFECT_API_URL` from the environment. The
`spark` service waits for the Prefect health endpoint before starting.

## Repository layout

```text
RecoMusic/
├── Makefile
├── docker-compose.yml
├── plan.md
├── README.md
├── docs/
│   └── spotify-migration.md
├── data/                       # gitignored: raw dataset (raw/) + artifacts/
├── pipeline/
│   ├── Dockerfile
│   ├── .dockerignore
│   ├── requirements.txt        # pyspark, prefect, umap-learn, duckdb, boto3
│   ├── flows.py                # Prefect @flow orchestrating the jobs
│   └── jobs/
│       ├── download_mpd.py
│       ├── 01_ingest.py
│       ├── 02_item2vec.py
│       ├── 03_umap_artists.py
│       ├── 04_recs.py
│       └── 05_surprise.py
├── frontend/
│   ├── package.json
│   ├── vite.config.ts
│   └── src/
│       ├── lib/duckdb.ts
│       ├── components/{ArtistMap,Recos,Surprise}.tsx
│       └── App.tsx
├── infra/terraform/
│   ├── main.tf
│   ├── s3.tf
│   ├── cloudfront.tf
│   ├── iam.tf
│   ├── budgets.tf
│   └── outputs.tf
└── .github/workflows/deploy.yml
```

## Cost

| Scenario                    | Est. monthly cost |
|-----------------------------|-------------------|
| First 12 months (free tier) | ~$0               |
| After free tier             | ~$1–3             |
| `make down`                 | $0 (immediate)    |

Hard ceiling: AWS Budgets alert at $5/month. CloudFront uses `PriceClass_100`
and the stack deliberately contains no NAT, EMR, or Lambda.

## Results

Recorded on the **Spotify MPD (50 slices)** chronological holdout split (`42,500`
train playlists, `4,950` evaluation playlists with $\ge 20$ tracks; first half
used as seed context, second half held out as ground truth; vocab = `80,666` tracks).

| Model      | R-Precision | precision@10 | recall@10 | NDCG@10 |
|------------|-------------|--------------|-----------|---------|
| Item2Vec   | 0.01267     | 0.01448      | 0.01494   | 0.01491 |
| ALS        | _optional fallback_ | _—_ | _—_ | _—_ |

### Serendipity validation (Baseline Item2Vec vs Surprise, top-150 candidate pool, 1,990 eval playlists)

| Metric                      | Baseline @10 | Surprise @10 | Baseline @20 | Surprise @20 |
|-----------------------------|--------------|--------------|--------------|--------------|
| `novelty@k`                 | 0.36016      | 0.38176      | 0.36133      | 0.38140      |
| `diversity@k`               | 0.05891      | 0.06707      | 0.05968      | 0.06760      |
| `new_artist_rate@k`         | 0.83809      | 0.99990      | 0.84266      | 0.99970      |
| `predicted_serendipity@k`   | 0.34742      | 0.36716      | 0.34720      | 0.36538      |
| `serendipity@k` (hit × nov) | 0.00266      | 0.00186      | 0.00235      | 0.00192      |
| `unexpected_hit_rate@k`     | 0.00000      | 0.00161      | 0.00000      | 0.00156      |
| `precision@k`               | 0.01678      | 0.00528      | 0.01490      | 0.00558      |
| `recall@k`                  | 0.01753      | 0.00541      | 0.01753      | 0.00632      |
| `NDCG@k`                    | 0.01789      | 0.00540      | 0.01760      | 0.00601      |

## Roadmap

- [x] Repo, `plan.md`, `README.md` with architecture diagram
- [x] `docker-compose.yml` with `spark` and `prefect` services
- [x] `pipeline/Dockerfile` (Python 3.11 + PySpark 3.5 + Prefect 3)
- [x] Root `Makefile` stubs (`pipeline`, `deploy`, `up`, `down`, `cost`)
- [x] `pip install` everything; smoke test `pyspark` import
- [x] Yambda-50M end-to-end baseline (Ingest → Item2Vec → Artist UMAP → Serendipity → React localhost)
- [x] **Spotify MPD Migration (Phase 4.5)**: real playlist, track, artist, and album names end-to-end on localhost
- [ ] AWS deploy (S3 + CloudFront + OAC + budgets)
- [ ] CI/CD via GitHub Actions with OIDC

Full task breakdown: [plan.md](./plan.md).
