import * as duckdb from '@duckdb/duckdb-wasm';
import duckdbWasmMvp from '@duckdb/duckdb-wasm/dist/duckdb-mvp.wasm?url';
import duckdbWorkerMvp from '@duckdb/duckdb-wasm/dist/duckdb-browser-mvp.worker.js?url';
import duckdbWasmEh from '@duckdb/duckdb-wasm/dist/duckdb-eh.wasm?url';
import duckdbWorkerEh from '@duckdb/duckdb-wasm/dist/duckdb-browser-eh.worker.js?url';
import type {
  ArtistPoint,
  ArtistUmapManifest,
  Item2VecMetrics,
  MetricsBundle,
  PlaylistSummary,
  QueryResult,
  RecRow,
  RecsManifest,
  SurpriseManifest,
  SurpriseMetrics,
  SurpriseRow,
} from '../types';

const MANUAL_BUNDLES: duckdb.DuckDBBundles = {
  mvp: {
    mainModule: duckdbWasmMvp,
    mainWorker: duckdbWorkerMvp,
  },
  eh: {
    mainModule: duckdbWasmEh,
    mainWorker: duckdbWorkerEh,
  },
};

let dbInstance: duckdb.AsyncDuckDB | null = null;
let initPromise: Promise<duckdb.AsyncDuckDB> | null = null;

function getDataBaseUrl(): string {
  const configured = import.meta.env.VITE_DATA_BASE_URL?.trim();
  if (configured) {
    const trimmed = configured.replace(/\/+$/, '');
    if (/^https?:\/\//i.test(trimmed)) {
      return trimmed;
    }
    return new URL(trimmed.startsWith('/') ? trimmed : `/${trimmed}`, window.location.origin)
      .toString()
      .replace(/\/+$/, '');
  }
  return new URL('/data', window.location.origin).toString().replace(/\/+$/, '');
}

function assertValidPid(pid: number): number {
  if (!Number.isSafeInteger(pid) || pid < 0) {
    throw new RangeError(`Invalid pid "${String(pid)}": expected a non-negative safe integer.`);
  }
  return pid;
}

function assertPositiveLimit(limit: number, label = 'limit'): number {
  if (!Number.isSafeInteger(limit) || limit <= 0) {
    throw new RangeError(`Invalid ${label} "${String(limit)}": expected a positive safe integer.`);
  }
  return limit;
}

function escapeSqlString(value: string): string {
  return value.replace(/'/g, "''");
}

function escapeSqlLike(value: string): string {
  return value
    .replace(/\\/g, '\\\\')
    .replace(/%/g, '\\%')
    .replace(/_/g, '\\_')
    .replace(/'/g, "''");
}

function toStringArray(value: unknown): string[] {
  if (value == null) {
    return [];
  }
  if (Array.isArray(value)) {
    return value.map((v) => String(v));
  }
  if (
    typeof value === 'object' &&
    'toArray' in value &&
    typeof (value as { toArray: () => unknown }).toArray === 'function'
  ) {
    const arr = (value as { toArray: () => unknown }).toArray();
    return Array.from(arr as ArrayLike<unknown>, (v) => String(v));
  }
  if (typeof value === 'object' && Symbol.iterator in value) {
    return Array.from(value as Iterable<unknown>, (v) => String(v));
  }
  return [];
}

function mapPlaylistRow(row: Record<string, unknown>): PlaylistSummary {
  return {
    pid: Number(row.pid),
    name: String(row.name ?? ''),
    num_tracks: Number(row.num_tracks),
    num_artists: Number(row.num_artists),
    num_followers: Number(row.num_followers),
    seed_tracks: toStringArray(row.seed_tracks),
  };
}

function mapArtistRow(row: Record<string, unknown>): ArtistPoint {
  return {
    artist_id: Number(row.artist_id),
    artist_uri: String(row.artist_uri ?? ''),
    artist_name: String(row.artist_name ?? ''),
    x: Number(row.x),
    y: Number(row.y),
    playlist_count: Number(row.playlist_count),
    track_count: Number(row.track_count),
    top_tracks: toStringArray(row.top_tracks),
  };
}

async function getDb(): Promise<duckdb.AsyncDuckDB> {
  if (dbInstance) {
    return dbInstance;
  }
  if (initPromise) {
    return initPromise;
  }

  initPromise = (async () => {
    let worker: Worker | null = null;
    try {
      const bundle = await duckdb.selectBundle(MANUAL_BUNDLES);
      if (!bundle.mainWorker) {
        throw new Error('DuckDB-WASM bundle did not provide a mainWorker URL.');
      }
      worker = new Worker(bundle.mainWorker);
      const logger = new duckdb.ConsoleLogger(duckdb.LogLevel.WARNING);
      const db = new duckdb.AsyncDuckDB(logger, worker);
      await db.instantiate(bundle.mainModule, bundle.pthreadWorker);
      dbInstance = db;
      return db;
    } catch (err) {
      worker?.terminate();
      initPromise = null;
      throw err;
    }
  })();

  return initPromise;
}

async function runQuery<T>(
  sql: string,
  mapRow: (row: Record<string, unknown>) => T,
): Promise<{ rows: T[]; elapsedMs: number }> {
  const db = await getDb();
  const startedAt = performance.now();
  const conn = await db.connect();
  try {
    const table = await conn.query(sql);
    const rawRows = table.toArray() as Array<{ toJSON?: () => Record<string, unknown> } & Record<string, unknown>>;
    const rows = rawRows.map((raw) => {
      const obj = typeof raw.toJSON === 'function' ? raw.toJSON() : raw;
      return mapRow(obj);
    });
    const elapsedMs = Math.round((performance.now() - startedAt) * 100) / 100;
    return { rows, elapsedMs };
  } finally {
    await conn.close();
  }
}

export function computeShard(pid: number): string {
  const validPid = assertValidPid(pid);
  return String(validPid % 100).padStart(3, '0');
}

export async function initDuckDB(): Promise<void> {
  await getDb();
}

export async function fetchSamplePlaylists(limit = 16): Promise<PlaylistSummary[]> {
  const validLimit = assertPositiveLimit(limit, 'limit');
  const sourceUrl = `${getDataBaseUrl()}/playlists_index.parquet`;
  const sql = `
    SELECT pid, name, num_tracks, num_artists, num_followers, seed_tracks
    FROM read_parquet('${escapeSqlString(sourceUrl)}')
    ORDER BY num_followers DESC, num_tracks DESC, pid ASC
    LIMIT ${validLimit}
  `;
  const { rows } = await runQuery(sql, mapPlaylistRow);
  return rows;
}

export async function searchPlaylists(query: string, limit = 15): Promise<PlaylistSummary[]> {
  const validLimit = assertPositiveLimit(limit, 'limit');
  const trimmed = query.trim();
  if (!trimmed) {
    return fetchSamplePlaylists(validLimit);
  }
  const sourceUrl = `${getDataBaseUrl()}/playlists_index.parquet`;
  const escapedLike = escapeSqlLike(trimmed);
  const numericMatch = /^\d+$/.test(trimmed) ? Number(trimmed) : null;
  const pidClause =
    numericMatch !== null && Number.isSafeInteger(numericMatch)
      ? `OR pid = ${numericMatch}`
      : '';

  const sql = `
    SELECT pid, name, num_tracks, num_artists, num_followers, seed_tracks
    FROM read_parquet('${escapeSqlString(sourceUrl)}')
    WHERE name ILIKE '%${escapedLike}%' ESCAPE '\\' ${pidClause}
    ORDER BY num_followers DESC, num_tracks DESC, pid ASC
    LIMIT ${validLimit}
  `;
  const { rows } = await runQuery(sql, mapPlaylistRow);
  return rows;
}

export async function fetchPlaylistById(pid: number): Promise<PlaylistSummary | null> {
  const validPid = assertValidPid(pid);
  const sourceUrl = `${getDataBaseUrl()}/playlists_index.parquet`;
  const sql = `
    SELECT pid, name, num_tracks, num_artists, num_followers, seed_tracks
    FROM read_parquet('${escapeSqlString(sourceUrl)}')
    WHERE pid = ${validPid}
    LIMIT 1
  `;
  const { rows } = await runQuery(sql, mapPlaylistRow);
  return rows[0] ?? null;
}

export async function fetchRandomPlaylist(excludePid?: number): Promise<PlaylistSummary | null> {
  const sourceUrl = `${getDataBaseUrl()}/playlists_index.parquet`;
  const excludeClause =
    excludePid !== undefined && Number.isSafeInteger(excludePid) && excludePid >= 0
      ? `WHERE pid != ${excludePid}`
      : '';
  const sql = `
    SELECT pid, name, num_tracks, num_artists, num_followers, seed_tracks
    FROM read_parquet('${escapeSqlString(sourceUrl)}')
    ${excludeClause}
    ORDER BY random()
    LIMIT 1
  `;
  const { rows } = await runQuery(sql, mapPlaylistRow);
  return rows[0] ?? null;
}

export async function fetchRecs(pid: number): Promise<QueryResult<RecRow>> {
  const validPid = assertValidPid(pid);
  const shard = computeShard(validPid);
  const sourceUrl = `${getDataBaseUrl()}/recs/part-${shard}.parquet`;
  const sql = `
    SELECT
      pid,
      track_id,
      track_uri,
      track_name,
      artist_id,
      artist_name,
      album_name,
      duration_ms,
      score,
      rank
    FROM read_parquet('${escapeSqlString(sourceUrl)}')
    WHERE pid = ${validPid}
    ORDER BY rank ASC
    LIMIT 20
  `;
  const { rows, elapsedMs } = await runQuery<RecRow>(sql, (row) => ({
    pid: Number(row.pid),
    track_id: Number(row.track_id),
    track_uri: String(row.track_uri ?? ''),
    track_name: String(row.track_name ?? ''),
    artist_id: Number(row.artist_id),
    artist_name: String(row.artist_name ?? ''),
    album_name: String(row.album_name ?? ''),
    duration_ms: Number(row.duration_ms),
    score: Number(row.score),
    rank: Number(row.rank),
  }));
  return { rows, elapsedMs, sourceUrl, shard };
}

export async function fetchSurprise(pid: number): Promise<QueryResult<SurpriseRow>> {
  const validPid = assertValidPid(pid);
  const shard = computeShard(validPid);
  const sourceUrl = `${getDataBaseUrl()}/surprise/part-${shard}.parquet`;
  const sql = `
    SELECT
      pid,
      track_id,
      track_uri,
      track_name,
      artist_id,
      artist_name,
      album_name,
      duration_ms,
      score,
      relevance,
      novelty,
      diversity,
      rank,
      is_new_artist,
      is_novel,
      is_relevant,
      is_serendipitous
    FROM read_parquet('${escapeSqlString(sourceUrl)}')
    WHERE pid = ${validPid}
    ORDER BY rank ASC
    LIMIT 20
  `;
  const { rows, elapsedMs } = await runQuery<SurpriseRow>(sql, (row) => ({
    pid: Number(row.pid),
    track_id: Number(row.track_id),
    track_uri: String(row.track_uri ?? ''),
    track_name: String(row.track_name ?? ''),
    artist_id: Number(row.artist_id),
    artist_name: String(row.artist_name ?? ''),
    album_name: String(row.album_name ?? ''),
    duration_ms: Number(row.duration_ms),
    score: Number(row.score),
    relevance: Number(row.relevance),
    novelty: Number(row.novelty),
    diversity: Number(row.diversity),
    rank: Number(row.rank),
    is_new_artist: Boolean(row.is_new_artist),
    is_novel: Boolean(row.is_novel),
    is_relevant: Boolean(row.is_relevant),
    is_serendipitous: Boolean(row.is_serendipitous),
  }));
  return { rows, elapsedMs, sourceUrl, shard };
}

export async function fetchArtistMap(limit?: number): Promise<QueryResult<ArtistPoint>> {
  const sourceUrl = `${getDataBaseUrl()}/artist_umap.parquet`;
  let limitClause = '';
  if (limit !== undefined) {
    const validLimit = assertPositiveLimit(limit, 'limit');
    limitClause = `ORDER BY playlist_count DESC LIMIT ${validLimit}`;
  }
  const sql = `
    SELECT artist_id, artist_uri, artist_name, x, y, playlist_count, track_count, top_tracks
    FROM read_parquet('${escapeSqlString(sourceUrl)}')
    ${limitClause}
  `;
  const { rows, elapsedMs } = await runQuery<ArtistPoint>(sql, mapArtistRow);
  return { rows, elapsedMs, sourceUrl };
}

export async function fetchArtistsByIds(artistIds: number[]): Promise<ArtistPoint[]> {
  const uniqueIds = Array.from(
    new Set(artistIds.filter((id) => Number.isSafeInteger(id) && id >= 0)),
  );
  if (uniqueIds.length === 0) {
    return [];
  }

  const sourceUrl = `${getDataBaseUrl()}/artist_umap.parquet`;
  const sql = `
    SELECT artist_id, artist_uri, artist_name, x, y, playlist_count, track_count, top_tracks
    FROM read_parquet('${escapeSqlString(sourceUrl)}')
    WHERE artist_id IN (${uniqueIds.join(', ')})
  `;
  const { rows } = await runQuery<ArtistPoint>(sql, mapArtistRow);
  return rows;
}

export async function searchArtistsByName(query: string, limit = 10): Promise<ArtistPoint[]> {
  const validLimit = assertPositiveLimit(limit, 'limit');
  const trimmed = query.trim();
  if (!trimmed) {
    return [];
  }
  const sourceUrl = `${getDataBaseUrl()}/artist_umap.parquet`;
  const escapedLike = escapeSqlLike(trimmed);
  const numericMatch = /^\d+$/.test(trimmed) ? Number(trimmed) : null;
  const idClause =
    numericMatch !== null && Number.isSafeInteger(numericMatch)
      ? `OR artist_id = ${numericMatch}`
      : '';

  const sql = `
    SELECT artist_id, artist_uri, artist_name, x, y, playlist_count, track_count, top_tracks
    FROM read_parquet('${escapeSqlString(sourceUrl)}')
    WHERE artist_name ILIKE '%${escapedLike}%' ESCAPE '\\' ${idClause}
    ORDER BY playlist_count DESC, artist_id ASC
    LIMIT ${validLimit}
  `;
  const { rows } = await runQuery<ArtistPoint>(sql, mapArtistRow);
  return rows;
}

async function fetchJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch ${url}: ${response.status} ${response.statusText}`);
  }
  return (await response.json()) as T;
}

export async function fetchMetrics(): Promise<MetricsBundle> {
  const baseUrl = getDataBaseUrl();
  const [
    artistUmapManifest,
    recsManifest,
    surpriseManifest,
    item2vecMetrics,
    surpriseMetrics,
  ] = await Promise.all([
    fetchJson<ArtistUmapManifest>(`${baseUrl}/artist_umap_manifest.json`),
    fetchJson<RecsManifest>(`${baseUrl}/recs_manifest.json`),
    fetchJson<SurpriseManifest>(`${baseUrl}/surprise_manifest.json`),
    fetchJson<Item2VecMetrics>(`${baseUrl}/item2vec_metrics.json`),
    fetchJson<SurpriseMetrics>(`${baseUrl}/surprise_metrics.json`),
  ]);

  return {
    artistUmapManifest,
    recsManifest,
    surpriseManifest,
    item2vecMetrics,
    surpriseMetrics,
  };
}
