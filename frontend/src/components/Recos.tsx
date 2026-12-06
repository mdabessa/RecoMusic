import { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  ArrowRight,
  Check,
  Clock,
  Copy,
  Database,
  Disc3,
  ListMusic,
  MapPin,
  RefreshCw,
  Rows3,
  Search,
  Shuffle,
  Sparkles,
  X,
} from 'lucide-react';
import { computeShard, fetchRecs } from '../lib/duckdb';
import type { QueryResult, RecRow, RecosProps } from '../types';
import './Recos.css';

function safeComputeShard(pid: number): string {
  try {
    return computeShard(pid);
  } catch {
    return '---';
  }
}

function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '—';
  const totalSec = Math.round(ms / 1000);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${mins}:${String(secs).padStart(2, '0')}`;
}

function getRankClass(rank: number): string {
  if (rank === 1) return 'recos-rank-badge recos-rank-1';
  if (rank === 2) return 'recos-rank-badge recos-rank-2';
  if (rank === 3) return 'recos-rank-badge recos-rank-3';
  return 'recos-rank-badge';
}

export function Recos({
  pid,
  playlist,
  metrics,
  onPickRandomPlaylist,
  onJumpToSurprise,
  onLocateArtist,
}: RecosProps) {
  const [result, setResult] = useState<QueryResult<RecRow> | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [retryNonce, setRetryNonce] = useState<number>(0);
  const [trackFilter, setTrackFilter] = useState<string>('');
  const [copiedTrackId, setCopiedTrackId] = useState<number | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);

    fetchRecs(pid)
      .then((res) => {
        if (cancelled) return;
        setResult(res);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        const message = err instanceof Error ? err.message : 'Failed to query baseline recommendations.';
        setError(message);
        setResult(null);
        setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [pid, retryNonce]);

  useEffect(() => {
    setCopiedTrackId(null);
  }, [pid]);

  const rows = result?.rows ?? [];
  const activeShard = result?.shard ?? safeComputeShard(pid);
  const shardPath = `recs/part-${activeShard}.parquet`;

  const maxScore = useMemo(() => {
    if (rows.length === 0) return 0;
    return rows.reduce((best, r) => (r.score > best ? r.score : best), rows[0].score);
  }, [rows]);

  const filteredRows = useMemo(() => {
    const query = trackFilter.trim().toLowerCase();
    if (!query) return rows;
    return rows.filter(
      (row) =>
        row.track_name.toLowerCase().includes(query) ||
        row.artist_name.toLowerCase().includes(query) ||
        row.album_name.toLowerCase().includes(query) ||
        String(row.track_id).includes(query),
    );
  }, [rows, trackFilter]);

  const hyperparams = metrics?.item2vecMetrics.hyperparams;
  const evalMetrics = metrics?.item2vecMetrics.metrics;
  const vocabSize = metrics?.item2vecMetrics.vocab_size;
  const totalPlaylists = metrics?.recsManifest.n_playlists;
  const playlistLabel = playlist ? `"${playlist.name}"` : `Playlist #${pid}`;

  const handleCopyTrack = async (row: RecRow) => {
    try {
      await navigator.clipboard.writeText(`${row.track_name} — ${row.artist_name} (${row.track_uri})`);
      setCopiedTrackId(row.track_id);
      window.setTimeout(() => {
        setCopiedTrackId((current) => (current === row.track_id ? null : current));
      }, 1600);
    } catch {
      // Clipboard may be unavailable in non-secure contexts
    }
  };

  return (
    <section className="card card-accent recos-panel" aria-label="Playlist Continuation Recommendations">
      <div className="recos-header">
        <div className="recos-title-block">
          <div className="recos-title-row">
            <span className="recos-icon-wrap" aria-hidden="true">
              <Disc3 size={18} />
            </span>
            <h2 className="recos-title">Playlist Continuation Recommendations</h2>
            <span className="badge badge-primary">Item2Vec · Top 20</span>
          </div>
          <p className="recos-subtitle">
            Word2Vec skip-gram track embeddings (
            <span className="font-mono">
              dim={hyperparams?.dim ?? 64}, window={hyperparams?.window ?? 10}, epochs={hyperparams?.epochs ?? 10}
            </span>
            ) scored by cosine similarity against <strong className="text-primary">{playlistLabel}</strong>.
          </p>
        </div>

        <div className="recos-header-actions">
          <button type="button" className="btn btn-surprise" onClick={onJumpToSurprise}>
            <Sparkles size={15} />
            <span>Explore Serendipity</span>
            <ArrowRight size={15} />
          </button>
        </div>
      </div>

      {/* Live DuckDB Telemetry Strip */}
      <div className="recos-telemetry-strip" aria-label="DuckDB query telemetry">
        <span className="telemetry-pill">
          <ListMusic size={13} className="text-accent" />
          <span>PID #{pid}</span>
        </span>
        <span className="telemetry-pill" title={result?.sourceUrl}>
          <Database size={13} className="text-accent" />
          <span>{shardPath}</span>
        </span>
        <span className="telemetry-pill">
          <Clock size={13} className="text-success" />
          <span>{loading ? 'querying…' : result ? `${result.elapsedMs.toFixed(2)} ms` : '— ms'}</span>
        </span>
        <span className="telemetry-pill">
          <Rows3 size={13} className="text-secondary" />
          <span>{loading ? 'loading rows' : `${rows.length} ${rows.length === 1 ? 'track' : 'tracks'}`}</span>
        </span>
      </div>

      {/* Item2Vec Evaluation Summary Strip */}
      <div className="recos-eval-grid" aria-label="Item2Vec offline evaluation metrics">
        <div className="recos-eval-tile">
          <span className="recos-eval-label">R-Precision</span>
          <span className="recos-eval-value font-mono">
            {evalMetrics ? evalMetrics.r_precision.toFixed(5) : '—'}
          </span>
          <span className="recos-eval-hint">Held-out continuation recovery</span>
        </div>
        <div className="recos-eval-tile">
          <span className="recos-eval-label">Precision@10</span>
          <span className="recos-eval-value font-mono">
            {evalMetrics ? evalMetrics.p10.toFixed(5) : '—'}
          </span>
          <span className="recos-eval-hint">Top-10 continuation hit precision</span>
        </div>
        <div className="recos-eval-tile">
          <span className="recos-eval-label">Recall@10</span>
          <span className="recos-eval-value font-mono">
            {evalMetrics ? evalMetrics.r10.toFixed(5) : '—'}
          </span>
          <span className="recos-eval-hint">Held-out track coverage</span>
        </div>
        <div className="recos-eval-tile">
          <span className="recos-eval-label">NDCG@10</span>
          <span className="recos-eval-value font-mono">
            {evalMetrics ? evalMetrics.ndcg10.toFixed(5) : '—'}
          </span>
          <span className="recos-eval-hint">Rank-discounted relevance</span>
        </div>
        <div className="recos-eval-tile">
          <span className="recos-eval-label">Vocab · Eval</span>
          <span className="recos-eval-value font-mono">
            {vocabSize !== undefined ? vocabSize.toLocaleString('en-US') : '—'}
          </span>
          <span className="recos-eval-hint">
            {evalMetrics ? `${evalMetrics.eval_playlists.toLocaleString()} eval playlists` : 'Embedded tracks'}
            {totalPlaylists ? ` · ${totalPlaylists.toLocaleString()} served` : ''}
          </span>
        </div>
      </div>

      {/* Loading State */}
      {loading && (
        <div className="table-wrap" aria-busy="true" aria-label="Loading recommendations">
          <table className="data-table">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Track / Album</th>
                <th>Artist</th>
                <th className="hide-sm">Length</th>
                <th>Similarity</th>
                <th className="hide-sm">Actions</th>
              </tr>
            </thead>
            <tbody>
              {Array.from({ length: 10 }, (_, idx) => (
                <tr key={idx}>
                  <td>
                    <div className="skeleton" style={{ width: '2.5rem', height: '1.35rem' }} />
                  </td>
                  <td>
                    <div className="skeleton" style={{ width: '13rem', height: '1.1rem' }} />
                  </td>
                  <td>
                    <div className="skeleton" style={{ width: '8rem', height: '1rem' }} />
                  </td>
                  <td className="hide-sm">
                    <div className="skeleton" style={{ width: '2.7rem', height: '1rem' }} />
                  </td>
                  <td>
                    <div className="skeleton" style={{ width: '9rem', height: '0.6rem' }} />
                  </td>
                  <td className="hide-sm">
                    <div className="skeleton" style={{ width: '5rem', height: '1.5rem' }} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Error State */}
      {!loading && error && (
        <div className="recos-state-box recos-state-error" role="alert">
          <span className="recos-state-icon text-error">
            <AlertCircle size={20} />
          </span>
          <h3 className="recos-state-title">Unable to query DuckDB-WASM shard</h3>
          <p className="recos-state-desc font-mono">{error}</p>
          <div className="flex flex-wrap gap-sm">
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => setRetryNonce((n) => n + 1)}
            >
              <RefreshCw size={15} />
              <span>Retry Query</span>
            </button>
            <button type="button" className="btn" onClick={onPickRandomPlaylist}>
              <Shuffle size={15} />
              <span>Pick Random Playlist</span>
            </button>
          </div>
        </div>
      )}

      {/* Empty State */}
      {!loading && !error && rows.length === 0 && (
        <div className="recos-state-box">
          <span className="recos-state-icon text-accent">
            <ListMusic size={20} />
          </span>
          <h3 className="recos-state-title">
            No precomputed continuation tracks for Playlist #{pid}
          </h3>
          <p className="recos-state-desc">
            Shard <span className="font-mono">{shardPath}</span> (derived via{' '}
            <span className="font-mono">pid % 100</span>) returned <span className="font-mono">0</span> rows.
            Try picking another playlist from the search bar or random sampler.
          </p>
          <button type="button" className="btn btn-primary" onClick={onPickRandomPlaylist}>
            <Shuffle size={15} />
            <span>Pick Random Playlist</span>
          </button>
        </div>
      )}

      {/* Ranked Top-20 Table */}
      {!loading && !error && rows.length > 0 && (
        <>
          <div className="recos-toolbar">
            <div className="recos-search-wrap">
              <Search size={14} className="recos-search-icon" />
              <input
                type="text"
                className="input recos-search-input"
                placeholder="Filter by track, artist, or album..."
                aria-label="Filter recommendations by track, artist, or album"
                value={trackFilter}
                onChange={(e) => setTrackFilter(e.target.value)}
              />
              {trackFilter && (
                <button
                  type="button"
                  className="recos-search-clear"
                  aria-label="Clear filter"
                  onClick={() => setTrackFilter('')}
                >
                  <X size={14} />
                </button>
              )}
            </div>
            <div className="flex items-center gap-sm">
              <span className="badge badge-info">
                Showing {filteredRows.length} of {rows.length} tracks
              </span>
              {maxScore > 0 && (
                <span className="badge">
                  Peak cosine: <span className="font-mono">{maxScore.toFixed(4)}</span>
                </span>
              )}
            </div>
          </div>

          {filteredRows.length === 0 ? (
            <div className="recos-state-box">
              <p className="recos-state-desc">
                No tracks in <strong className="text-primary">{playlistLabel}</strong>&apos;s top-20 match{' '}
                <span className="font-mono">&quot;{trackFilter}&quot;</span>.
              </p>
              <button type="button" className="btn" onClick={() => setTrackFilter('')}>
                Clear Filter
              </button>
            </div>
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Rank</th>
                    <th>Track &amp; Album</th>
                    <th>Artist</th>
                    <th className="hide-sm">Duration</th>
                    <th>Cosine Score</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredRows.map((row) => {
                    const relativePct =
                      maxScore > 0 ? Math.max(0, Math.min(100, (row.score / maxScore) * 100)) : 0;
                    const isCopied = copiedTrackId === row.track_id;

                    return (
                      <tr key={`${row.rank}-${row.track_id}`}>
                        <td>
                          <span className={getRankClass(row.rank)}>#{row.rank}</span>
                        </td>
                        <td>
                          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.15rem' }}>
                            <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                              {row.track_name}
                            </span>
                            <span className="text-muted" style={{ fontSize: '0.76rem' }}>
                              {row.album_name}
                            </span>
                          </div>
                        </td>
                        <td>
                          <span style={{ color: '#ddd6fe', fontWeight: 500 }}>
                            {row.artist_name}
                          </span>
                        </td>
                        <td className="font-mono text-secondary hide-sm">
                          {formatDuration(row.duration_ms)}
                        </td>
                        <td>
                          <div className="recos-score-cell">
                            <span className="font-mono" style={{ minWidth: '3.4rem' }}>
                              {row.score.toFixed(4)}
                            </span>
                            <div
                              className="meter-track recos-score-meter"
                              title={`${relativePct.toFixed(1)}% of top recommendation score`}
                            >
                              <div
                                className="meter-fill-primary"
                                style={{ width: `${relativePct.toFixed(1)}%` }}
                              />
                            </div>
                          </div>
                        </td>
                        <td>
                          <div className="flex items-center gap-xs">
                            <button
                              type="button"
                              className="btn btn-ghost recos-copy-btn"
                              onClick={() => onLocateArtist(row.artist_id)}
                              title={`Locate ${row.artist_name} on Artist Map`}
                            >
                              <MapPin size={13} className="text-coral" />
                              <span className="hide-sm">Map</span>
                            </button>
                            <button
                              type="button"
                              className="btn btn-ghost recos-copy-btn"
                              onClick={() => void handleCopyTrack(row)}
                              aria-label={`Copy ${row.track_name}`}
                            >
                              {isCopied ? (
                                <>
                                  <Check size={13} className="text-success" />
                                  <span className="text-success hide-sm">Copied</span>
                                </>
                              ) : (
                                <>
                                  <Copy size={13} />
                                  <span className="hide-sm">Copy</span>
                                </>
                              )}
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </section>
  );
}
