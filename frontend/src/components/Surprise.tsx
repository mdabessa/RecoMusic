import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  Clock,
  Compass,
  Database,
  Disc,
  Flame,
  MapPin,
  RefreshCw,
  Shuffle,
  Sparkles,
  TrendingUp,
} from 'lucide-react';
import { computeShard, fetchSurprise } from '../lib/duckdb';
import type { QueryResult, SurpriseProps, SurpriseRow } from '../types';
import './Surprise.css';

type FilterMode = 'all' | 'serendipitous' | 'new_artist';
type SortMode = 'rank' | 'novelty' | 'relevance';

function clampPct(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value)) * 100;
}

function safeComputeShard(pid: number): string | null {
  try {
    return computeShard(pid);
  } catch {
    return null;
  }
}

function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '—';
  const totalSec = Math.round(ms / 1000);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${mins}:${String(secs).padStart(2, '0')}`;
}

function formatMetric(value: number | undefined, decimals = 4): string {
  if (value === undefined || !Number.isFinite(value)) return '—';
  return value.toFixed(decimals);
}

function formatPercent(value: number | undefined): string {
  if (value === undefined || !Number.isFinite(value)) return '—';
  const pct = value * 100;
  return pct >= 99 ? `${pct.toFixed(2)}%` : `${pct.toFixed(1)}%`;
}

function formatLift(baseline: number | undefined, surprise: number | undefined, isRate = false): string | null {
  if (
    baseline === undefined ||
    surprise === undefined ||
    !Number.isFinite(baseline) ||
    !Number.isFinite(surprise)
  ) {
    return null;
  }
  if (isRate) {
    const pts = (surprise - baseline) * 100;
    const sign = pts >= 0 ? '+' : '';
    return `${sign}${pts.toFixed(1)} pts`;
  }
  if (baseline === 0) return null;
  const rel = ((surprise - baseline) / Math.abs(baseline)) * 100;
  const sign = rel >= 0 ? '+' : '';
  return `${sign}${rel.toFixed(1)}%`;
}

export function Surprise({
  pid,
  playlist,
  metrics,
  onPickRandomPlaylist,
  onLocateArtist,
  onLocateAllArtists,
}: SurpriseProps) {
  const [result, setResult] = useState<QueryResult<SurpriseRow> | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [filterMode, setFilterMode] = useState<FilterMode>('all');
  const [sortMode, setSortMode] = useState<SortMode>('rank');
  const [revealTick, setRevealTick] = useState<number>(0);
  const [justRevealed, setJustRevealed] = useState<boolean>(false);

  const requestIdRef = useRef<number>(0);

  const loadSurprise = useCallback(
    async (targetPid: number, triggerReveal: boolean) => {
      const reqId = ++requestIdRef.current;
      setLoading(true);
      setError(null);

      try {
        const res = await fetchSurprise(targetPid);
        if (requestIdRef.current !== reqId) return;
        setResult(res);
        setLoading(false);
        if (triggerReveal) {
          setRevealTick((prev) => prev + 1);
          setJustRevealed(true);
        }
      } catch (err) {
        if (requestIdRef.current !== reqId) return;
        setResult(null);
        setLoading(false);
        setJustRevealed(false);
        setError(err instanceof Error ? err.message : 'Failed to query serendipity tracks.');
      }
    },
    [],
  );

  useEffect(() => {
    setJustRevealed(false);
    void loadSurprise(pid, false);
  }, [pid, loadSurprise]);

  const rows = result?.rows ?? [];
  const activeShard = result?.shard ?? safeComputeShard(pid) ?? '---';
  const playlistLabel = playlist ? `"${playlist.name}"` : `Playlist #${pid}`;

  const weights = metrics?.surpriseManifest?.weights ??
    metrics?.surpriseMetrics?.weights ?? {
      alpha: 0.5,
      beta: 0.3,
      gamma: 0.2,
    };

  const counts = useMemo(() => {
    let serendipitous = 0;
    let newArtist = 0;
    for (const row of rows) {
      if (row.is_serendipitous) serendipitous += 1;
      if (row.is_new_artist) newArtist += 1;
    }
    return {
      all: rows.length,
      serendipitous,
      newArtist,
    };
  }, [rows]);

  const uniqueArtistIds = useMemo(
    () => Array.from(new Set(rows.map((r) => r.artist_id))),
    [rows],
  );

  const topSerendipitousIds = useMemo(() => {
    const ids = new Set<number>();
    for (const row of rows) {
      if (row.is_serendipitous) {
        ids.add(row.track_id);
        if (ids.size >= 3) break;
      }
    }
    return ids;
  }, [rows]);

  const visibleRows = useMemo(() => {
    const filtered = rows.filter((row) => {
      if (filterMode === 'serendipitous') return row.is_serendipitous;
      if (filterMode === 'new_artist') return row.is_new_artist;
      return true;
    });

    const sorted = [...filtered];
    if (sortMode === 'novelty') {
      sorted.sort((a, b) => b.novelty - a.novelty || a.rank - b.rank);
    } else if (sortMode === 'relevance') {
      sorted.sort((a, b) => b.relevance - a.relevance || a.rank - b.rank);
    } else {
      sorted.sort((a, b) => a.rank - b.rank);
    }
    return sorted;
  }, [rows, filterMode, sortMode]);

  const handleBreakBubble = () => {
    void loadSurprise(pid, true);
  };

  const val10 = metrics?.surpriseMetrics?.validation?.at_10;
  const candidatePool =
    metrics?.surpriseManifest?.candidate_pool ?? metrics?.surpriseMetrics?.candidate_pool ?? 150;

  return (
    <section className="surprise-root" aria-label="Out-of-Bubble Serendipity Discovery">
      {/* Hero / Discovery Controls */}
      <div className="card surprise-hero">
        <div className="surprise-hero-top">
          <div>
            <div className="surprise-title-row">
              <span className="surprise-icon-wrap" aria-hidden="true">
                <Compass size={20} />
              </span>
              <div>
                <h2 className="surprise-heading">
                  Out-of-Bubble Serendipity ·{' '}
                  <span className="text-surprise">{playlistLabel}</span>
                </h2>
                <p className="surprise-subtitle">
                  Re-ranked from top-{candidatePool} Item2Vec candidates to surface unseen-artist tracks
                  balancing relevance with novelty and intra-playlist diversity.
                </p>
              </div>
            </div>
          </div>

          <div className="surprise-actions">
            <button
              type="button"
              className="btn btn-surprise surprise-cta-main"
              onClick={handleBreakBubble}
              disabled={loading}
            >
              {loading ? (
                <RefreshCw size={16} className="surprise-spin" />
              ) : (
                <Sparkles size={16} />
              )}
              Take me out of my bubble
            </button>

            <button type="button" className="btn" onClick={onPickRandomPlaylist}>
              <Shuffle size={15} />
              Surprise a random playlist
            </button>

            <button
              type="button"
              className="btn btn-primary"
              onClick={() => onLocateAllArtists(uniqueArtistIds)}
              disabled={loading || uniqueArtistIds.length === 0}
            >
              <MapPin size={15} />
              Show all on Artist Map
              {uniqueArtistIds.length > 0 ? ` (${uniqueArtistIds.length})` : ''}
            </button>
          </div>
        </div>

        <div className="surprise-telemetry-row">
          <span className="telemetry-pill">
            <Database size={13} className="text-surprise" />
            surprise/part-{activeShard}.parquet (PID #{pid})
          </span>
          <span className="telemetry-pill">
            {loading
              ? 'querying DuckDB-WASM…'
              : result
                ? `${result.elapsedMs.toFixed(1)} ms`
                : '—'}
          </span>
          <span className="telemetry-pill">
            α={weights.alpha} · relevance + β={weights.beta} · novelty + γ={weights.gamma} · diversity
          </span>
          {rows.length > 0 && (
            <span className="telemetry-pill">
              {counts.serendipitous}/{rows.length} serendipitous · {uniqueArtistIds.length} artists
            </span>
          )}
        </div>

        {justRevealed && !loading && rows.length > 0 && (
          <div className="surprise-reveal-banner" role="status">
            <span className="flex items-center gap-xs">
              <Flame size={15} className="text-surprise" />
              <strong>Bubble broken:</strong> Highlighting {counts.serendipitous} serendipitous
              {counts.serendipitous === 1 ? ' discovery' : ' discoveries'} and {counts.newArtist} new-artist
              picks across {uniqueArtistIds.length} distinct artists.
            </span>
            <button
              type="button"
              className="btn btn-ghost"
              style={{ padding: '0.18rem 0.5rem', fontSize: '0.75rem' }}
              onClick={() => setJustRevealed(false)}
            >
              Dismiss
            </button>
          </div>
        )}
      </div>

      {/* Compact Validation Comparison Strip */}
      <div className="card surprise-validation-strip">
        <div className="surprise-validation-header">
          <span className="surprise-validation-title">
            <TrendingUp size={14} className="text-surprise" />
            Offline Validation @10 · Baseline Item2Vec vs Surprise
          </span>
          <span className="text-muted font-mono" style={{ fontSize: '0.74rem' }}>
            {metrics?.surpriseMetrics
              ? `${metrics.surpriseMetrics.eval_playlists.toLocaleString()} eval playlists · pool=${candidatePool}`
              : 'Loading validation metrics…'}
          </span>
        </div>

        <div className="surprise-validation-grid">
          <div className="surprise-val-tile">
            <div className="surprise-val-label">
              <span className="font-mono">novelty@10</span>
              {(() => {
                const lift = formatLift(
                  val10?.baseline.novelty_at_10,
                  val10?.surprise.novelty_at_10,
                );
                return lift ? <span className="surprise-val-lift font-mono">{lift}</span> : null;
              })()}
            </div>
            <div className="surprise-val-values font-mono">
              <span className="surprise-val-baseline">
                {formatMetric(val10?.baseline.novelty_at_10)}
              </span>
              <span className="surprise-val-arrow">→</span>
              <span className="surprise-val-surprise">
                {formatMetric(val10?.surprise.novelty_at_10)}
              </span>
            </div>
          </div>

          <div className="surprise-val-tile">
            <div className="surprise-val-label">
              <span className="font-mono">diversity@10</span>
              {(() => {
                const lift = formatLift(
                  val10?.baseline.diversity_at_10,
                  val10?.surprise.diversity_at_10,
                );
                return lift ? <span className="surprise-val-lift font-mono">{lift}</span> : null;
              })()}
            </div>
            <div className="surprise-val-values font-mono">
              <span className="surprise-val-baseline">
                {formatMetric(val10?.baseline.diversity_at_10)}
              </span>
              <span className="surprise-val-arrow">→</span>
              <span className="surprise-val-surprise">
                {formatMetric(val10?.surprise.diversity_at_10)}
              </span>
            </div>
          </div>

          <div className="surprise-val-tile">
            <div className="surprise-val-label">
              <span className="font-mono">new_artist_rate@10</span>
              {(() => {
                const lift = formatLift(
                  val10?.baseline.new_artist_rate_at_10,
                  val10?.surprise.new_artist_rate_at_10,
                  true,
                );
                return lift ? <span className="surprise-val-lift font-mono">{lift}</span> : null;
              })()}
            </div>
            <div className="surprise-val-values font-mono">
              <span className="surprise-val-baseline">
                {formatPercent(val10?.baseline.new_artist_rate_at_10)}
              </span>
              <span className="surprise-val-arrow">→</span>
              <span className="surprise-val-surprise">
                {formatPercent(val10?.surprise.new_artist_rate_at_10)}
              </span>
            </div>
          </div>

          <div className="surprise-val-tile">
            <div className="surprise-val-label">
              <span className="font-mono">predicted_serendipity@10</span>
              {(() => {
                const lift = formatLift(
                  val10?.baseline.predicted_serendipity_at_10,
                  val10?.surprise.predicted_serendipity_at_10,
                );
                return lift ? <span className="surprise-val-lift font-mono">{lift}</span> : null;
              })()}
            </div>
            <div className="surprise-val-values font-mono">
              <span className="surprise-val-baseline">
                {formatMetric(val10?.baseline.predicted_serendipity_at_10)}
              </span>
              <span className="surprise-val-arrow">→</span>
              <span className="surprise-val-surprise">
                {formatMetric(val10?.surprise.predicted_serendipity_at_10)}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Filter Pills & Sort Controls */}
      {!loading && !error && rows.length > 0 && (
        <div className="surprise-toolbar">
          <div className="surprise-filter-pills" role="group" aria-label="Filter discovery tracks">
            <button
              type="button"
              className={`surprise-pill-btn ${filterMode === 'all' ? 'is-active' : ''}`}
              onClick={() => setFilterMode('all')}
            >
              All <span className="font-mono">({counts.all})</span>
            </button>
            <button
              type="button"
              className={`surprise-pill-btn ${filterMode === 'serendipitous' ? 'is-active' : ''}`}
              onClick={() => setFilterMode('serendipitous')}
            >
              <Sparkles size={13} />
              Serendipitous <span className="font-mono">({counts.serendipitous})</span>
            </button>
            <button
              type="button"
              className={`surprise-pill-btn ${filterMode === 'new_artist' ? 'is-active' : ''}`}
              onClick={() => setFilterMode('new_artist')}
            >
              New Artist <span className="font-mono">({counts.newArtist})</span>
            </button>
          </div>

          <div className="surprise-sort-group" role="group" aria-label="Sort discovery tracks">
            <span className="surprise-sort-label">Sort:</span>
            {(['rank', 'novelty', 'relevance'] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                className={`surprise-sort-btn ${sortMode === mode ? 'is-active' : ''}`}
                onClick={() => setSortMode(mode)}
              >
                {mode === 'rank' ? 'Rank' : mode === 'novelty' ? 'Novelty' : 'Relevance'}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Loading State */}
      {loading && (
        <div className="surprise-grid" aria-busy="true" aria-label="Loading serendipity tracks">
          {Array.from({ length: 6 }, (_, idx) => (
            <div key={idx} className="card surprise-skeleton-card">
              <div className="flex justify-between items-center">
                <div className="skeleton" style={{ width: '54px', height: '24px' }} />
                <div className="skeleton" style={{ width: '74px', height: '28px' }} />
              </div>
              <div className="skeleton" style={{ width: '100%', height: '56px' }} />
              <div className="skeleton" style={{ width: '100%', height: '14px' }} />
              <div className="skeleton" style={{ width: '100%', height: '14px' }} />
              <div className="skeleton" style={{ width: '100%', height: '14px' }} />
              <div className="skeleton" style={{ width: '100%', height: '34px' }} />
            </div>
          ))}
        </div>
      )}

      {/* Error State */}
      {!loading && error && (
        <div className="card surprise-state-card" role="alert">
          <div className="surprise-state-icon text-error">
            <AlertCircle size={24} />
          </div>
          <h3 className="surprise-state-title">Could not load serendipity recommendations</h3>
          <p className="surprise-state-desc font-mono">{error}</p>
          <div className="flex flex-wrap gap-sm">
            <button type="button" className="btn btn-surprise" onClick={handleBreakBubble}>
              <RefreshCw size={15} />
              Retry query
            </button>
            <button type="button" className="btn" onClick={onPickRandomPlaylist}>
              <Shuffle size={15} />
              Surprise a random playlist
            </button>
          </div>
        </div>
      )}

      {/* Empty State */}
      {!loading && !error && rows.length === 0 && (
        <div className="card surprise-state-card">
          <div className="surprise-state-icon text-surprise">
            <Compass size={24} />
          </div>
          <h3 className="surprise-state-title">
            No serendipity picks found for Playlist <span className="font-mono">#{pid}</span>
          </h3>
          <p className="surprise-state-desc">
            Shard <span className="font-mono">surprise/part-{activeShard}.parquet</span> returned 0
            rows for this playlist ID. Pick another playlist to explore out-of-bubble discoveries.
          </p>
          <button type="button" className="btn btn-surprise" onClick={onPickRandomPlaylist}>
            <Shuffle size={16} />
            Surprise a random playlist
          </button>
        </div>
      )}

      {/* Empty Filter State */}
      {!loading && !error && rows.length > 0 && visibleRows.length === 0 && (
        <div className="card surprise-state-card">
          <h3 className="surprise-state-title">No tracks match this filter</h3>
          <p className="surprise-state-desc">
            {playlistLabel} has {rows.length} recommendations, but none match the selected filter.
          </p>
          <button type="button" className="btn" onClick={() => setFilterMode('all')}>
            Show all ({rows.length})
          </button>
        </div>
      )}

      {/* Per-Track Discovery Cards */}
      {!loading && !error && visibleRows.length > 0 && (
        <div key={revealTick} className="surprise-grid">
          {visibleRows.map((row, idx) => {
            const isSpotlight = justRevealed && topSerendipitousIds.has(row.track_id);
            const cardClasses = [
              'card',
              'surprise-track-card',
              row.is_serendipitous ? 'is-serendipitous card-surprise' : '',
              isSpotlight ? 'is-spotlight' : '',
              revealTick > 0 ? 'is-revealed' : '',
            ]
              .filter(Boolean)
              .join(' ');

            return (
              <article
                key={`${row.pid}-${row.track_id}-${row.rank}`}
                className={cardClasses}
                style={revealTick > 0 ? { animationDelay: `${Math.min(idx * 28, 360)}ms` } : undefined}
              >
                <div className="surprise-card-header">
                  <div className="flex items-center gap-xs">
                    <span className={`surprise-rank-badge font-mono ${row.rank <= 3 ? 'is-top' : ''}`}>
                      #{row.rank}
                    </span>
                    <span className="telemetry-pill" style={{ padding: '0.16rem 0.5rem', fontSize: '0.7rem' }}>
                      <Clock size={11} />
                      {formatDuration(row.duration_ms)}
                    </span>
                  </div>

                  <div className="surprise-score-box">
                    <span className="surprise-score-label">Serendipity Score</span>
                    <span className="surprise-score-value font-mono">{row.score.toFixed(3)}</span>
                  </div>
                </div>

                <div
                  style={{
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '0.28rem',
                    padding: '0.65rem 0.75rem',
                    borderRadius: 'var(--radius-md)',
                    background: 'var(--bg-canvas)',
                    border: '1px solid var(--border-subtle)',
                  }}
                >
                  <div
                    style={{
                      fontSize: '0.95rem',
                      fontWeight: 700,
                      color: 'var(--text-primary)',
                      lineHeight: 1.3,
                    }}
                    title={row.track_name}
                  >
                    {row.track_name}
                  </div>
                  <div
                    className="text-surprise"
                    style={{ fontSize: '0.84rem', fontWeight: 600 }}
                    title={`Artist ID #${row.artist_id}`}
                  >
                    {row.artist_name}
                  </div>
                  <div
                    className="text-muted flex items-center gap-xs"
                    style={{ fontSize: '0.75rem' }}
                    title={row.album_name}
                  >
                    <Disc size={12} style={{ flexShrink: 0 }} />
                    <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {row.album_name}
                    </span>
                  </div>
                </div>

                <div className="surprise-bars">
                  <div className="surprise-bar-row">
                    <div className="surprise-bar-meta">
                      <span className="surprise-bar-name">Relevance</span>
                      <span className="surprise-bar-num font-mono">{row.relevance.toFixed(3)}</span>
                    </div>
                    <div className="meter-track">
                      <div
                        className="meter-fill-primary"
                        style={{ width: `${clampPct(row.relevance)}%` }}
                      />
                    </div>
                  </div>

                  <div className="surprise-bar-row">
                    <div className="surprise-bar-meta">
                      <span className="surprise-bar-name">Novelty</span>
                      <span className="surprise-bar-num font-mono">{row.novelty.toFixed(3)}</span>
                    </div>
                    <div className="meter-track">
                      <div
                        className="meter-fill-surprise"
                        style={{ width: `${clampPct(row.novelty)}%` }}
                      />
                    </div>
                  </div>

                  <div className="surprise-bar-row">
                    <div className="surprise-bar-meta">
                      <span className="surprise-bar-name">Diversity</span>
                      <span className="surprise-bar-num font-mono">{row.diversity.toFixed(3)}</span>
                    </div>
                    <div className="meter-track">
                      <div
                        className="surprise-bar-fill-diversity"
                        style={{ width: `${clampPct(row.diversity)}%` }}
                      />
                    </div>
                  </div>
                </div>

                <div className="surprise-badges-row">
                  {row.is_serendipitous && (
                    <span className="badge badge-surprise">
                      <Sparkles size={11} />
                      Serendipitous
                    </span>
                  )}
                  {row.is_new_artist && (
                    <span className="badge badge-success">New Artist</span>
                  )}
                  {row.is_novel && <span className="badge badge-info">Novel</span>}
                  {row.is_relevant && <span className="badge badge-primary">Relevant</span>}
                </div>

                <div className="surprise-card-footer">
                  <button
                    type="button"
                    className="btn surprise-locate-btn"
                    onClick={() => onLocateArtist(row.artist_id)}
                  >
                    <MapPin size={14} className="text-coral" />
                    Locate {row.artist_name} on Map
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
