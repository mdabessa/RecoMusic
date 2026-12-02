import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  Compass,
  Database,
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

function safeComputeShard(userId: number): string | null {
  try {
    return computeShard(userId);
  } catch {
    return null;
  }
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
  userId,
  metrics,
  onPickRandomUser,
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
    async (targetUserId: number, triggerReveal: boolean) => {
      const reqId = ++requestIdRef.current;
      setLoading(true);
      setError(null);

      try {
        const res = await fetchSurprise(targetUserId);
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
    void loadSurprise(userId, false);
  }, [userId, loadSurprise]);

  const rows = result?.rows ?? [];
  const activeShard = result?.shard ?? safeComputeShard(userId) ?? '---';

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
        ids.add(row.item_id);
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
    void loadSurprise(userId, true);
  };

  const val10 = metrics?.surpriseMetrics?.validation?.at_10;
  const candidatePool =
    metrics?.surpriseManifest?.candidate_pool ?? metrics?.surpriseMetrics?.candidate_pool ?? 100;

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
                  Out-of-Bubble Serendipity · User{' '}
                  <span className="font-mono text-surprise">#{userId}</span>
                </h2>
                <p className="surprise-subtitle">
                  Re-ranked from top-{candidatePool} Item2Vec candidates to surface tracks that balance
                  listener relevance with high novelty and artist diversity.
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

            <button type="button" className="btn" onClick={onPickRandomUser}>
              <Shuffle size={15} />
              Surprise a random user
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
            surprise/part-{activeShard}.parquet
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
              ? `${metrics.surpriseMetrics.eval_users.toLocaleString()} eval users · pool=${candidatePool}`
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
              <div className="skeleton" style={{ width: '100%', height: '48px' }} />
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
            <button type="button" className="btn" onClick={onPickRandomUser}>
              <Shuffle size={15} />
              Surprise a random user
            </button>
          </div>
        </div>
      )}

      {/* Empty User State */}
      {!loading && !error && rows.length === 0 && (
        <div className="card surprise-state-card">
          <div className="surprise-state-icon text-surprise">
            <Compass size={24} />
          </div>
          <h3 className="surprise-state-title">
            No serendipity picks found for User <span className="font-mono">#{userId}</span>
          </h3>
          <p className="surprise-state-desc">
            Shard <span className="font-mono">surprise/part-{activeShard}.parquet</span> returned 0
            rows for this user ID. Pick a random user from the precomputed cohort to explore
            out-of-bubble discoveries.
          </p>
          <button type="button" className="btn btn-surprise" onClick={onPickRandomUser}>
            <Shuffle size={16} />
            Surprise a random user
          </button>
        </div>
      )}

      {/* Empty Filter State */}
      {!loading && !error && rows.length > 0 && visibleRows.length === 0 && (
        <div className="card surprise-state-card">
          <h3 className="surprise-state-title">No tracks match this filter</h3>
          <p className="surprise-state-desc">
            User <span className="font-mono">#{userId}</span> has {rows.length} recommendations,
            but none match the selected filter.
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
            const isSpotlight = justRevealed && topSerendipitousIds.has(row.item_id);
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
                key={`${row.user_id}-${row.item_id}-${row.rank}`}
                className={cardClasses}
                style={revealTick > 0 ? { animationDelay: `${Math.min(idx * 28, 360)}ms` } : undefined}
              >
                <div className="surprise-card-header">
                  <span className={`surprise-rank-badge font-mono ${row.rank <= 3 ? 'is-top' : ''}`}>
                    #{row.rank}
                  </span>

                  <div className="surprise-score-box">
                    <span className="surprise-score-label">Serendipity Score</span>
                    <span className="surprise-score-value font-mono">{row.score.toFixed(3)}</span>
                  </div>
                </div>

                <div className="surprise-ids-row">
                  <div className="surprise-id-cell">
                    <span className="surprise-id-label">Track ID</span>
                    <span className="surprise-id-val font-mono">#{row.item_id}</span>
                  </div>
                  <div className="surprise-id-cell">
                    <span className="surprise-id-label">Artist ID</span>
                    <span className="surprise-id-val font-mono text-surprise">
                      #{row.artist_id}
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
                    Locate on Map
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
