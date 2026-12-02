import { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  ArrowRight,
  Check,
  Clock,
  Copy,
  Database,
  Disc3,
  RefreshCw,
  Rows3,
  Search,
  Shuffle,
  Sparkles,
  User,
  X,
} from 'lucide-react';
import { computeShard, fetchRecs } from '../lib/duckdb';
import type { QueryResult, RecRow, RecosProps } from '../types';
import './Recos.css';

function safeComputeShard(userId: number): string {
  try {
    return computeShard(userId);
  } catch {
    return '---';
  }
}

function getRankClass(rank: number): string {
  if (rank === 1) return 'recos-rank-badge recos-rank-1';
  if (rank === 2) return 'recos-rank-badge recos-rank-2';
  if (rank === 3) return 'recos-rank-badge recos-rank-3';
  return 'recos-rank-badge';
}

export function Recos({
  userId,
  metrics,
  onPickRandomUser,
  onJumpToSurprise,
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

    fetchRecs(userId)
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
  }, [userId, retryNonce]);

  useEffect(() => {
    setCopiedTrackId(null);
  }, [userId]);

  const rows = result?.rows ?? [];
  const activeShard = result?.shard ?? safeComputeShard(userId);
  const shardPath = `recs/part-${activeShard}.parquet`;

  const maxScore = useMemo(() => {
    if (rows.length === 0) return 0;
    return rows.reduce((best, r) => (r.score > best ? r.score : best), rows[0].score);
  }, [rows]);

  const filteredRows = useMemo(() => {
    const query = trackFilter.trim();
    if (!query) return rows;
    return rows.filter((row) => String(row.item_id).includes(query));
  }, [rows, trackFilter]);

  const hyperparams = metrics?.item2vecMetrics.hyperparams;
  const evalMetrics = metrics?.item2vecMetrics.metrics;
  const vocabSize = metrics?.item2vecMetrics.vocab_size;
  const totalPrecomputedUsers = metrics?.recsManifest.n_users ?? 8959;

  const handleCopyTrackId = async (itemId: number) => {
    try {
      await navigator.clipboard.writeText(String(itemId));
      setCopiedTrackId(itemId);
      window.setTimeout(() => {
        setCopiedTrackId((current) => (current === itemId ? null : current));
      }, 1600);
    } catch {
      // Clipboard may be unavailable in non-secure contexts; ignore silently.
    }
  };

  return (
    <section className="card card-accent recos-panel" aria-label="Personalized Baseline Recommendations">
      <div className="recos-header">
        <div className="recos-title-block">
          <div className="recos-title-row">
            <span className="recos-icon-wrap" aria-hidden="true">
              <Disc3 size={18} />
            </span>
            <h2 className="recos-title">Personalized Baseline Recommendations</h2>
            <span className="badge badge-primary">Item2Vec · Top 20</span>
          </div>
          <p className="recos-subtitle">
            Word2Vec skip-gram track embeddings (
            <span className="font-mono">
              dim={hyperparams?.dim ?? 64}, window={hyperparams?.window ?? 10}, epochs={hyperparams?.epochs ?? 10}
            </span>
            ) scored by cosine similarity against User <span className="font-mono">#{userId}</span>&apos;s listening history.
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
          <User size={13} className="text-accent" />
          <span>User #{userId}</span>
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
          <span>{loading ? 'loading rows' : `${rows.length} ${rows.length === 1 ? 'row' : 'rows'}`}</span>
        </span>
      </div>

      {/* Item2Vec Evaluation Summary Strip */}
      <div className="recos-eval-grid" aria-label="Item2Vec offline evaluation metrics">
        <div className="recos-eval-tile">
          <span className="recos-eval-label">Precision@10</span>
          <span className="recos-eval-value font-mono">
            {evalMetrics ? evalMetrics.p10.toFixed(5) : '—'}
          </span>
          <span className="recos-eval-hint">Offline top-10 hit precision</span>
        </div>
        <div className="recos-eval-tile">
          <span className="recos-eval-label">Recall@10</span>
          <span className="recos-eval-value font-mono">
            {evalMetrics ? evalMetrics.r10.toFixed(5) : '—'}
          </span>
          <span className="recos-eval-hint">Relevant holdout coverage</span>
        </div>
        <div className="recos-eval-tile">
          <span className="recos-eval-label">NDCG@10</span>
          <span className="recos-eval-value font-mono">
            {evalMetrics ? evalMetrics.ndcg10.toFixed(5) : '—'}
          </span>
          <span className="recos-eval-hint">Rank-discounted relevance</span>
        </div>
        <div className="recos-eval-tile">
          <span className="recos-eval-label">Vocab Size</span>
          <span className="recos-eval-value font-mono">
            {vocabSize !== undefined ? vocabSize.toLocaleString('en-US') : '—'}
          </span>
          <span className="recos-eval-hint">Embedded Yambda tracks</span>
        </div>
        <div className="recos-eval-tile">
          <span className="recos-eval-label">Eval Users Sampled</span>
          <span className="recos-eval-value font-mono">
            {evalMetrics ? evalMetrics.eval_users_sampled.toLocaleString('en-US') : '—'}
          </span>
          <span className="recos-eval-hint">
            Of {totalPrecomputedUsers.toLocaleString('en-US')} precomputed users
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
                <th>Track ID</th>
                <th>Cosine Score</th>
                <th>Relative Strength</th>
                <th className="hide-sm">Action</th>
              </tr>
            </thead>
            <tbody>
              {Array.from({ length: 10 }, (_, idx) => (
                <tr key={idx}>
                  <td>
                    <div className="skeleton" style={{ width: '2.5rem', height: '1.35rem' }} />
                  </td>
                  <td>
                    <div className="skeleton" style={{ width: '6.5rem', height: '1rem' }} />
                  </td>
                  <td>
                    <div className="skeleton" style={{ width: '4.5rem', height: '1rem' }} />
                  </td>
                  <td>
                    <div className="skeleton" style={{ width: '100%', height: '0.5rem' }} />
                  </td>
                  <td className="hide-sm">
                    <div className="skeleton" style={{ width: '4.25rem', height: '1.5rem' }} />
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
            <button type="button" className="btn" onClick={onPickRandomUser}>
              <Shuffle size={15} />
              <span>Pick Random Valid User</span>
            </button>
          </div>
        </div>
      )}

      {/* Empty-User State */}
      {!loading && !error && rows.length === 0 && (
        <div className="recos-state-box">
          <span className="recos-state-icon text-accent">
            <User size={20} />
          </span>
          <h3 className="recos-state-title">
            No precomputed baseline recommendations for User #{userId}
          </h3>
          <p className="recos-state-desc">
            Shard <span className="font-mono">{shardPath}</span> (derived via{' '}
            <span className="font-mono">(user_id // 100) % 100</span>) returned <span className="font-mono">0</span> rows.
            Only <span className="font-mono">{totalPrecomputedUsers.toLocaleString('en-US')}</span> active evaluation users have precomputed top-20 lists.
          </p>
          <button type="button" className="btn btn-primary" onClick={onPickRandomUser}>
            <Shuffle size={15} />
            <span>Pick Random Valid User</span>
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
                inputMode="numeric"
                className="input recos-search-input font-mono"
                placeholder="Filter by Track ID..."
                aria-label="Filter recommendations by Track ID"
                value={trackFilter}
                onChange={(e) => setTrackFilter(e.target.value)}
              />
              {trackFilter && (
                <button
                  type="button"
                  className="recos-search-clear"
                  aria-label="Clear track ID filter"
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
                No tracks in User <span className="font-mono">#{userId}</span>&apos;s top-20 match{' '}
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
                    <th>Track ID</th>
                    <th>Cosine Score</th>
                    <th>Relative to Top-1</th>
                    <th>Copy</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredRows.map((row) => {
                    const relativePct =
                      maxScore > 0 ? Math.max(0, Math.min(100, (row.score / maxScore) * 100)) : 0;
                    const isCopied = copiedTrackId === row.item_id;

                    return (
                      <tr key={`${row.rank}-${row.item_id}`}>
                        <td>
                          <span className={getRankClass(row.rank)}>#{row.rank}</span>
                        </td>
                        <td className="font-mono">{row.item_id}</td>
                        <td className="font-mono">{row.score.toFixed(4)}</td>
                        <td>
                          <div className="recos-score-cell">
                            <div
                              className="meter-track recos-score-meter"
                              title={`${relativePct.toFixed(1)}% of top recommendation score`}
                            >
                              <div
                                className="meter-fill-primary"
                                style={{ width: `${relativePct.toFixed(1)}%` }}
                              />
                            </div>
                            <span className="font-mono recos-score-pct">
                              {relativePct.toFixed(0)}%
                            </span>
                          </div>
                        </td>
                        <td>
                          <button
                            type="button"
                            className="btn btn-ghost recos-copy-btn"
                            onClick={() => void handleCopyTrackId(row.item_id)}
                            aria-label={`Copy Track ID ${row.item_id}`}
                          >
                            {isCopied ? (
                              <>
                                <Check size={13} className="text-success" />
                                <span className="text-success">Copied</span>
                              </>
                            ) : (
                              <>
                                <Copy size={13} />
                                <span>Copy</span>
                              </>
                            )}
                          </button>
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
