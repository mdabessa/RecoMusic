import { useCallback, useEffect, useMemo, useState, type FormEvent } from 'react';
import {
  Compass,
  Database,
  Disc3,
  Hash,
  ListMusic,
  Shuffle,
  Sparkles,
  UserCheck,
} from 'lucide-react';
import {
  computeShard,
  fetchMetrics,
  fetchSampleUsers,
  initDuckDB,
} from './lib/duckdb';
import type { MetricsBundle } from './types';
import { ArtistMap } from './components/ArtistMap';
import { Recos } from './components/Recos';
import { Surprise } from './components/Surprise';

type ActiveTab = 'recs' | 'surprise' | 'map';
type DbStatus = 'initializing' | 'ready' | 'error';

const DEFAULT_USER_ID = 10000;
const FALLBACK_SAMPLE_USERS = [10000, 20000, 30000, 100, 30100];

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('recs');
  const [visitedTabs, setVisitedTabs] = useState<Record<ActiveTab, boolean>>({
    recs: true,
    surprise: false,
    map: false,
  });

  const [dbStatus, setDbStatus] = useState<DbStatus>('initializing');
  const [dbError, setDbError] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<MetricsBundle | null>(null);

  const [userId, setUserId] = useState<number>(DEFAULT_USER_ID);
  const [userInput, setUserInput] = useState<string>(String(DEFAULT_USER_ID));
  const [inputError, setInputError] = useState<string | null>(null);

  const [sampleUsers, setSampleUsers] = useState<number[]>(FALLBACK_SAMPLE_USERS);
  const [isPickingRandom, setIsPickingRandom] = useState<boolean>(false);

  const [highlightedArtistIds, setHighlightedArtistIds] = useState<number[]>([]);
  const [focusedArtistId, setFocusedArtistId] = useState<number | null>(null);

  const switchTab = useCallback((tab: ActiveTab) => {
    setActiveTab(tab);
    setVisitedTabs((prev) => (prev[tab] ? prev : { ...prev, [tab]: true }));
  }, []);

  useEffect(() => {
    let cancelled = false;

    void fetchMetrics()
      .then((bundle) => {
        if (!cancelled) {
          setMetrics(bundle);
        }
      })
      .catch(() => {
        // Metrics strip gracefully renders placeholders if JSON fetch fails
      });

    void (async () => {
      try {
        await initDuckDB();
        if (cancelled) return;
        setDbStatus('ready');
        setDbError(null);

        const [shard0Users, shard1Users] = await Promise.all([
          fetchSampleUsers(0, 12),
          fetchSampleUsers(1, 8),
        ]);
        if (cancelled) return;

        const merged = Array.from(new Set([...shard0Users, ...shard1Users]));
        if (merged.length > 0) {
          setSampleUsers(merged);
        }
      } catch (err) {
        if (cancelled) return;
        setDbStatus('error');
        setDbError(err instanceof Error ? err.message : 'Failed to initialize DuckDB-WASM');
      }
    })();

    return () => {
      cancelled = true;
    };
  }, []);

  const selectUser = useCallback((nextUserId: number) => {
    setUserId(nextUserId);
    setUserInput(String(nextUserId));
    setInputError(null);
  }, []);

  const handleUserSubmit = useCallback(
    (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      const trimmed = userInput.trim();
      if (!trimmed || !/^\d+$/.test(trimmed)) {
        setInputError('Enter a non-negative integer user_id.');
        return;
      }
      const parsed = Number(trimmed);
      if (!Number.isSafeInteger(parsed) || parsed < 0) {
        setInputError('user_id must be a non-negative safe integer.');
        return;
      }
      selectUser(parsed);
    },
    [selectUser, userInput],
  );

  const handlePickRandomUser = useCallback(async () => {
    if (isPickingRandom) return;
    setIsPickingRandom(true);
    setInputError(null);

    try {
      const randomShard = Math.floor(Math.random() * 100);
      const candidates = await fetchSampleUsers(randomShard, 10);
      const filtered = candidates.filter((id) => id !== userId);
      const pool = filtered.length > 0 ? filtered : candidates;

      if (pool.length > 0) {
        const picked = pool[Math.floor(Math.random() * pool.length)];
        selectUser(picked);
        setSampleUsers((prev) => (prev.includes(picked) ? prev : [picked, ...prev].slice(0, 20)));
        return;
      }
    } catch {
      // Fall back to already loaded sample user pool
    } finally {
      setIsPickingRandom(false);
    }

    const fallbackPool = sampleUsers.filter((id) => id !== userId);
    const pool = fallbackPool.length > 0 ? fallbackPool : sampleUsers;
    if (pool.length > 0) {
      const picked = pool[Math.floor(Math.random() * pool.length)];
      selectUser(picked);
    }
  }, [isPickingRandom, sampleUsers, selectUser, userId]);

  const handleJumpToSurprise = useCallback(() => {
    switchTab('surprise');
  }, [switchTab]);

  const handleLocateArtist = useCallback(
    (artistId: number) => {
      setHighlightedArtistIds((prev) => (prev.includes(artistId) ? prev : [...prev, artistId]));
      setFocusedArtistId(artistId);
      switchTab('map');
    },
    [switchTab],
  );

  const handleLocateAllArtists = useCallback(
    (artistIds: number[]) => {
      const unique = Array.from(new Set(artistIds));
      setHighlightedArtistIds(unique);
      setFocusedArtistId(unique[0] ?? null);
      switchTab('map');
    },
    [switchTab],
  );

  const handleClearHighlights = useCallback(() => {
    setHighlightedArtistIds([]);
    setFocusedArtistId(null);
  }, []);

  const activeShard = useMemo(() => computeShard(userId), [userId]);

  const quickPickUsers = useMemo(() => {
    const base = sampleUsers.slice(0, 10);
    if (!base.includes(userId)) {
      return [userId, ...base.slice(0, 9)];
    }
    return base;
  }, [sampleUsers, userId]);

  return (
    <>
      <header className="app-header">
        <div className="container app-header-inner">
          <div className="brand-mark">
            <div className="brand-icon">
              <Disc3 size={20} />
            </div>
            <div>
              <div className="flex items-center gap-sm">
                <h1 style={{ margin: 0, fontSize: '1.08rem', fontWeight: 700, letterSpacing: '-0.01em' }}>
                  RecoMusic
                </h1>
                <span className="badge badge-primary">Yambda-50M</span>
              </div>
              <div className="text-muted" style={{ fontSize: '0.76rem' }}>
                Item2Vec Recommendations · Serendipity Discovery · Artist UMAP
              </div>
            </div>
          </div>

          <div className="flex items-center gap-sm flex-wrap">
            <span
              className="telemetry-pill"
              title={dbError ?? 'In-browser Parquet queries over HTTP Range requests'}
            >
              <span
                className={`status-dot ${
                  dbStatus === 'ready'
                    ? 'status-dot-ready'
                    : dbStatus === 'error'
                      ? 'status-dot-error'
                      : 'status-dot-loading'
                }`}
              />
              <Database size={13} />
              {dbStatus === 'ready'
                ? 'DuckDB-WASM Ready'
                : dbStatus === 'error'
                  ? 'DuckDB-WASM Error'
                  : 'Initializing WASM...'}
            </span>
            {metrics && (
              <span className="telemetry-pill hide-sm">
                {metrics.recsManifest.n_users.toLocaleString()} users ·{' '}
                {metrics.artistUmapManifest.n_artists.toLocaleString()} artists
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="container app-main">
        {dbStatus === 'error' && dbError && (
          <div
            className="card"
            style={{
              borderColor: 'rgba(244, 63, 94, 0.45)',
              background: 'rgba(244, 63, 94, 0.08)',
            }}
          >
            <strong className="text-error">DuckDB-WASM initialization error:</strong>{' '}
            <span className="text-secondary mono">{dbError}</span>
          </div>
        )}

        <section className="card user-bar" aria-label="User selection">
          <div className="user-bar-top">
            <form className="user-form" onSubmit={handleUserSubmit}>
              <label htmlFor="global-user-id" className="flex items-center gap-xs text-secondary">
                <UserCheck size={15} className="text-accent" />
                <span style={{ fontWeight: 600, fontSize: '0.84rem' }}>User ID</span>
              </label>
              <input
                id="global-user-id"
                type="text"
                inputMode="numeric"
                className="input font-mono"
                style={{ width: 136 }}
                value={userInput}
                onChange={(e) => setUserInput(e.target.value)}
                placeholder="e.g. 10000"
              />
              <button type="submit" className="btn btn-primary">
                Load User
              </button>
              <button
                type="button"
                className="btn"
                onClick={() => void handlePickRandomUser()}
                disabled={isPickingRandom}
              >
                <Shuffle size={14} />
                {isPickingRandom ? 'Sampling...' : 'Random User'}
              </button>
            </form>

            <div className="flex items-center gap-sm flex-wrap">
              <span className="telemetry-pill">
                <Hash size={12} className="text-accent" />
                Active: <strong className="text-primary">{userId}</strong>
              </span>
              <span className="telemetry-pill">
                Shard: <strong className="text-surprise">part-{activeShard}.parquet</strong>
              </span>
            </div>
          </div>

          {inputError && (
            <div className="text-error" style={{ fontSize: '0.8rem' }}>
              {inputError}
            </div>
          )}

          <div className="user-chips">
            <span className="text-muted" style={{ fontSize: '0.74rem', marginRight: '0.2rem' }}>
              Sample users:
            </span>
            {quickPickUsers.map((id) => (
              <button
                key={id}
                type="button"
                className={`user-chip ${id === userId ? 'user-chip-active' : ''}`}
                onClick={() => selectUser(id)}
              >
                #{id}
              </button>
            ))}
          </div>
        </section>

        <nav className="tab-nav" aria-label="Explorer views">
          <button
            type="button"
            className={`tab-btn ${activeTab === 'recs' ? 'tab-btn-active' : ''}`}
            onClick={() => switchTab('recs')}
          >
            <ListMusic size={16} />
            <span>Recommendations</span>
            <span className="badge badge-primary">Item2Vec</span>
          </button>

          <button
            type="button"
            className={`tab-btn ${activeTab === 'surprise' ? 'tab-btn-active-surprise' : ''}`}
            onClick={() => switchTab('surprise')}
          >
            <Sparkles size={16} />
            <span>Serendipity</span>
            <span className="badge badge-surprise">Out-of-Bubble</span>
          </button>

          <button
            type="button"
            className={`tab-btn ${activeTab === 'map' ? 'tab-btn-active' : ''}`}
            onClick={() => switchTab('map')}
          >
            <Compass size={16} />
            <span>Artist Map</span>
            {highlightedArtistIds.length > 0 && (
              <span className="badge badge-coral mono">{highlightedArtistIds.length}</span>
            )}
          </button>
        </nav>

        <section style={{ display: activeTab === 'recs' ? 'block' : 'none' }}>
          <Recos
            userId={userId}
            metrics={metrics}
            onPickRandomUser={() => void handlePickRandomUser()}
            onJumpToSurprise={handleJumpToSurprise}
          />
        </section>

        {visitedTabs.surprise && (
          <section style={{ display: activeTab === 'surprise' ? 'block' : 'none' }}>
            <Surprise
              userId={userId}
              metrics={metrics}
              onPickRandomUser={() => void handlePickRandomUser()}
              onLocateArtist={handleLocateArtist}
              onLocateAllArtists={handleLocateAllArtists}
            />
          </section>
        )}

        {visitedTabs.map && (
          <section style={{ display: activeTab === 'map' ? 'block' : 'none' }}>
            <ArtistMap
              highlightedArtistIds={highlightedArtistIds}
              focusedArtistId={focusedArtistId}
              onClearHighlights={handleClearHighlights}
              metrics={metrics}
            />
          </section>
        )}
      </main>

      <footer className="app-footer">
        <div className="container app-footer-inner">
          <div className="flex items-center gap-md flex-wrap">
            <span>
              Zero-backend analytics: <strong className="text-secondary">DuckDB-WASM</strong> reading
              partitioned Parquet via HTTP Range requests
            </span>
            <span className="mono">
              {metrics
                ? `${metrics.recsManifest.n_users.toLocaleString()} users · ${metrics.artistUmapManifest.n_artists.toLocaleString()} artists · ${metrics.recsManifest.n_partitions} shards`
                : '8,959 users · 132,864 artists · 100 shards'}
            </span>
          </div>

          {metrics && (
            <div className="flex items-center gap-sm flex-wrap mono">
              <span className="badge">
                Item2Vec NDCG@10: {metrics.item2vecMetrics.metrics.ndcg10.toFixed(5)}
              </span>
              <span className="badge badge-surprise">
                Surprise Novelty@10: {metrics.surpriseMetrics.validation.at_10.surprise.novelty_at_10.toFixed(4)}
              </span>
              <span className="badge badge-success">
                New Artist@10: {(metrics.surpriseMetrics.validation.at_10.surprise.new_artist_rate_at_10 * 100).toFixed(2)}%
              </span>
            </div>
          )}
        </div>
      </footer>
    </>
  );
}
