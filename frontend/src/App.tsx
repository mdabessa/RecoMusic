import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Compass,
  Database,
  Disc3,
  Hash,
  ListMusic,
  Music,
  Search,
  Shuffle,
  Sparkles,
  Users,
  X,
} from 'lucide-react';
import {
  computeShard,
  fetchMetrics,
  fetchPlaylistById,
  fetchRandomPlaylist,
  fetchSamplePlaylists,
  initDuckDB,
  searchPlaylists,
} from './lib/duckdb';
import type { MetricsBundle, PlaylistSummary } from './types';
import { ArtistMap } from './components/ArtistMap';
import { Recos } from './components/Recos';
import { Surprise } from './components/Surprise';

type ActiveTab = 'recs' | 'surprise' | 'map';
type DbStatus = 'initializing' | 'ready' | 'error';

const DEFAULT_PID = 0;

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

  const [pid, setPid] = useState<number>(DEFAULT_PID);
  const [activePlaylist, setActivePlaylist] = useState<PlaylistSummary | null>(null);
  const [samplePlaylists, setSamplePlaylists] = useState<PlaylistSummary[]>([]);

  const [searchQuery, setSearchQuery] = useState<string>('');
  const [searchResults, setSearchResults] = useState<PlaylistSummary[]>([]);
  const [searchOpen, setSearchOpen] = useState<boolean>(false);
  const [isSearching, setIsSearching] = useState<boolean>(false);
  const [inputError, setInputError] = useState<string | null>(null);
  const [isPickingRandom, setIsPickingRandom] = useState<boolean>(false);
  const [showSeedTracks, setShowSeedTracks] = useState<boolean>(true);

  const [highlightedArtistIds, setHighlightedArtistIds] = useState<number[]>([]);
  const [focusedArtistId, setFocusedArtistId] = useState<number | null>(null);

  const searchContainerRef = useRef<HTMLDivElement | null>(null);
  const searchReqIdRef = useRef<number>(0);

  const switchTab = useCallback((tab: ActiveTab) => {
    setActiveTab(tab);
    setVisitedTabs((prev) => (prev[tab] ? prev : { ...prev, [tab]: true }));
  }, []);

  const selectPlaylist = useCallback((pl: PlaylistSummary) => {
    setPid(pl.pid);
    setActivePlaylist(pl);
    setInputError(null);
    setSearchOpen(false);
    setSamplePlaylists((prev) => {
      const exists = prev.some((item) => item.pid === pl.pid);
      if (exists) return prev;
      return [pl, ...prev].slice(0, 14);
    });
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

        const samples = await fetchSamplePlaylists(14);
        if (cancelled) return;

        if (samples.length > 0) {
          setSamplePlaylists(samples);
          setPid(samples[0].pid);
          setActivePlaylist(samples[0]);
        } else {
          const fallback = await fetchPlaylistById(DEFAULT_PID);
          if (!cancelled && fallback) {
            setPid(fallback.pid);
            setActivePlaylist(fallback);
          }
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

  // Debounced live playlist title/PID search
  useEffect(() => {
    if (dbStatus !== 'ready' || !searchOpen) {
      return;
    }

    const reqId = ++searchReqIdRef.current;
    const trimmed = searchQuery.trim();
    const timer = window.setTimeout(() => {
      setIsSearching(true);
      void searchPlaylists(trimmed, 12)
        .then((rows) => {
          if (searchReqIdRef.current !== reqId) return;
          setSearchResults(rows);
          setIsSearching(false);
        })
        .catch(() => {
          if (searchReqIdRef.current !== reqId) return;
          setIsSearching(false);
        });
    }, 180);

    return () => {
      window.clearTimeout(timer);
    };
  }, [dbStatus, searchOpen, searchQuery]);

  // Close dropdown on outside click
  useEffect(() => {
    const onMouseDown = (event: MouseEvent) => {
      if (
        searchContainerRef.current &&
        !searchContainerRef.current.contains(event.target as Node)
      ) {
        setSearchOpen(false);
      }
    };
    document.addEventListener('mousedown', onMouseDown);
    return () => document.removeEventListener('mousedown', onMouseDown);
  }, []);

  const handleSearchSubmit = useCallback(
    async (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      const trimmed = searchQuery.trim();
      setInputError(null);

      if (!trimmed) {
        setSearchOpen(true);
        return;
      }

      if (/^\d+$/.test(trimmed)) {
        const parsed = Number(trimmed);
        if (Number.isSafeInteger(parsed) && parsed >= 0) {
          setIsSearching(true);
          try {
            const exact = await fetchPlaylistById(parsed);
            setIsSearching(false);
            if (exact) {
              selectPlaylist(exact);
              return;
            }
          } catch {
            setIsSearching(false);
          }
        }
      }

      setIsSearching(true);
      try {
        const matches = await searchPlaylists(trimmed, 12);
        setIsSearching(false);
        setSearchResults(matches);
        if (matches.length === 1) {
          selectPlaylist(matches[0]);
        } else if (matches.length > 1) {
          setSearchOpen(true);
        } else {
          setSearchOpen(false);
          setInputError(`No indexed playlist matched "${trimmed}".`);
        }
      } catch (err) {
        setIsSearching(false);
        setInputError(err instanceof Error ? err.message : 'Playlist search failed.');
      }
    },
    [searchQuery, selectPlaylist],
  );

  const handlePickRandomPlaylist = useCallback(async () => {
    if (isPickingRandom) return;
    setIsPickingRandom(true);
    setInputError(null);

    try {
      const picked = await fetchRandomPlaylist(pid);
      if (picked) {
        selectPlaylist(picked);
        return;
      }
    } catch {
      // Fallback to cached sample list
    } finally {
      setIsPickingRandom(false);
    }

    const pool = samplePlaylists.filter((pl) => pl.pid !== pid);
    const list = pool.length > 0 ? pool : samplePlaylists;
    if (list.length > 0) {
      selectPlaylist(list[Math.floor(Math.random() * list.length)]);
    }
  }, [isPickingRandom, pid, samplePlaylists, selectPlaylist]);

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

  const activeShard = useMemo(() => computeShard(pid), [pid]);

  const quickPickPlaylists = useMemo(() => {
    const base = samplePlaylists.slice(0, 8);
    if (activePlaylist && !base.some((p) => p.pid === activePlaylist.pid)) {
      return [activePlaylist, ...base.slice(0, 7)];
    }
    return base;
  }, [samplePlaylists, activePlaylist]);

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
                <span className="badge badge-primary">Spotify MPD</span>
              </div>
              <div className="text-muted" style={{ fontSize: '0.76rem' }}>
                Playlist Continuation · Serendipity Discovery · Artist UMAP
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
                {metrics.recsManifest.n_playlists.toLocaleString()} playlists ·{' '}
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

        <section className="card user-bar" aria-label="Playlist selection">
          <div className="user-bar-top">
            <div className="playlist-search-shell" ref={searchContainerRef}>
              <form className="user-form" onSubmit={(e) => void handleSearchSubmit(e)}>
                <div style={{ position: 'relative', flex: '1 1 220px' }}>
                  <Search
                    size={14}
                    style={{
                      position: 'absolute',
                      left: '0.7rem',
                      top: '50%',
                      transform: 'translateY(-50%)',
                      color: 'var(--text-muted)',
                      pointerEvents: 'none',
                    }}
                  />
                  <input
                    id="global-playlist-search"
                    type="text"
                    className="input"
                    style={{ width: '100%', paddingLeft: '2.1rem', paddingRight: '2rem' }}
                    value={searchQuery}
                    onFocus={() => setSearchOpen(true)}
                    onChange={(e) => {
                      setSearchQuery(e.target.value);
                      setSearchOpen(true);
                      if (inputError) setInputError(null);
                    }}
                    placeholder="Search playlists by title or PID (e.g. chill, rock)..."
                    aria-label="Search playlists by title or PID"
                  />
                  {searchQuery && (
                    <button
                      type="button"
                      onClick={() => {
                        setSearchQuery('');
                        setInputError(null);
                      }}
                      aria-label="Clear playlist search"
                      style={{
                        position: 'absolute',
                        right: '0.45rem',
                        top: '50%',
                        transform: 'translateY(-50%)',
                        background: 'transparent',
                        border: 'none',
                        color: 'var(--text-muted)',
                        cursor: 'pointer',
                        padding: '0.2rem',
                        display: 'inline-flex',
                      }}
                    >
                      <X size={14} />
                    </button>
                  )}
                </div>

                <button type="submit" className="btn btn-primary" disabled={isSearching}>
                  {isSearching ? 'Searching...' : 'Find'}
                </button>
                <button
                  type="button"
                  className="btn"
                  onClick={() => void handlePickRandomPlaylist()}
                  disabled={isPickingRandom || dbStatus !== 'ready'}
                >
                  <Shuffle size={14} />
                  {isPickingRandom ? 'Sampling...' : 'Random Playlist'}
                </button>
              </form>

              {searchOpen && (searchResults.length > 0 || isSearching) && (
                <div className="playlist-search-results" role="listbox" aria-label="Matching playlists">
                  {isSearching && searchResults.length === 0 ? (
                    <div className="text-muted" style={{ padding: '0.6rem 0.75rem', fontSize: '0.8rem' }}>
                      Querying playlists_index.parquet...
                    </div>
                  ) : (
                    searchResults.map((pl) => (
                      <button
                        key={pl.pid}
                        type="button"
                        role="option"
                        aria-selected={pl.pid === pid}
                        className={`playlist-search-option ${pl.pid === pid ? 'is-active' : ''}`}
                        onClick={() => selectPlaylist(pl)}
                      >
                        <div style={{ minWidth: 0 }}>
                          <div
                            style={{
                              fontWeight: 600,
                              fontSize: '0.84rem',
                              overflow: 'hidden',
                              textOverflow: 'ellipsis',
                              whiteSpace: 'nowrap',
                            }}
                          >
                            {pl.name}
                          </div>
                          <div className="text-muted font-mono" style={{ fontSize: '0.72rem' }}>
                            PID #{pl.pid} · {pl.num_tracks} tracks · {pl.num_artists} artists
                          </div>
                        </div>
                        <span className="badge font-mono">
                          <Users size={11} />
                          {pl.num_followers.toLocaleString()}
                        </span>
                      </button>
                    ))
                  )}
                </div>
              )}
            </div>

            <div className="flex items-center gap-sm flex-wrap">
              <span className="telemetry-pill">
                <ListMusic size={13} className="text-accent" />
                <strong className="text-primary">
                  {activePlaylist ? activePlaylist.name : `Playlist #${pid}`}
                </strong>
              </span>
              <span className="telemetry-pill">
                <Hash size={12} className="text-accent" />
                PID <strong className="text-primary">{pid}</strong>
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
              Popular playlists:
            </span>
            {quickPickPlaylists.map((pl) => (
              <button
                key={pl.pid}
                type="button"
                className={`user-chip ${pl.pid === pid ? 'user-chip-active' : ''}`}
                onClick={() => selectPlaylist(pl)}
                title={`PID #${pl.pid} · ${pl.num_tracks} tracks · ${pl.num_followers.toLocaleString()} followers`}
              >
                {pl.name}
              </button>
            ))}
          </div>

          {activePlaylist && activePlaylist.seed_tracks.length > 0 && (
            <div className="playlist-seed-strip">
              <div className="flex items-center justify-between gap-sm flex-wrap">
                <span className="text-secondary flex items-center gap-xs" style={{ fontSize: '0.76rem' }}>
                  <Music size={13} className="text-accent" />
                  <strong>Seed tracks in &ldquo;{activePlaylist.name}&rdquo;</strong>
                  <span className="text-muted font-mono">
                    ({activePlaylist.num_tracks} tracks · {activePlaylist.num_artists} artists ·{' '}
                    {activePlaylist.num_followers.toLocaleString()} followers)
                  </span>
                </span>
                <button
                  type="button"
                  className="btn btn-ghost"
                  style={{ padding: '0.15rem 0.45rem', fontSize: '0.74rem' }}
                  onClick={() => setShowSeedTracks((v) => !v)}
                >
                  {showSeedTracks ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                  {showSeedTracks ? 'Hide seeds' : 'Show seeds'}
                </button>
              </div>
              {showSeedTracks && (
                <div className="playlist-seed-chips">
                  {activePlaylist.seed_tracks.map((label, idx) => (
                    <span key={`${activePlaylist.pid}-seed-${idx}`} className="playlist-seed-chip" title={label}>
                      {label}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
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
            pid={pid}
            playlist={activePlaylist}
            metrics={metrics}
            onPickRandomPlaylist={() => void handlePickRandomPlaylist()}
            onJumpToSurprise={handleJumpToSurprise}
            onLocateArtist={handleLocateArtist}
          />
        </section>

        {visitedTabs.surprise && (
          <section style={{ display: activeTab === 'surprise' ? 'block' : 'none' }}>
            <Surprise
              pid={pid}
              playlist={activePlaylist}
              metrics={metrics}
              onPickRandomPlaylist={() => void handlePickRandomPlaylist()}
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
                ? `${metrics.recsManifest.n_playlists.toLocaleString()} playlists · ${metrics.artistUmapManifest.n_artists.toLocaleString()} artists · ${metrics.recsManifest.n_partitions} shards`
                : 'Spotify MPD · 100 shards'}
            </span>
          </div>

          {metrics && (
            <div className="flex items-center gap-sm flex-wrap mono">
              <span className="badge">
                Item2Vec R-Prec: {metrics.item2vecMetrics.metrics.r_precision.toFixed(5)}
              </span>
              <span className="badge">
                NDCG@10: {metrics.item2vecMetrics.metrics.ndcg10.toFixed(5)}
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
