import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import Plotly from 'plotly.js-gl2d-dist-min';
import type { Config, Data, Layout, PlotMouseEvent, PlotlyHTMLElement } from 'plotly.js-gl2d-dist-min';
import {
  AlertTriangle,
  Check,
  Copy,
  Crosshair,
  Database,
  Loader2,
  MapPin,
  Music2,
  RotateCcw,
  Search,
  SlidersHorizontal,
  Sparkles,
  X,
} from 'lucide-react';
import { fetchArtistMap, fetchArtistsByIds, searchArtistsByName } from '../lib/duckdb';
import type { ArtistMapProps, ArtistPoint } from '../types';
import './ArtistMap.css';

type PointLimitOption = 5000 | 10000 | 20000 | 'all';

interface ViewportState {
  mode: 'auto' | 'focused';
  xRange?: [number, number];
  yRange?: [number, number];
  revision: number;
}

const DEFAULT_TOTAL_ARTISTS = 15362;

const LIMIT_OPTIONS: Array<{ value: PointLimitOption; label: string }> = [
  { value: 5000, label: '5,000' },
  { value: 10000, label: '10,000' },
  { value: 20000, label: '20,000' },
  { value: 'all', label: 'All' },
];

const DARK_STUDIO_COLORSCALE: Array<[number, string]> = [
  [0, '#312e81'],
  [0.35, '#8b5cf6'],
  [0.7, '#38bdf8'],
  [1, '#f59e0b'],
];

function formatCustomData(point: ArtistPoint): [string, string, string, string, number] {
  const tracksSummary =
    point.top_tracks.length > 0 ? point.top_tracks.join(' · ') : 'None mapped';
  return [
    point.artist_name,
    point.playlist_count.toLocaleString(),
    point.track_count.toLocaleString(),
    tracksSummary,
    point.artist_id,
  ];
}

function extractArtistIdFromDatum(customdata: unknown): number | null {
  if (Array.isArray(customdata) && customdata.length >= 5) {
    const parsed = Number(customdata[4]);
    return Number.isSafeInteger(parsed) ? parsed : null;
  }
  if (typeof customdata === 'number' || typeof customdata === 'string') {
    const parsed = Number(customdata);
    return Number.isSafeInteger(parsed) ? parsed : null;
  }
  return null;
}

export function ArtistMap({
  highlightedArtistIds,
  focusedArtistId,
  onClearHighlights,
  metrics,
}: ArtistMapProps) {
  const [pointLimit, setPointLimit] = useState<PointLimitOption>('all');
  const [points, setPoints] = useState<ArtistPoint[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [queryLatencyMs, setQueryLatencyMs] = useState<number | null>(null);
  const [reloadNonce, setReloadNonce] = useState<number>(0);

  const [highlightPoints, setHighlightPoints] = useState<ArtistPoint[]>([]);
  const [highlightsLoading, setHighlightsLoading] = useState<boolean>(false);

  const [selectedArtist, setSelectedArtist] = useState<ArtistPoint | null>(null);
  const [searchInput, setSearchInput] = useState<string>('');
  const [searchMatches, setSearchMatches] = useState<ArtistPoint[]>([]);
  const [dropdownOpen, setDropdownOpen] = useState<boolean>(false);
  const [searchLoading, setSearchLoading] = useState<boolean>(false);
  const [searchError, setSearchError] = useState<string | null>(null);

  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [viewport, setViewport] = useState<ViewportState>({ mode: 'auto', revision: 0 });

  const plotContainerRef = useRef<HTMLDivElement | null>(null);
  const searchFormRef = useRef<HTMLFormElement | null>(null);
  const hasPlottedRef = useRef<boolean>(false);
  const isMountedRef = useRef<boolean>(true);

  const mapRequestIdRef = useRef<number>(0);
  const highlightRequestIdRef = useRef<number>(0);
  const focusRequestIdRef = useRef<number>(0);
  const suggestRequestIdRef = useRef<number>(0);
  const extraCacheRef = useRef<Map<number, ArtistPoint>>(new Map());
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    const onMouseDown = (event: MouseEvent) => {
      if (searchFormRef.current && !searchFormRef.current.contains(event.target as Node)) {
        setDropdownOpen(false);
      }
    };
    document.addEventListener('mousedown', onMouseDown);
    return () => document.removeEventListener('mousedown', onMouseDown);
  }, []);

  const artistById = useMemo(() => {
    const map = new Map<number, ArtistPoint>(extraCacheRef.current);
    for (const pt of points) {
      map.set(pt.artist_id, pt);
    }
    for (const pt of highlightPoints) {
      map.set(pt.artist_id, pt);
    }
    if (selectedArtist) {
      map.set(selectedArtist.artist_id, selectedArtist);
    }
    return map;
  }, [points, highlightPoints, selectedArtist]);

  const pointsById = useMemo(() => {
    const map = new Map<number, ArtistPoint>();
    for (const pt of points) {
      map.set(pt.artist_id, pt);
    }
    return map;
  }, [points]);

  const dataBounds = useMemo(() => {
    if (points.length === 0) {
      return null;
    }
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const pt of points) {
      if (pt.x < minX) minX = pt.x;
      if (pt.x > maxX) maxX = pt.x;
      if (pt.y < minY) minY = pt.y;
      if (pt.y > maxY) maxY = pt.y;
    }
    return { minX, maxX, minY, maxY };
  }, [points]);

  const topSampleArtists = useMemo(() => {
    if (points.length === 0) return [];
    return [...points]
      .sort((a, b) => b.playlist_count - a.playlist_count)
      .slice(0, 5);
  }, [points]);

  const focusViewportOnArtist = useCallback(
    (artist: ArtistPoint) => {
      const spanX = dataBounds
        ? Math.max(1.2, (dataBounds.maxX - dataBounds.minX) * 0.08)
        : 2.5;
      const spanY = dataBounds
        ? Math.max(1.2, (dataBounds.maxY - dataBounds.minY) * 0.08)
        : 2.5;
      setViewport((prev) => ({
        mode: 'focused',
        xRange: [artist.x - spanX, artist.x + spanX],
        yRange: [artist.y - spanY, artist.y + spanY],
        revision: prev.revision + 1,
      }));
    },
    [dataBounds],
  );

  const handleResetView = useCallback(() => {
    setViewport((prev) => ({ mode: 'auto', revision: prev.revision + 1 }));
  }, []);

  // Load base UMAP scatter points via DuckDB-WASM
  useEffect(() => {
    const reqId = ++mapRequestIdRef.current;
    setLoading(true);
    setError(null);

    const limitArg = pointLimit === 'all' ? undefined : pointLimit;
    void fetchArtistMap(limitArg)
      .then((res) => {
        if (!isMountedRef.current || reqId !== mapRequestIdRef.current) {
          return;
        }
        setPoints(res.rows);
        setQueryLatencyMs(res.elapsedMs);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (!isMountedRef.current || reqId !== mapRequestIdRef.current) {
          return;
        }
        const message =
          err instanceof Error ? err.message : 'Failed to load artist UMAP projection.';
        setError(message);
        setLoading(false);
      });
  }, [pointLimit, reloadNonce]);

  // Debounced live artist name suggestions
  useEffect(() => {
    const trimmed = searchInput.trim();
    if (!dropdownOpen || trimmed.length < 2) {
      setSearchMatches([]);
      return;
    }

    const reqId = ++suggestRequestIdRef.current;
    const timer = window.setTimeout(() => {
      void searchArtistsByName(trimmed, 8)
        .then((rows) => {
          if (!isMountedRef.current || reqId !== suggestRequestIdRef.current) return;
          for (const pt of rows) {
            extraCacheRef.current.set(pt.artist_id, pt);
          }
          setSearchMatches(rows);
        })
        .catch(() => {
          if (!isMountedRef.current || reqId !== suggestRequestIdRef.current) return;
          setSearchMatches([]);
        });
    }, 180);

    return () => window.clearTimeout(timer);
  }, [searchInput, dropdownOpen]);

  // Resolve highlightedArtistIds
  useEffect(() => {
    const reqId = ++highlightRequestIdRef.current;
    const uniqueIds = Array.from(
      new Set(highlightedArtistIds.filter((id) => Number.isSafeInteger(id) && id >= 0)),
    );

    if (uniqueIds.length === 0) {
      setHighlightPoints([]);
      setHighlightsLoading(false);
      return;
    }

    const resolvedMap = new Map<number, ArtistPoint>();
    const missingIds: number[] = [];

    for (const id of uniqueIds) {
      const existing = pointsById.get(id) ?? extraCacheRef.current.get(id);
      if (existing) {
        resolvedMap.set(id, existing);
      } else {
        missingIds.push(id);
      }
    }

    if (missingIds.length === 0) {
      setHighlightPoints(
        uniqueIds
          .map((id) => resolvedMap.get(id))
          .filter((pt): pt is ArtistPoint => pt !== undefined),
      );
      setHighlightsLoading(false);
      return;
    }

    setHighlightsLoading(true);
    void fetchArtistsByIds(missingIds)
      .then((fetched) => {
        if (!isMountedRef.current || reqId !== highlightRequestIdRef.current) {
          return;
        }
        for (const pt of fetched) {
          extraCacheRef.current.set(pt.artist_id, pt);
          resolvedMap.set(pt.artist_id, pt);
        }
        setHighlightPoints(
          uniqueIds
            .map((id) => resolvedMap.get(id))
            .filter((pt): pt is ArtistPoint => pt !== undefined),
        );
        setHighlightsLoading(false);
      })
      .catch(() => {
        if (!isMountedRef.current || reqId !== highlightRequestIdRef.current) {
          return;
        }
        setHighlightPoints(
          uniqueIds
            .map((id) => resolvedMap.get(id))
            .filter((pt): pt is ArtistPoint => pt !== undefined),
        );
        setHighlightsLoading(false);
      });
  }, [highlightedArtistIds, pointsById]);

  const selectAndFocusArtist = useCallback(
    (artist: ArtistPoint, options?: { centerView?: boolean }) => {
      extraCacheRef.current.set(artist.artist_id, artist);
      setSelectedArtist(artist);
      setSearchError(null);
      setDropdownOpen(false);
      if (options?.centerView !== false) {
        focusViewportOnArtist(artist);
      }
    },
    [focusViewportOnArtist],
  );

  const locateArtistById = useCallback(
    async (artistId: number, options?: { centerView?: boolean }) => {
      const reqId = ++focusRequestIdRef.current;
      setSearchError(null);

      const localMatch =
        pointsById.get(artistId) ??
        extraCacheRef.current.get(artistId) ??
        highlightPoints.find((pt) => pt.artist_id === artistId);

      if (localMatch) {
        setSearchInput(localMatch.artist_name);
        selectAndFocusArtist(localMatch, options);
        return;
      }

      setSearchLoading(true);
      try {
        const fetched = await fetchArtistsByIds([artistId]);
        if (!isMountedRef.current || reqId !== focusRequestIdRef.current) {
          return;
        }
        setSearchLoading(false);
        const match = fetched[0];
        if (!match) {
          setSearchError(`Artist #${artistId} is below the UMAP min-playlists filter.`);
          return;
        }
        setSearchInput(match.artist_name);
        selectAndFocusArtist(match, options);
      } catch (err: unknown) {
        if (!isMountedRef.current || reqId !== focusRequestIdRef.current) {
          return;
        }
        setSearchLoading(false);
        setSearchError(
          err instanceof Error ? err.message : `Failed to locate artist #${artistId}.`,
        );
      }
    },
    [pointsById, highlightPoints, selectAndFocusArtist],
  );

  // Sync external focusedArtistId prop changes
  useEffect(() => {
    if (focusedArtistId === null || !Number.isSafeInteger(focusedArtistId)) {
      return;
    }
    void locateArtistById(focusedArtistId, { centerView: true });
  }, [focusedArtistId, locateArtistById]);

  const handleSearchSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const trimmed = searchInput.trim();
    if (!trimmed) {
      setSearchError('Enter an artist name or ID.');
      return;
    }

    setSearchError(null);
    setSearchLoading(true);
    try {
      const matches = await searchArtistsByName(trimmed, 8);
      if (!isMountedRef.current) return;
      setSearchLoading(false);

      if (matches.length === 0) {
        setSearchMatches([]);
        setDropdownOpen(false);
        setSearchError(`No mapped artist matched "${trimmed}".`);
        return;
      }

      for (const pt of matches) {
        extraCacheRef.current.set(pt.artist_id, pt);
      }
      setSearchMatches(matches);
      setSearchInput(matches[0].artist_name);
      selectAndFocusArtist(matches[0], { centerView: true });
    } catch (err: unknown) {
      if (!isMountedRef.current) return;
      setSearchLoading(false);
      setSearchError(err instanceof Error ? err.message : 'Artist search failed.');
    }
  };

  const handleCopy = useCallback((key: string, text: string) => {
    const markCopied = () => {
      setCopiedKey(key);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        if (isMountedRef.current) {
          setCopiedKey(null);
        }
      }, 1500);
    };

    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      void navigator.clipboard.writeText(text).then(markCopied).catch(() => undefined);
    }
  }, []);

  const handlePlotlyClickRef = useRef<(event: PlotMouseEvent) => void>(() => undefined);
  handlePlotlyClickRef.current = (event: PlotMouseEvent) => {
    const firstPoint = event.points?.[0];
    if (!firstPoint) return;
    const artistId = extractArtistIdFromDatum(firstPoint.customdata);
    if (artistId === null) return;
    const match = artistById.get(artistId);
    if (match) {
      setSelectedArtist(match);
      setSearchError(null);
    }
  };

  const traces = useMemo<Data[]>(() => {
    const result: Data[] = [];

    if (points.length > 0) {
      const markerSize = points.length > 50000 ? 3.5 : 4.5;
      result.push({
        type: 'scattergl',
        mode: 'markers',
        name: 'Artists',
        x: points.map((p) => p.x),
        y: points.map((p) => p.y),
        customdata: points.map(formatCustomData),
        hovertemplate:
          '<b>%{customdata[0]}</b><br>' +
          'Playlists: %{customdata[1]} · Tracks: %{customdata[2]}<br>' +
          'UMAP: (%{x:.2f}, %{y:.2f})<br>' +
          'Top tracks: %{customdata[3]}<extra></extra>',
        marker: {
          size: markerSize,
          opacity: 0.65,
          color: points.map((p) => Math.log10(Math.max(1, p.playlist_count))),
          colorscale: DARK_STUDIO_COLORSCALE,
          showscale: true,
          colorbar: {
            title: {
              text: 'log₁₀(playlists)',
              font: { color: '#94a3b8', size: 11 },
            },
            tickfont: { color: '#94a3b8', size: 10 },
            thickness: 12,
            len: 0.58,
            outlinewidth: 0,
            bgcolor: 'rgba(12, 15, 23, 0.55)',
          },
        },
      });
    }

    if (highlightPoints.length > 0) {
      result.push({
        type: 'scattergl',
        mode: 'markers',
        name: 'Highlighted Artists',
        x: highlightPoints.map((p) => p.x),
        y: highlightPoints.map((p) => p.y),
        customdata: highlightPoints.map(formatCustomData),
        hovertemplate:
          '<b>★ %{customdata[0]}</b><br>' +
          'Playlists: %{customdata[1]} · Tracks: %{customdata[2]}<br>' +
          'UMAP: (%{x:.2f}, %{y:.2f})<br>' +
          'Top tracks: %{customdata[3]}<extra></extra>',
        marker: {
          symbol: 'diamond',
          size: 12,
          color: '#f59e0b',
          opacity: 1,
          line: {
            color: '#ffffff',
            width: 2,
          },
        },
      });
    }

    if (selectedArtist) {
      result.push({
        type: 'scattergl',
        mode: 'markers',
        name: 'Selected Artist',
        x: [selectedArtist.x],
        y: [selectedArtist.y],
        customdata: [formatCustomData(selectedArtist)],
        hovertemplate:
          '<b>Focused · %{customdata[0]}</b><br>' +
          'Playlists: %{customdata[1]} · Tracks: %{customdata[2]}<br>' +
          'UMAP: (%{x:.2f}, %{y:.2f})<br>' +
          'Top tracks: %{customdata[3]}<extra></extra>',
        marker: {
          symbol: 'circle',
          size: 15,
          color: '#fb7185',
          opacity: 1,
          line: {
            color: '#ffffff',
            width: 2.5,
          },
        },
      });
    }

    return result;
  }, [points, highlightPoints, selectedArtist]);

  const layout = useMemo<Partial<Layout>>(() => {
    const uirevisionKey =
      viewport.mode === 'focused'
        ? `focus-${viewport.revision}`
        : `auto-${viewport.revision}`;

    return {
      paper_bgcolor: 'transparent',
      plot_bgcolor: '#0c0f17',
      margin: { t: 16, r: 16, b: 36, l: 42 },
      dragmode: 'pan',
      hovermode: 'closest',
      uirevision: uirevisionKey,
      hoverlabel: {
        bgcolor: '#121622',
        bordercolor: '#8b5cf6',
        font: {
          color: '#f1f5f9',
          family: 'Inter, -apple-system, BlinkMacSystemFont, sans-serif',
          size: 12,
        },
      },
      legend: {
        orientation: 'h',
        x: 0.01,
        y: 0.99,
        bgcolor: 'rgba(12, 15, 23, 0.72)',
        bordercolor: 'rgba(148, 163, 184, 0.16)',
        borderwidth: 1,
        font: { color: '#cbd5e1', size: 11 },
      },
      xaxis: {
        title: { text: 'UMAP-1', font: { color: '#64748b', size: 11 } },
        gridcolor: 'rgba(148, 163, 184, 0.08)',
        zerolinecolor: 'rgba(148, 163, 184, 0.15)',
        tickfont: { color: '#64748b', size: 10 },
        ...(viewport.mode === 'focused' && viewport.xRange
          ? { range: viewport.xRange, autorange: false }
          : { autorange: true }),
      },
      yaxis: {
        title: { text: 'UMAP-2', font: { color: '#64748b', size: 11 } },
        gridcolor: 'rgba(148, 163, 184, 0.08)',
        zerolinecolor: 'rgba(148, 163, 184, 0.15)',
        tickfont: { color: '#64748b', size: 10 },
        ...(viewport.mode === 'focused' && viewport.yRange
          ? { range: viewport.yRange, autorange: false }
          : { autorange: true }),
      },
    };
  }, [viewport]);

  const plotConfig = useMemo<Partial<Config>>(
    () => ({
      responsive: true,
      scrollZoom: true,
      displaylogo: false,
      modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
    }),
    [],
  );

  useEffect(() => {
    const el = plotContainerRef.current;
    if (!el || traces.length === 0) {
      return;
    }

    let cancelled = false;
    void Plotly.react(el, traces, layout, plotConfig).then(() => {
      if (cancelled) return;
      hasPlottedRef.current = true;
      const gd = el as unknown as PlotlyHTMLElement;
      if (typeof gd.removeAllListeners === 'function') {
        gd.removeAllListeners('plotly_click');
      }
      if (typeof gd.on === 'function') {
        gd.on('plotly_click', (evt: PlotMouseEvent) => {
          handlePlotlyClickRef.current(evt);
        });
      }
    });

    return () => {
      cancelled = true;
    };
  }, [traces, layout, plotConfig]);

  useEffect(() => {
    const el = plotContainerRef.current;
    if (!el) return;

    let rafId: number | null = null;
    const observer = new ResizeObserver(() => {
      if (!hasPlottedRef.current) return;
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
      }
      rafId = window.requestAnimationFrame(() => {
        const container = plotContainerRef.current;
        if (
          container &&
          hasPlottedRef.current &&
          container.clientWidth > 0 &&
          container.clientHeight > 0
        ) {
          try {
            void Plotly.Plots.resize(container);
          } catch {
            // Ignore resize calls during teardown
          }
        }
      });
    });

    observer.observe(el);

    return () => {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
      }
      observer.disconnect();
      hasPlottedRef.current = false;
      Plotly.purge(el);
    };
  }, []);

  const manifest = metrics?.artistUmapManifest;
  const totalArtists = manifest?.n_artists ?? DEFAULT_TOTAL_ARTISTS;
  const highlightedSet = useMemo(() => new Set(highlightedArtistIds), [highlightedArtistIds]);

  return (
    <section className="card artist-map-section" aria-label="Artist UMAP Map">
      {/* Header & Live Telemetry */}
      <div className="artist-map-header">
        <div className="artist-map-title-group">
          <div className="artist-map-title-row">
            <MapPin size={18} className="text-accent" />
            <h2 className="artist-map-title">Artist Latent Space (UMAP WebGL)</h2>
            {manifest && (
              <span className="badge badge-primary font-mono">
                <SlidersHorizontal size={11} />
                n_neighbors={manifest.umap_params.n_neighbors} · min_dist=
                {manifest.umap_params.min_dist} · metric={manifest.umap_params.metric}
              </span>
            )}
          </div>
          <p className="artist-map-subtitle">
            2D Item2Vec artist embedding colored by log₁₀(playlist_count). Pan, scroll-zoom, search
            any artist by name, or click a point to inspect top tracks.
          </p>
        </div>

        <div className="artist-map-telemetry">
          <span className="telemetry-pill">
            <Database size={12} className="text-accent" />
            {points.length.toLocaleString()} / {totalArtists.toLocaleString()} artists
          </span>
          <span className="telemetry-pill">
            DuckDB: {queryLatencyMs !== null ? `${queryLatencyMs.toFixed(1)} ms` : '—'}
          </span>
        </div>
      </div>

      {/* Controls Toolbar */}
      <div className="artist-map-controls">
        <div className="artist-map-control-group">
          <span className="artist-map-label">Sample Limit</span>
          <div className="artist-map-limit-pills" role="group" aria-label="Point limit selector">
            {LIMIT_OPTIONS.map((opt) => {
              const isAll = opt.value === 'all';
              const label = isAll ? `All ${totalArtists.toLocaleString()}` : opt.label;
              const isActive = pointLimit === opt.value;
              return (
                <button
                  key={String(opt.value)}
                  type="button"
                  disabled={loading}
                  className={`artist-map-limit-btn font-mono ${isActive ? 'is-active' : ''}`}
                  onClick={() => setPointLimit(opt.value)}
                >
                  {label}
                </button>
              );
            })}
          </div>
        </div>

        <div className="artist-map-control-group">
          <form
            ref={searchFormRef}
            className="artist-map-search-form"
            onSubmit={(e) => void handleSearchSubmit(e)}
          >
            <input
              type="text"
              className="input artist-map-search-input"
              placeholder="Search artist name or ID..."
              aria-label="Search artist by name or ID"
              value={searchInput}
              onFocus={() => setDropdownOpen(true)}
              onChange={(e) => {
                setSearchInput(e.target.value);
                setDropdownOpen(true);
                if (searchError) setSearchError(null);
              }}
            />
            <button type="submit" className="btn btn-primary" disabled={searchLoading}>
              {searchLoading ? <Loader2 size={14} className="artist-map-spin" /> : <Search size={14} />}
              Find
            </button>

            {dropdownOpen && searchMatches.length > 0 && (
              <div className="artist-map-search-dropdown" role="listbox" aria-label="Matching artists">
                {searchMatches.map((artist) => (
                  <button
                    key={artist.artist_id}
                    type="button"
                    className="artist-map-search-option"
                    onClick={() => {
                      setSearchInput(artist.artist_name);
                      selectAndFocusArtist(artist, { centerView: true });
                    }}
                  >
                    <span style={{ fontWeight: 600, fontSize: '0.82rem' }}>
                      {artist.artist_name}
                    </span>
                    <span className="text-muted font-mono" style={{ fontSize: '0.72rem' }}>
                      {artist.playlist_count.toLocaleString()} pl
                    </span>
                  </button>
                ))}
              </div>
            )}
          </form>

          <button
            type="button"
            className="btn btn-ghost"
            onClick={handleResetView}
            disabled={points.length === 0}
            title="Reset zoom and pan"
          >
            <RotateCcw size={14} />
            Reset View
          </button>

          {searchError && <span className="artist-map-search-feedback">{searchError}</span>}
        </div>
      </div>

      {/* Active Highlighted Artists Banner */}
      {highlightedArtistIds.length > 0 && (
        <div className="artist-map-highlight-bar">
          <div className="artist-map-highlight-chips">
            <span className="badge badge-surprise">
              <Sparkles size={12} />
              {highlightedArtistIds.length} Highlighted{' '}
              {highlightedArtistIds.length === 1 ? 'Artist' : 'Artists'}
              {highlightsLoading && ' (resolving...)'}
            </span>
            {highlightPoints.slice(0, 12).map((pt) => (
              <button
                key={pt.artist_id}
                type="button"
                className={`artist-map-chip-btn ${
                  selectedArtist?.artist_id === pt.artist_id ? 'is-selected' : ''
                }`}
                onClick={() => selectAndFocusArtist(pt, { centerView: true })}
              >
                {pt.artist_name}
              </button>
            ))}
            {highlightPoints.length > 12 && (
              <span className="text-muted font-mono" style={{ fontSize: '0.74rem' }}>
                +{highlightPoints.length - 12} more
              </span>
            )}
          </div>

          <button type="button" className="btn btn-ghost" onClick={onClearHighlights}>
            <X size={14} />
            Clear highlights
          </button>
        </div>
      )}

      {/* Main Workspace */}
      <div className="artist-map-workspace">
        <div className="artist-map-canvas-card">
          {loading && points.length > 0 && (
            <div className="artist-map-loading-badge font-mono">
              <Loader2 size={13} className="artist-map-spin" />
              Querying {pointLimit === 'all' ? 'all' : pointLimit.toLocaleString()} artists...
            </div>
          )}

          {loading && points.length === 0 && (
            <div className="artist-map-overlay">
              <div className="skeleton" style={{ width: 220, height: 18 }} />
              <Loader2 size={24} className="text-accent artist-map-spin" />
              <div className="text-secondary">
                Loading {pointLimit === 'all' ? 'all' : pointLimit.toLocaleString()} UMAP artist
                points via DuckDB-WASM...
              </div>
            </div>
          )}

          {!loading && error && (
            <div className="artist-map-overlay">
              <AlertTriangle size={26} className="text-error" />
              <strong className="text-primary">Unable to load Artist UMAP data</strong>
              <span className="text-secondary" style={{ maxWidth: 420 }}>
                {error}
              </span>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => setReloadNonce((n) => n + 1)}
              >
                Retry Query
              </button>
            </div>
          )}

          {!loading && !error && points.length === 0 && (
            <div className="artist-map-overlay">
              <MapPin size={24} className="text-muted" />
              <strong className="text-primary">No artist coordinates returned</strong>
              <span className="text-secondary">
                Check that <code>artist_umap.parquet</code> is available in the data directory.
              </span>
              <button
                type="button"
                className="btn"
                onClick={() => setReloadNonce((n) => n + 1)}
              >
                Reload
              </button>
            </div>
          )}

          <div ref={plotContainerRef} className="artist-map-plot" />
        </div>

        {/* Artist Inspector Panel */}
        <aside className="artist-map-inspector" aria-label="Artist Inspector">
          <div className="artist-map-inspector-header">
            <div style={{ minWidth: 0 }}>
              <div className="artist-map-label">Artist Inspector</div>
              <div
                style={{
                  fontSize: '1.08rem',
                  fontWeight: 700,
                  marginTop: '0.2rem',
                  color: 'var(--text-primary)',
                  wordBreak: 'break-word',
                }}
              >
                {selectedArtist ? selectedArtist.artist_name : 'No Artist Selected'}
              </div>
              {selectedArtist && (
                <div className="text-muted font-mono" style={{ fontSize: '0.73rem', marginTop: '0.15rem' }}>
                  ID #{selectedArtist.artist_id} · {selectedArtist.track_count.toLocaleString()} tracks
                </div>
              )}
            </div>
            {selectedArtist && highlightedSet.has(selectedArtist.artist_id) && (
              <span className="badge badge-surprise">
                <Sparkles size={11} />
                Highlighted
              </span>
            )}
          </div>

          {selectedArtist ? (
            <>
              <div className="artist-map-stat-grid">
                <div className="artist-map-stat-box">
                  <span className="artist-map-stat-label">Playlists</span>
                  <span className="artist-map-stat-value text-accent">
                    {selectedArtist.playlist_count.toLocaleString()}
                  </span>
                </div>
                <div className="artist-map-stat-box">
                  <span className="artist-map-stat-label">UMAP Coords</span>
                  <span className="artist-map-stat-value">
                    ({selectedArtist.x.toFixed(2)}, {selectedArtist.y.toFixed(2)})
                  </span>
                </div>
              </div>

              <button
                type="button"
                className="btn"
                onClick={() => focusViewportOnArtist(selectedArtist)}
              >
                <Crosshair size={14} />
                Center on Map
              </button>

              <div className="flex-col gap-xs">
                <div className="flex items-center justify-between">
                  <span className="artist-map-label">
                    Top Tracks ({selectedArtist.top_tracks.length})
                  </span>
                  {selectedArtist.top_tracks.length > 0 && (
                    <button
                      type="button"
                      className="btn btn-ghost"
                      style={{ padding: '0.15rem 0.45rem', fontSize: '0.73rem' }}
                      onClick={() =>
                        handleCopy('all-tracks', selectedArtist.top_tracks.join(', '))
                      }
                    >
                      {copiedKey === 'all-tracks' ? (
                        <>
                          <Check size={12} className="text-success" />
                          Copied
                        </>
                      ) : (
                        <>
                          <Copy size={12} />
                          Copy all
                        </>
                      )}
                    </button>
                  )}
                </div>

                {selectedArtist.top_tracks.length > 0 ? (
                  <div className="artist-map-tracks-list">
                    {selectedArtist.top_tracks.map((trackName, index) => {
                      const key = `track-${index}-${trackName}`;
                      const isCopied = copiedKey === key;
                      return (
                        <button
                          key={key}
                          type="button"
                          className="artist-map-track-item"
                          onClick={() => handleCopy(key, trackName)}
                          title="Click to copy track title"
                        >
                          <span
                            className="flex items-center gap-xs"
                            style={{
                              minWidth: 0,
                              overflow: 'hidden',
                              textOverflow: 'ellipsis',
                              whiteSpace: 'nowrap',
                              fontSize: '0.82rem',
                            }}
                          >
                            <Music2 size={13} className="text-accent" style={{ flexShrink: 0 }} />
                            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>
                              {trackName}
                            </span>
                          </span>
                          <span
                            className="flex items-center gap-xs text-muted"
                            style={{ fontSize: '0.73rem', flexShrink: 0 }}
                          >
                            {isCopied ? (
                              <>
                                <Check size={12} className="text-success" />
                                Copied
                              </>
                            ) : (
                              <>
                                <Copy size={12} />
                                Copy
                              </>
                            )}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                ) : (
                  <span className="text-muted" style={{ fontSize: '0.8rem' }}>
                    No top tracks recorded for this artist.
                  </span>
                )}
              </div>
            </>
          ) : (
            <div className="flex-col gap-sm">
              <p className="text-secondary" style={{ margin: 0, fontSize: '0.82rem' }}>
                Click any marker on the WebGL scatter plot, search an artist name above, or locate an
                artist from Recommendations or Serendipity to inspect its top tracks.
              </p>
              {topSampleArtists.length > 0 && (
                <div className="flex-col gap-xs">
                  <span className="artist-map-label">Most-Featured Artists</span>
                  <div className="artist-map-sample-list">
                    {topSampleArtists.map((artist) => (
                      <button
                        key={artist.artist_id}
                        type="button"
                        className="artist-map-track-item"
                        onClick={() => selectAndFocusArtist(artist, { centerView: true })}
                      >
                        <span style={{ fontWeight: 500, fontSize: '0.82rem' }}>
                          {artist.artist_name}
                        </span>
                        <span className="text-muted font-mono" style={{ fontSize: '0.74rem' }}>
                          {artist.playlist_count.toLocaleString()} pl
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* UMAP Manifest Telemetry */}
          <div className="artist-map-manifest-box">
            <span className="artist-map-label">UMAP Manifest</span>
            {manifest ? (
              <>
                <div className="artist-map-manifest-row">
                  <span className="text-muted">Mapped Artists / Tracks</span>
                  <span className="font-mono text-secondary">
                    {manifest.n_artists.toLocaleString()} /{' '}
                    {manifest.n_tracks_mapped.toLocaleString()}
                  </span>
                </div>
                <div className="artist-map-manifest-row">
                  <span className="text-muted">Min Playlists · Top N</span>
                  <span className="font-mono text-secondary">
                    {manifest.min_playlists} · {manifest.top_n_tracks}
                  </span>
                </div>
                <div className="artist-map-manifest-row">
                  <span className="text-muted">Params (k / dist / metric)</span>
                  <span className="font-mono text-secondary">
                    {manifest.umap_params.n_neighbors} / {manifest.umap_params.min_dist} /{' '}
                    {manifest.umap_params.metric}
                  </span>
                </div>
              </>
            ) : (
              <span className="text-muted" style={{ fontSize: '0.76rem' }}>
                Waiting for <code>artist_umap_manifest.json</code>...
              </span>
            )}
          </div>
        </aside>
      </div>
    </section>
  );
}
