export interface PlaylistSummary {
  pid: number;
  name: string;
  num_tracks: number;
  num_artists: number;
  num_followers: number;
  seed_tracks: string[];
}

export interface RecRow {
  pid: number;
  track_id: number;
  track_uri: string;
  track_name: string;
  artist_id: number;
  artist_name: string;
  album_name: string;
  duration_ms: number;
  score: number;
  rank: number;
}

export interface SurpriseRow {
  pid: number;
  track_id: number;
  track_uri: string;
  track_name: string;
  artist_id: number;
  artist_name: string;
  album_name: string;
  duration_ms: number;
  score: number;
  relevance: number;
  novelty: number;
  diversity: number;
  rank: number;
  is_new_artist: boolean;
  is_novel: boolean;
  is_relevant: boolean;
  is_serendipitous: boolean;
}

export interface ArtistPoint {
  artist_id: number;
  artist_uri: string;
  artist_name: string;
  x: number;
  y: number;
  playlist_count: number;
  track_count: number;
  top_tracks: string[];
}

export interface QueryResult<T> {
  rows: T[];
  elapsedMs: number;
  sourceUrl: string;
  shard?: string;
}

export interface ArtistUmapManifest {
  n_artists: number;
  n_tracks_mapped: number;
  min_playlists: number;
  top_n_tracks: number;
  umap_params: {
    n_neighbors: number;
    min_dist: number;
    metric: string;
    seed: number;
  };
  elapsed_sec: number;
  timestamp: string;
}

export interface RecsManifest {
  n_playlists: number;
  n_recs: number;
  n_partitions: number;
  partition_key: string;
  n_partitions_requested: number;
  total_bytes: number;
  top_k: number;
  min_tracks: number;
  elapsed_sec: number;
  timestamp: string;
}

export interface SurpriseManifest {
  n_playlists: number;
  n_recs: number;
  n_partitions: number;
  partition_key: string;
  n_partitions_requested: number;
  total_bytes: number;
  top_k: number;
  candidate_pool: number;
  content_space: string;
  weights: {
    alpha: number;
    beta: number;
    gamma: number;
  };
  elapsed_sec: number;
  timestamp: string;
}

export interface Item2VecMetrics {
  dataset: string;
  model: string;
  hyperparams: {
    dim: number;
    window: number;
    epochs: number;
    min_count: number;
    sg: number;
    negative: number;
  };
  vocab_size: number;
  train_playlists: number;
  train_time_sec: number;
  metrics: {
    r_precision: number;
    p10: number;
    r10: number;
    ndcg10: number;
    eval_playlists: number;
  };
  split: {
    train_ratio: number;
    split_ts: number;
    train_playlists: number;
    min_eval_len: number;
  };
  timestamp: string;
}

export interface SurpriseValidationAt10 {
  r_precision: number;
  precision_at_10: number;
  recall_at_10: number;
  ndcg_at_10: number;
  novelty_at_10: number;
  diversity_at_10: number;
  new_artist_rate_at_10: number;
  serendipity_at_10: number;
  unexpected_hit_rate_at_10: number;
  predicted_serendipity_at_10: number;
}

export interface SurpriseValidationAt20 {
  r_precision: number;
  precision_at_20: number;
  recall_at_20: number;
  ndcg_at_20: number;
  novelty_at_20: number;
  diversity_at_20: number;
  new_artist_rate_at_20: number;
  serendipity_at_20: number;
  unexpected_hit_rate_at_20: number;
  predicted_serendipity_at_20: number;
}

export interface SurpriseMetrics {
  novelty_at_k: number;
  serendipity_at_k: number;
  predicted_serendipity_at_k: number;
  precision_at_k: number;
  recall_at_k: number;
  ndcg_at_k: number;
  diversity_at_k: number;
  new_artist_rate_at_k: number;
  unexpected_hit_rate_at_k: number;
  k: number;
  eval_playlists: number;
  content_space: string;
  validation: {
    at_10: {
      baseline: SurpriseValidationAt10;
      surprise: SurpriseValidationAt10;
    };
    at_20: {
      baseline: SurpriseValidationAt20;
      surprise: SurpriseValidationAt20;
    };
  };
  split: {
    split_ts: number;
    min_eval_len: number;
  };
  weights: {
    alpha: number;
    beta: number;
    gamma: number;
  };
  candidate_pool: number;
  n_playlists: number;
  elapsed_sec: number;
  timestamp: string;
}

export interface MetricsBundle {
  artistUmapManifest: ArtistUmapManifest;
  recsManifest: RecsManifest;
  surpriseManifest: SurpriseManifest;
  item2vecMetrics: Item2VecMetrics;
  surpriseMetrics: SurpriseMetrics;
}

export interface RecosProps {
  pid: number;
  playlist: PlaylistSummary | null;
  metrics: MetricsBundle | null;
  onPickRandomPlaylist: () => void;
  onJumpToSurprise: () => void;
  onLocateArtist: (artistId: number) => void;
}

export interface SurpriseProps {
  pid: number;
  playlist: PlaylistSummary | null;
  metrics: MetricsBundle | null;
  onPickRandomPlaylist: () => void;
  onLocateArtist: (artistId: number) => void;
  onLocateAllArtists: (artistIds: number[]) => void;
}

export interface ArtistMapProps {
  highlightedArtistIds: number[];
  focusedArtistId: number | null;
  onClearHighlights: () => void;
  metrics: MetricsBundle | null;
}
