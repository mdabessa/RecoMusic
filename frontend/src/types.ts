export interface RecRow {
  user_id: number;
  item_id: number;
  score: number;
  rank: number;
}

export interface SurpriseRow {
  user_id: number;
  item_id: number;
  artist_id: number;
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
  x: number;
  y: number;
  play_count: number;
  top_tracks: number[];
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
  min_plays: number;
  top_n_tracks: number;
  umap_params: {
    n_neighbors: number;
    min_dist: number;
    metric: string;
    seed: number;
  };
  timestamp: string;
}

export interface RecsManifest {
  n_users: number;
  n_recs: number;
  n_partitions: number;
  partition_key: string;
  n_partitions_requested: number;
  total_bytes: number;
  timestamp: string;
}

export interface SurpriseManifest {
  n_users: number;
  n_recs: number;
  n_partitions: number;
  partition_key: string;
  n_partitions_requested: number;
  total_bytes: number;
  top_k: number;
  candidate_pool: number;
  weights: {
    alpha: number;
    beta: number;
    gamma: number;
  };
  elapsed_sec: number;
  timestamp: string;
}

export interface Item2VecMetrics {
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
  train_time_sec: number;
  metrics: {
    p10: number;
    r10: number;
    ndcg10: number;
    eval_users_sampled: number;
  };
  timestamp: string;
}

export interface SurpriseValidationAt10 {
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
  eval_users: number;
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
    train_ts: number;
    test_ts: number;
    min_train_len: number;
  };
  weights: {
    alpha: number;
    beta: number;
    gamma: number;
  };
  candidate_pool: number;
  n_users: number;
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
  userId: number;
  metrics: MetricsBundle | null;
  onPickRandomUser: () => void;
  onJumpToSurprise: () => void;
}

export interface SurpriseProps {
  userId: number;
  metrics: MetricsBundle | null;
  onPickRandomUser: () => void;
  onLocateArtist: (artistId: number) => void;
  onLocateAllArtists: (artistIds: number[]) => void;
}

export interface ArtistMapProps {
  highlightedArtistIds: number[];
  focusedArtistId: number | null;
  onClearHighlights: () => void;
  metrics: MetricsBundle | null;
}
