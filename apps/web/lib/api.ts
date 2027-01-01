import type { LeaderboardCard, LeaderboardSettings } from "@/lib/clubSite";

export type ClubSummary = {
  id: string;
  slug: string;
  name: string;
  tagline?: string | null;
  support_email?: string | null;
  public_base_url?: string | null;
  logo_url?: string | null;
  primary_color?: string | null;
  is_active?: boolean | null;
};

export type LeaderboardTeamMember = { player_id: string | number; player_name: string };

export type LeaderboardEntry = {
  stat_place?: number;
  rank_delta?: number;
  rank_debut?: boolean;
  board_position?: number;
  rating_trend_jupr?: number[];
  rank?: number | null;
  rank_position?: number | null;
  club_id?: string;
  league_name?: string | null;
  player_id?: string | number | null;
  player_name: string;
  team_key?: string;
  team_members?: [LeaderboardTeamMember, LeaderboardTeamMember];
  rating?: number | null;
  rating_jupr?: number | null;
  starting_rating?: number | null;
  starting_rating_jupr?: number | null;
  rating_gain_jupr?: number | null;
  gap_jupr?: number | null;
  wins?: number | null;
  losses?: number | null;
  matches_played?: number | null;
  win_pct?: number | null;
  is_active?: boolean | null;
  qualified?: boolean | null;
  min_games?: number | null;
  badges?: LeaderboardBadge[];
  badge_count?: number;
  updated_at?: string | null;
  metric_value?: number | null;
  metric_display?: string | null;
  metric_sample?: number | null;
  expected_wins?: number | null;
  actual_wins?: number | null;
  upset_opponents?: LeaderboardTeamMember[];
  upset_score_for?: number | null;
  upset_score_against?: number | null;
  upset_date?: string | null;
  close_games?: number | null;
  close_wins?: number | null;
};

export type LeaderboardBadge = {
  badge_id: string;
  name: string;
  prestige?: number | null;
  category?: string | null;
  icon_key?: string | null;
  rarity?: string | null;
  earned_at?: string | null;
};

export type LeaderboardScope = {
  name: string;
  label: string;
  min_games: number;
};

export type LeaderboardResponse = {
  first_active_league?: string | null;
  movement?: { basis: "start" } | { basis: "day"; date: string } | null;
  podium?: LeaderboardEntry[];
  podium_count?: number;
  podium_ties?: { player_id: string | number; player_name: string }[];
  player_options?: { player_id: string | number; player_name: string; rank: number }[];
  club: { id: string; slug: string; name: string };
  scopes: LeaderboardScope[];
  selected_scope: string;
  scope: LeaderboardScope;
  filters: {
    league_view: "active" | "past";
    status: "active" | "inactive" | "all";
    search: string;
    sort: string;
  };
  summary: {
    ranked_players: number;
    active_players: number;
    inactive_players: number;
    leaderboard_scopes: number;
    filtered_players: number;
  };
  leaderboard: LeaderboardEntry[];
  stat_ranking?: {
    key: string;
    entries: LeaderboardEntry[];
    total_qualified: number;
    minimum: number;
    minimum_metric: string;
    min_games?: number;
    pagination: { total: number; offset: number; limit: number; has_more: boolean };
  };
  badges_available?: boolean;
  snapshot?: LeaderboardEntry | null;
  leaderboard_settings?: LeaderboardSettings;
  period?: {
    id: string | null;
    name: string;
    start_date: string | null;
    end_date: string | null;
    timezone: string | null;
  };
  highlights: Partial<Record<LeaderboardCard, LeaderboardEntry[]>>;
  pagination: { total: number; offset: number; limit: number; has_more: boolean };
};

export type PublicPlayer = {
  id: string | number;
  name: string;
  display_name?: string;
  rating?: number | null;
  rating_jupr?: number | null;
  starting_rating?: number | null;
  starting_rating_jupr?: number | null;
  wins?: number | null;
  losses?: number | null;
  matches_played?: number | null;
  singles_rating?: number | null;
  singles_rating_jupr?: number | null;
  singles_wins?: number | null;
  singles_losses?: number | null;
  singles_matches_played?: number | null;
  singles_last_game_at?: string | null;
  is_active?: boolean | null;
  last_game_at?: string | null;
};

export type PublicLeagueRating = {
  id?: string | number | null;
  league_name?: string | null;
  rating?: number | null;
  rating_jupr?: number | null;
  starting_rating?: number | null;
  starting_rating_jupr?: number | null;
  rating_gain_jupr?: number | null;
  wins?: number | null;
  losses?: number | null;
  matches_played?: number | null;
  is_active?: boolean | null;
};

export type PublicMatchPlayer = { id: string | number; name: string };

export type PublicRatingSnapshotEntry = {
  player_id?: string | number | null;
  start_rating?: number | null;
  end_rating?: number | null;
};

export type PublicMatch = {
  team_results?: { tournament_id: string; draw_id: string };
  id?: string | number | null;
  club_id?: string | null;
  date?: string | null;
  league?: string | null;
  week_tag?: string | null;
  match_type?: string | null;
  match_format?: string | null;
  match_format_label?: string | null;
  rating_scope?: string | null;
  context_type?: string | null;
  team_1: PublicMatchPlayer[];
  team_2: PublicMatchPlayer[];
  score_t1?: number | null;
  score_t2?: number | null;
  winner?: string | null;
  elo_delta?: number | null;
  player_result?: "win" | "loss" | null;
  player_rating_before_jupr?: number | null;
  player_rating_after_jupr?: number | null;
  player_rating_delta_jupr?: number | null;
  rating_snapshot?: {
    team_1: PublicRatingSnapshotEntry[];
    team_2: PublicRatingSnapshotEntry[];
  };
};

export type PlayersResponse = {
  club: { id: string; slug: string; name: string };
  players: PublicPlayer[];
  filters?: { search: string; status: "active" | "inactive" | "all"; sort: string };
  summary?: { public_players: number; active_players: number; inactive_players: number; filtered_players: number };
  pagination?: { total: number; limit: number; offset: number; has_more: boolean };
};

export type PublicRatingHistoryPoint = {
  match_number: number;
  match_id?: string | number | null;
  date?: string | null;
  league?: string | null;
  match_type?: string | null;
  match_format: "doubles" | "singles";
  match_format_label: string;
  result?: "win" | "loss" | null;
  rating_before_jupr?: number | null;
  rating_after_jupr?: number | null;
  rating_delta_jupr?: number | null;
};

export type PublicRatingBreakdown = {
  format: "doubles" | "singles";
  label: string;
  matches: number;
  wins: number;
  losses: number;
  win_pct?: number | null;
  rating_delta_jupr?: number | null;
};

export type PublicBadgeAward = {
  badge_id: string;
  name: string;
  category: string;
  prestige: number;
  rarity?: string | null;
  icon_key?: string | null;
  description?: string | null;
  requirements?: string | null;
  count: number;
  last_earned_at?: string | null;
  achievements?: { id: string; earned_at?: string | null; detail?: string | null }[];
};

export type PublicTrophy = {
  badge_id: string;
  title: string;
  placement?: number | null;
  context_type?: string | null;
  context_label?: string | null;
  recipient?: string;
  division?: string;
  earned_at?: string | null;
  results_href?: string;
  award_key?: string;
};

export type PublicRelationship = {
  player_id: string | number;
  player_name: string;
  matches: number;
  wins: number;
  losses: number;
  win_pct?: number | null;
  balance?: number | null;
};

export type PublicSocialProjection = {
  available: boolean;
  identity: { linked: boolean; label: string };
  summary?: { events: number; matches: number; wins: number; losses: number; score_diff: number; last_appearance?: string | null } | null;
  skill_breakdown: Array<{ label: string; events: number; matches: number; wins: number; losses: number; score_diff: number }>;
  recent_events: Array<{ date?: string | null; name: string; event_type: string; skill_labels: string[]; matches: number; wins: number; losses: number; score_diff: number }>;
};

export type PlayerProfileResponse = {
  club: { id: string; slug: string; name: string };
  player: PublicPlayer;
  identity: { display_name: string; public_name_policy: "public_display_name"; verification_status: "enabled" | "pending" | "available" };
  verified_updates: { status: "enabled" | "pending" | "available"; can_request: boolean };
  rating_summary: {
    current_rating_jupr?: number | null;
    current_singles_rating_jupr?: number | null;
    starting_rating_jupr?: number | null;
    highest_rating_jupr?: number | null;
    lowest_rating_jupr?: number | null;
    last_10_record: string;
    last_10_delta_jupr?: number | null;
    current_streak?: string | null;
  };
  rating_breakdowns: PublicRatingBreakdown[];
  rating_history: PublicRatingHistoryPoint[];
  league_ratings: PublicLeagueRating[];
  awards: { badge_count: number; badge_award_count: number; trophy_count?: number; prestige_total: number; badges: PublicBadgeAward[]; trophies: PublicTrophy[] };
  relationships: { best_partner?: PublicRelationship | null; rival?: PublicRelationship | null; partners: PublicRelationship[]; rivals: PublicRelationship[] };
  social: PublicSocialProjection;
  recent_matches: PublicMatch[];
  match_history: PublicMatch[];
  history: { total_matches: number; recent_limit: number; history_limit: number; has_more: boolean; filtered_matches?: number; history_offset?: number; league?: string | null; leagues?: string[] };
};

export type MatchesResponse = {
  club: { id: string; slug: string; name: string };
  matches: PublicMatch[];
};

export type MatchDetailResponse = {
  club: { id: string; slug: string; name: string };
  match: PublicMatch;
};

export type PublicLiveMatch = {
  id: string;
  round_number: number;
  court_number?: number | null;
  mini_round_number?: number | null;
  slot?: number | null;
  label: string;
  team_a: string[];
  team_b: string[];
  score_a?: number | null;
  score_b?: number | null;
  is_scored?: boolean;
  winner?: string | null;
};

export type PublicLiveRound = {
  number: number;
  matches: PublicLiveMatch[];
  courts?: Array<{ court_number: number; size?: number | null; matches: PublicLiveMatch[] }>;
};

export type PublicLiveSessionSummary = {
  session_key: string;
  title: string;
  status: string;
  version: number;
  live_mode?: "quick" | "club_social" | string;
  event_type?: string | null;
  current_round?: number | null;
  has_event?: boolean;
  created_at?: string | null;
  updated_at?: string | null;
  last_seen_at?: string | null;
  expires_at?: string | null;
  completed_at?: string | null;
};

export type PublicLiveSessionDetail = PublicLiveSessionSummary & {
  rounds: PublicLiveRound[];
  standings: Array<Record<string, string | number | boolean | null>>;
  participants: Array<{ id: string; name: string; player_id?: string | number | null }>;
  substitutions: Array<{
    id: string;
    scope: string;
    round_number?: number | null;
    match_id?: string | null;
    original_participant_id: string;
    original_player_name: string;
    substitute_name: string;
    affected_match_ids: string[];
  }>;
  social?: { enabled: boolean; skill_levels: string[]; submission_status?: string | null };
  bracket?: { champion?: string | null; rows: Array<Record<string, string | number | boolean | null>> } | null;
  court_standings?: Array<Record<string, unknown>>;
};

export type LiveSessionsResponse = {
  club: { id: string; slug: string; name: string };
  sessions: PublicLiveSessionSummary[];
  write_enabled: boolean;
  write_fallback_url?: string | null;
};

export type LiveSessionDetailResponse = {
  club: { id: string; slug: string; name: string };
  session: PublicLiveSessionDetail;
};

export type MatchExplorerContextResponse = {
  club: { id: string; slug: string; name: string };
  contexts: string[];
};

export type MatchExplorerPlayer = {
  id: string | number;
  name: string;
  overall_rating: number;
  overall_jupr?: number | null;
  context_rating: number;
  context_jupr?: number | null;
};

export type MatchExplorerScoreTo11 = {
  you: number;
  opponents: number;
  label: string;
};

export type MatchExplorerImpactPoint = {
  score_share: number;
  score_to_11: MatchExplorerScoreTo11;
  you_team_elo: number;
  opponent_team_elo: number;
  you_team_jupr: number;
  opponent_team_jupr: number;
};

export type MatchExplorerPlayerImpact = {
  role: "You" | "Partner" | "Opponent 1" | "Opponent 2";
  player: MatchExplorerPlayer;
  current_rating: number;
  current_jupr: number;
  projected_rating: number;
  projected_jupr: number;
  delta_elo: number;
  delta_jupr: number;
};

export type MatchExplorerPreview = {
  context: { name: string; k_factor: number };
  teams: {
    you: { average_rating: number; average_jupr?: number | null; players: MatchExplorerPlayer[] };
    opponents: { average_rating: number; average_jupr?: number | null; players: MatchExplorerPlayer[] };
  };
  expected: { you: number; opponents: number; label: string; score_to_11: MatchExplorerScoreTo11 };
  score: {
    you: number;
    opponents: number;
    you_share?: number | null;
    opponents_share?: number | null;
    beat_expectation_pp?: number | null;
    score_to_11?: MatchExplorerScoreTo11 | null;
  };
  rating_delta: {
    you_team_elo: number;
    opponent_team_elo: number;
    you_team_jupr?: number | null;
    opponent_team_jupr?: number | null;
  };
  impact_chart: {
    points: MatchExplorerImpactPoint[];
    score_ticks: Array<{ score_share: number; score_to_11: MatchExplorerScoreTo11 }>;
    expected_marker: { score_share: number; score_to_11: MatchExplorerScoreTo11 };
    selected_marker?: {
      score_share: number;
      score_to_11?: MatchExplorerScoreTo11 | null;
      you_team_elo: number;
      you_team_jupr: number;
    } | null;
  };
  player_impacts: MatchExplorerPlayerImpact[];
};

export type MatchExplorerPreviewResponse = {
  club: { id: string; slug: string; name: string };
  preview: MatchExplorerPreview;
};

export type LeagueResultsLeague = {
  name: string;
  league_type?: string | null;
  match_format?: "doubles" | "singles" | string | null;
  min_games?: number | null;
  k_factor?: number | null;
  start_week?: number | null;
  end_week?: number | null;
  num_weeks?: number | null;
};

export type LeagueAwardProgressRow = {
  category_key: string;
  category_label: string;
  recipient_type?: "player" | "team" | string;
  player_id?: string | number | null;
  team_id?: string | null;
  recipient_name?: string | null;
  metric_value?: number | null;
  metric_display?: string | null;
  rank?: number | null;
  is_co_winner?: boolean | null;
  min_games?: number | null;
  minimum_metric?: string | null;
  team_members?: LeaderboardTeamMember[];
  metric_sample?: number | null;
  wins?: number | null;
  losses?: number | null;
  games?: number | null;
};

export type LeagueAwardRace = {
  category_key: string;
  category_label: string;
  recipient_type?: "player" | "team" | string | null;
  min_games?: number | null;
  minimum_metric?: string | null;
  eligible_count?: number | null;
  entries: LeagueAwardProgressRow[];
};

export type LeagueAwardProgress = {
  rain_game_credits?: Record<string, number>;
  finalized?: boolean;
  frozen_at?: string | null;
  unavailable_categories?: string[];
  awards: LeagueAwardProgressRow[];
  award_count: number;
  races?: LeagueAwardRace[];
  race_count?: number;
};

export function normalizeLeagueAwardProgress(
  progress?: Partial<LeagueAwardProgress> | null
): LeagueAwardProgress {
  const awards = Array.isArray(progress?.awards) ? progress.awards : [];
  const normalized: LeagueAwardProgress = {
    awards,
    award_count:
      typeof progress?.award_count === "number"
        ? progress.award_count
        : awards.length
  };
  if (progress?.rain_game_credits && typeof progress.rain_game_credits === "object" && !Array.isArray(progress.rain_game_credits)) {
    normalized.rain_game_credits = progress.rain_game_credits;
  }
  if (Array.isArray(progress?.races)) {
    normalized.races = progress.races;
    normalized.race_count =
      typeof progress.race_count === "number"
        ? progress.race_count
        : progress.races.length;
  }
  if (typeof progress?.finalized === "boolean") {
    normalized.finalized = progress.finalized;
  }
  const frozenAt = progress?.frozen_at;
  if (typeof frozenAt === "string" || frozenAt === null) {
    normalized.frozen_at = frozenAt;
  }
  if (Array.isArray(progress?.unavailable_categories)) {
    normalized.unavailable_categories = progress.unavailable_categories;
  }
  return normalized;
}

export type LeagueResultsStanding = {
  rain_game_credit?: number;
  rank?: number | null;
  player_id: string | number;
  player_name: string;
  rating?: number | null;
  rating_jupr?: number | null;
  wins?: number | null;
  losses?: number | null;
  matches_played?: number | null;
  win_pct?: number | null;
  rating_delta_jupr?: number | null;
};

export type LeagueResultsStatRow = {
  week_num?: number | null;
  player_id: string | number;
  player_name: string;
  games?: number | null;
  wins?: number | null;
  losses?: number | null;
  win_pct?: number | null;
  rating_jupr?: number | null;
  rating_delta_jupr?: number | null;
  rank?: number | null;
  prev_rank?: number | null;
  rank_delta?: number | null;
};

export type LeagueResultsHighlights = {
  scope?: "week" | "season" | string | null;
  week_num?: number | null;
  min_games?: number | null;
  biggest_climbers: LeagueResultsStatRow[];
  best_win_pct: LeagueResultsStatRow[];
  most_active: LeagueResultsStatRow[];
};

export type LeagueResultsPlayerOption = {
  player_id: string | number;
  player_name: string;
};

export type LeagueResultsPlayerSummary = LeagueResultsStatRow & {
  rating_jupr?: number | null;
  rank?: number | null;
};

export type LeagueResultsRecentMatch = {
  match_id: string | number;
  date?: string | null;
  week_num?: number | null;
  week_label?: string | null;
  partner?: LeagueResultsPlayerOption | null;
  opponents: LeagueResultsPlayerOption[];
  result: "W" | "L" | "D" | string;
  score_for: number;
  score_against: number;
  rating_delta_jupr?: number | null;
};

export type LeagueResultsResponse = {
  club: { id: string; slug: string; name: string };
  leagues: LeagueResultsLeague[];
  past_leagues: LeagueResultsLeague[];
  selected_league?: string | null;
  league?: LeagueResultsLeague | null;
  standings: LeagueResultsStanding[];
  weeks: Array<{ week_num: number; week_label: string; has_results?: boolean | null }>;
  selected_week?: number | null;
  weekly_results: LeagueResultsStatRow[];
  cumulative: LeagueResultsStatRow[];
  players: LeagueResultsPlayerOption[];
  selected_player_id?: string | number | null;
  player_summary?: LeagueResultsPlayerSummary | null;
  player_weekly: LeagueResultsStatRow[];
  recent_matches: LeagueResultsRecentMatch[];
  weekly_stat_rankings?: Record<string, {
    key: string;
    title: string;
    qualification: string;
    entries: Array<{ rank: number; player_id: string | number; player_name: string; metric_value: number; metric_display: string; metric_sample: number; detail?: string }>;
    total_qualified: number;
  }>;
  season_stat_rankings?: Record<string, {
    key: string;
    title: string;
    qualification: string;
    entries: Array<{ rank: number; player_id: string | number; player_name: string; metric_value: number; metric_display: string; metric_sample: number; detail?: string }>;
    total_qualified: number;
  }>;
  weekly_highlights: LeagueResultsHighlights;
  weekly_highlight_selection?: import("@/lib/leagueWeeklyHighlights").WeeklyHighlightSelection;
  season_highlights: LeagueResultsHighlights;
  highlights: LeagueResultsHighlights;
  award_progress: LeagueAwardProgress;
};

type LeagueResultsWireResponse = Omit<
  LeagueResultsResponse,
  "past_leagues" | "award_progress"
> & {
  past_leagues?: LeagueResultsLeague[] | null;
  award_progress?: Partial<LeagueAwardProgress> | null;
};

type ApiResult<T> = { data: T | null; error: string | null };

function baseUrl(): string | null {
  return process.env.JUPR_API_BASE_URL || process.env.NEXT_PUBLIC_JUPR_API_BASE_URL || null;
}

const PUBLIC_LOAD_ERROR = "We couldn't load this information. Please try again.";

async function apiErrorMessage(_response: Response): Promise<string> {
  return PUBLIC_LOAD_ERROR;
}

async function fetchJson<T>(path: string, options: { noStore?: boolean } = {}): Promise<ApiResult<T>> {
  const apiBase = baseUrl();
  if (!apiBase) return { data: null, error: PUBLIC_LOAD_ERROR };
  const url = `${apiBase.replace(/\/$/, "")}${path}`;
  try {
    const response = await fetch(url, options.noStore ? { cache: "no-store" } : { next: { revalidate: 60 } });
    if (!response.ok) return { data: null, error: await apiErrorMessage(response) };
    return { data: (await response.json()) as T, error: null };
  } catch {
    return { data: null, error: PUBLIC_LOAD_ERROR };
  }
}

export async function getClub(clubSlug: string): Promise<ApiResult<ClubSummary>> {
  return fetchJson<ClubSummary>(`/clubs/${clubSlug}`);
}

export type LeaderboardRequest = {
  stat?: string | null;
  leagueName?: string | null;
  leagueView?: "active" | "past";
  status?: "active" | "inactive" | "all";
  search?: string | null;
  sort?: "rank" | "rating" | "matches" | "win_pct" | "gain" | "wins" | "name";
  playerId?: string | number | null;
  season?: string | null;
  limit?: number;
  offset?: number;
};

type StandingsSort = NonNullable<LeaderboardRequest["sort"]>;

function matchesStandingsSort(data: LeaderboardResponse, sort: StandingsSort): boolean {
  if (data?.filters?.sort !== sort || !Array.isArray(data.leaderboard)) return false;
  if (sort === "rank" || sort === "name") return true;
  const field = {
    rating: "rating_jupr", matches: "matches_played", win_pct: "win_pct",
    wins: "wins", gain: "rating_gain_jupr",
  } as const;
  // Earlier responses used standings order for Wins and omitted statistic
  // places. Only the API can place a player across pages, ties and searches.
  const hasPlace = (row: LeaderboardEntry) =>
    row[field[sort]] == null || (sort !== "rating" && row.matches_played === 0) ||
    (Number.isInteger(row.stat_place) && Number(row.stat_place) > 0);
  return data.leaderboard.every(hasPlace) && (!data.snapshot || hasPlace(data.snapshot)) &&
    (data.podium ?? []).every(hasPlace);
}

async function readStandings(path: string, sort: StandingsSort): Promise<ApiResult<LeaderboardResponse>> {
  const apiBase = baseUrl();
  const failure = { data: null, error: PUBLIC_LOAD_ERROR };
  if (!apiBase) return failure;
  const url = `${apiBase.replace(/\/$/, "")}${path}`;
  // Keep ordinary reads cached. A fresh signal and no-store bypass both
  // render-pass memoization and the shared cache for the single recovery GET.
  for (const retry of [false, true]) {
    try {
      const response = await fetch(url, {
        // Keep the new projection separate from pre-upgrade cache entries.
        headers: { "X-PCS-Leaderboard": "stat-places-v1" },
        signal: AbortSignal.timeout(15_000),
        ...(retry ? { cache: "no-store" } : { next: { revalidate: 60 } }),
      });
      if (response.ok) {
        const data: LeaderboardResponse = await response.json();
        if (matchesStandingsSort(data, sort)) return { data, error: null };
      } else {
        if (retry || ![408, 500, 502, 503, 504].includes(response.status)) return failure;
        // The statistics worker pool asks for five seconds when busy.
        const wait = Number(response.headers.get("Retry-After") ?? "0.25");
        if (!Number.isFinite(wait) || wait < 0 || wait > 5) return failure;
        await new Promise(resolve => setTimeout(resolve, wait * 1000));
      }
    } catch {
      // A dropped connection or incomplete JSON can also recover once.
    }
  }
  return failure;
}

export async function getClubLeaderboard(
  clubSlug: string,
  options: LeaderboardRequest = {}
): Promise<ApiResult<LeaderboardResponse>> {
  const params = new URLSearchParams();
  if (options.stat) params.set("stat", options.stat);
  if (options.leagueName) params.set("league_name", String(options.leagueName));
  if (options.leagueView) params.set("league_view", options.leagueView);
  if (options.status) params.set("status", options.status);
  if (options.search) params.set("q", String(options.search));
  if (options.sort) params.set("sort", options.sort);
  if (options.playerId != null && String(options.playerId).trim()) params.set("player_id", String(options.playerId));
  if (options.season) params.set("season", options.season);
  if (options.limit != null) params.set("limit", String(options.limit));
  if (options.offset != null) params.set("offset", String(options.offset));
  const query = params.toString();
  const path = `/clubs/${clubSlug}/leaderboards${query ? `?${query}` : ""}`;
  if (options.sort && !options.stat) return readStandings(path, options.sort);
  return fetchJson<LeaderboardResponse>(path);
}

export async function getClubPlayers(
  clubSlug: string,
  filters: { q?: string | null; status?: "active" | "inactive" | "all" | null; sort?: string | null; limit?: number | null; offset?: number | null; noStore?: boolean } = {}
): Promise<ApiResult<PlayersResponse>> {
  const params = new URLSearchParams();
  if (filters.q) params.set("q", filters.q);
  if (filters.status) params.set("status", filters.status);
  if (filters.sort) params.set("sort", filters.sort);
  if (filters.limit != null) params.set("limit", String(filters.limit));
  if (filters.offset != null) params.set("offset", String(filters.offset));
  const query = params.toString();
  return fetchJson<PlayersResponse>(
    `/clubs/${clubSlug}/players${query ? `?${query}` : ""}`,
    { noStore: Boolean(filters.noStore) }
  );
}

/** Complete roster for selection widgets; directory pages keep explicit paging. */
export async function getClubPlayerOptions(
  clubSlug: string,
  filters: { status?: "active" | "inactive" | "all"; noStore?: boolean } = {}
): Promise<ApiResult<PlayersResponse>> {
  const first = await getClubPlayers(clubSlug, { ...filters, status: "all", limit: 1000, sort: "name" });
  if (!first.data || first.error) return first;
  const players = [...first.data.players];
  let hasMore = first.data.pagination?.has_more;
  while (hasMore) {
    const next = await getClubPlayers(clubSlug, { ...filters, status: "all", limit: 1000, offset: players.length, sort: "name" });
    if (!next.data || next.error) return { data: null, error: next.error || PUBLIC_LOAD_ERROR };
    if (!next.data.players.length) break;
    players.push(...next.data.players);
    hasMore = next.data.pagination?.has_more;
  }
  return { data: { ...first.data, players }, error: null };
}

export async function getClubPlayerProfile(
  clubSlug: string,
  playerId: string,
  limits: { recent?: number; history?: number; offset?: number; league?: string | null; trophyDetails?: boolean } = {}
): Promise<ApiResult<PlayerProfileResponse>> {
  const params = new URLSearchParams();
  if (limits.recent != null) params.set("recent_limit", String(limits.recent));
  if (limits.history != null) params.set("history_limit", String(limits.history));
  if (limits.offset != null) params.set("history_offset", String(limits.offset));
  if (limits.league) params.set("history_league", limits.league);
  if (limits.trophyDetails) params.set("trophy_details", "true");
  const query = params.toString();
  return fetchJson<PlayerProfileResponse>(`/clubs/${clubSlug}/players/${playerId}${query ? `?${query}` : ""}`);
}

export async function getClubMatches(clubSlug: string): Promise<ApiResult<MatchesResponse>> {
  return fetchJson<MatchesResponse>(`/clubs/${clubSlug}/matches`);
}

export async function getClubMatch(clubSlug: string, matchId: string): Promise<ApiResult<MatchDetailResponse>> {
  return fetchJson<MatchDetailResponse>(`/clubs/${clubSlug}/matches/${matchId}`);
}

export async function getClubPlayerMatches(clubSlug: string, playerId: string): Promise<ApiResult<MatchesResponse>> {
  return fetchJson<MatchesResponse>(`/clubs/${clubSlug}/players/${playerId}/matches`);
}

export async function getClubLiveSessions(clubSlug: string): Promise<ApiResult<LiveSessionsResponse>> {
  return fetchJson<LiveSessionsResponse>(`/clubs/${clubSlug}/live-sessions`, { noStore: true });
}

export async function getClubLiveSession(clubSlug: string, sessionKey: string): Promise<ApiResult<LiveSessionDetailResponse>> {
  return fetchJson<LiveSessionDetailResponse>(`/clubs/${clubSlug}/live-sessions/${sessionKey}`, { noStore: true });
}

export async function getClubMatchExplorerContext(clubSlug: string): Promise<ApiResult<MatchExplorerContextResponse>> {
  return fetchJson<MatchExplorerContextResponse>(`/clubs/${clubSlug}/match-explorer`);
}

export async function getClubLeagueResults(
  clubSlug: string,
  leagueName?: string | null,
  week?: number | null,
  player?: string | number | null,
  weeklyMinGames?: number | null
): Promise<ApiResult<LeagueResultsResponse>> {
  const params = new URLSearchParams();
  if (leagueName) params.set("league_name", leagueName);
  if (week) params.set("week", String(week));
  if (player) params.set("player", String(player));
  if (weeklyMinGames) params.set("weekly_min_games", String(weeklyMinGames));
  const query = params.toString();
  const result = await fetchJson<LeagueResultsWireResponse>(
    `/clubs/${clubSlug}/league-results${query ? `?${query}` : ""}`
  );
  if (!result.data) return { data: null, error: result.error };
  return {
    data: {
      ...result.data,
      past_leagues: Array.isArray(result.data.past_leagues)
        ? result.data.past_leagues
        : [],
      award_progress: normalizeLeagueAwardProgress(result.data.award_progress)
    },
    error: result.error
  };
}
