export type AdminLeagueManagerStatusResponse = {
  enabled: boolean;
  status: string;
  leagues_endpoint?: string | null;
  league_create_endpoint?: string | null;
  league_duplicate_endpoint?: string | null;
  league_lifecycle_endpoint?: string | null;
  league_detail_endpoint?: string | null;
  league_settings_update_endpoint?: string | null;
  league_schedule_preview_endpoint?: string | null;
  league_roster_update_endpoint?: string | null;
  league_printout_endpoint?: string | null;
  top_players_printable_endpoint?: string | null;
  league_live_sessions_endpoint?: string | null;
  league_awards_endpoint?: string | null;
  awards_write_enabled?: boolean;
  league_manager_writes_enabled?: boolean;
  league_count?: number | null;
  active_count?: number | null;
  warnings: string[];
};

export type AdminLeagueLiveStatusResponse = {
  enabled: boolean;
  status: string;
  sessions_endpoint?: string | null;
  roster_suggestion_endpoint?: string | null;
  round_robin_preview_endpoint?: string | null;
  round_robin_format_options?: string[];
  round_robin_expected_games?: Record<string, number>;
  player_create_enabled?: boolean;
  player_create_endpoint?: string | null;
  player_operation_endpoint?: string | null;
  player_reconcile_endpoint?: string | null;
  round_plan_endpoint?: string | null;
  submit_enabled?: boolean;
  round_submit_endpoint?: string | null;
  round_movement_endpoint?: string | null;
  round_retry_endpoint?: string | null;
  round_reconcile_endpoint?: string | null;
  round_compensate_endpoint?: string | null;
  guest_endpoint?: string | null;
  export_endpoint?: string | null;
  movement_authority?: string | null;
  publish_authority?: string | null;
  service_role_configured?: boolean;
  streamlit_fallback?: string | null;
  session_count?: number | null;
  warnings: string[];
};

export type AdminLeagueManagerLeague = {
  league_id?: string | null;
  league_name: string;
  league_type?: string | null;
  uses_ladder_ratings?: boolean;
  match_format?: "doubles" | "singles" | string | null;
  description?: string | null;
  min_weeks?: number | null;
  status: string;
  is_active?: boolean | null;
  started_at?: string | null;
  ended_at?: string | null;
  ended_by?: string | null;
  k_factor?: number | null;
  min_games?: number | null;
  schedule_config?: Record<string, unknown>;
  court_board_defaults?: Record<string, unknown>;
  rules_config?: Record<string, unknown>;
  awards_config?: Record<string, unknown>;
  event_tags?: Record<string, unknown>;
};

export type AdminLeagueManagerSchedulePreviewRow = {
  session: number;
  date: string;
  start?: string | null;
  end?: string | null;
};

export type AdminLeagueManagerStanding = {
  rank: number;
  player_id: number;
  player_name: string;
  rating?: number | null;
  rating_jupr?: number | null;
  starting_rating?: number | null;
  wins?: number | null;
  losses?: number | null;
  matches_played?: number | null;
  is_active?: boolean | null;
  inactive_at?: string | null;
};

export type AdminLeagueManagerRosterRow = {
  player_id: number;
  player_name: string;
  in_league: boolean;
  league_name: string;
  rating?: number | null;
  rating_jupr?: number | null;
  overall_rating?: number | null;
  overall_rating_jupr?: number | null;
  wins?: number | null;
  losses?: number | null;
  matches_played?: number | null;
  player_active?: boolean | null;
  league_active?: boolean | null;
  last_game_at?: string | null;
};

export type AdminLeagueManagerListResponse = {
  ok: boolean;
  mode?: string;
  leagues: AdminLeagueManagerLeague[];
  count: number;
};

export type AdminLeagueManagerDetailResponse = {
  ok: boolean;
  mode?: string;
  league: AdminLeagueManagerLeague;
  schedule_preview: AdminLeagueManagerSchedulePreviewRow[];
  schedule_ics?: string;
  schedule_ics_filename?: string;
  standings: AdminLeagueManagerStanding[];
  standings_count: number;
  roster?: AdminLeagueManagerRosterRow[];
  roster_count?: number | null;
  league_roster_count?: number | null;
  validation?: {
    valid: boolean;
    errors: string[];
    warnings: string[];
    capabilities: AdminLeagueManagerCapabilities;
  };
  capabilities?: AdminLeagueManagerCapabilities;
};

export type AdminLeagueManagerCapabilities = {
  settings_mode: "full" | "description_only" | "read_only";
  roster_mutable: boolean;
  lifecycle_actions: Array<"start" | "pause" | "resume" | "end" | "archive">;
  printable: boolean;
};

export type AdminLeaguePrintLeader = {
  player_id: number;
  player_name: string;
  games: number;
  wins: number;
  losses: number;
  rating_delta_elo: number;
  rating_delta_jupr: number;
  win_pct?: number | null;
};

export type AdminLeagueTopPerformer = {
  category_key: string;
  category_label: string;
  recipient_type?: "player" | "team";
  player_id?: number | null;
  team_id?: string | null;
  player_name?: string | null;
  team_name?: string | null;
  recipient_name?: string | null;
  metric_value?: number | null;
  metric_display: string;
  rank: number;
  min_games: number;
};

export type AdminLeaguePrintoutResponse = {
  ok: boolean;
  mode: string;
  league_name: string;
  available_weeks: number[];
  selected_week?: number | null;
  detail: AdminLeagueManagerDetailResponse;
  weekly_rating_leaders: AdminLeaguePrintLeader[];
  weekly_win_leaders: AdminLeaguePrintLeader[];
  season_top_performers: AdminLeagueTopPerformer[];
  season_top_performer_count: number;
  team_print: {
    standings: Array<{
      rank: number;
      team_id: string;
      team_name: string;
      games_played: number;
      wins: number;
      losses: number;
      points_for: number;
      points_against: number;
      point_differential: number;
    }>;
    teams: Array<{
      team_id: string;
      team_name: string;
      status: string;
      roster_complete: boolean;
      members: Array<{
        player_id: number;
        player_name: string;
        role: string;
        status: string;
      }>;
    }>;
    substitute_pool: Array<{
      player_id: number;
      player_name: string;
      status: string;
      note: string;
    }>;
  };
  has_printable_data: boolean;
  printable_sections: {
    schedule: boolean;
    weekly_leaders: boolean;
    season_leaders: boolean;
    standings: boolean;
    roster: boolean;
    team_standings: boolean;
    team_rosters: boolean;
    substitute_pool: boolean;
  };
  rating_source: "stored_snapshots" | "stored_snapshots_with_python_replay";
  warnings: string[];
};

export type AdminTopPlayersPrintableRow = {
  rank: number;
  player_id: number;
  player_name: string;
  rating: number;
  rating_jupr: number;
  wins: number;
  losses: number;
  games: number;
  record: string;
};

export type AdminTopPlayersPrintableResponse = {
  ok: boolean;
  mode: string;
  period: { label: string; start: string; end_exclusive: string; timezone: "UTC" };
  minimum_games: number;
  limit: number;
  rankings: AdminTopPlayersPrintableRow[];
  ranking_count: number;
  empty_message?: string | null;
};

export type AdminLeagueManagerSchedulePreviewResponse = {
  ok: boolean;
  mode?: string;
  league_name: string;
  schedule_config: Record<string, unknown>;
  schedule_preview: AdminLeagueManagerSchedulePreviewRow[];
  schedule_ics?: string;
  schedule_ics_filename?: string;
};

export type AdminLeagueManagerWriteResponse = {
  ok: boolean;
  mode?: string;
  league?: AdminLeagueManagerLeague | null;
  detail?: AdminLeagueManagerDetailResponse | null;
  created?: boolean | null;
  league_name?: string | null;
  source_league_name?: string | null;
  roster_copied?: boolean | null;
  previous_status?: string | null;
  new_status?: string | null;
  player_id?: number | null;
  action?: string | null;
  league_rating?: Record<string, unknown> | null;
  warnings?: string[];
};

type ApiResult<T> = { data: T | null; error: string | null };

function baseUrl(): string | null {
  return process.env.JUPR_API_BASE_URL || process.env.NEXT_PUBLIC_JUPR_API_BASE_URL || null;
}

export function getAdminLeagueManagerApiBaseUrl(): string | null {
  return baseUrl();
}

async function apiErrorMessage(response: Response): Promise<string> {
  const fallback = `API error (${response.status}).`;
  let bodyText = "";
  try {
    bodyText = await response.text();
  } catch {
    return fallback;
  }
  if (!bodyText) return fallback;
  try {
    const payload = JSON.parse(bodyText) as { detail?: unknown; message?: unknown; error?: unknown };
    const detail = payload.detail ?? payload.message ?? payload.error;
    if (Array.isArray(detail)) return `${fallback} ${detail.map((item) => JSON.stringify(item)).join("; ")}`;
    if (detail) return `${fallback} ${String(detail)}`;
  } catch {
    // Fall through to short text excerpt below.
  }
  return `${fallback} ${bodyText.slice(0, 240)}`;
}

async function fetchJson<T>(path: string): Promise<ApiResult<T>> {
  const apiBase = baseUrl();
  if (!apiBase) return { data: null, error: "Missing JUPR API base URL environment variable." };
  const url = `${apiBase.replace(/\/$/, "")}${path}`;
  // These are status GETs only. A brief connection reset must not strand the
  // entire league workspace. Keep both attempts bounded, including body reads.
  for (let attempt = 1; attempt <= 2; attempt++) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 8_000);
    try {
      const response = await fetch(url, { method: "GET", cache: "no-store", signal: controller.signal });
      if ([502, 503, 504].includes(response.status)) {
        console.warn("[league-manager/status-read]", { path, attempt, status: response.status });
        await response.body?.cancel();
        if (attempt === 1) continue;
        break;
      }
      if (!response.ok) return { data: null, error: await apiErrorMessage(response) };
      return { data: (await response.json()) as T, error: null };
    } catch (error) {
      const transient = error instanceof TypeError ||
        (error instanceof Error && ["AbortError", "TimeoutError"].includes(error.name));
      const code = (error as { cause?: { code?: unknown } } | null)?.cause?.code;
      console.warn("[league-manager/status-read]", {
        path, attempt, transient,
        errorName: error instanceof Error ? error.name : "UnknownError",
        code: typeof code === "string" && /^[A-Z_]+$/.test(code) ? code : undefined
      });
      if (transient && attempt === 1) continue;
      if (!transient) return { data: null, error: "The league service returned an unexpected response. Try loading again." };
    } finally {
      clearTimeout(timeout);
    }
  }
  return { data: null, error: "The connection to the league service was interrupted. Try loading again." };
}

export async function getAdminLeagueManagerStatus(clubId: string): Promise<ApiResult<AdminLeagueManagerStatusResponse>> {
  return fetchJson<AdminLeagueManagerStatusResponse>(`/admin/clubs/${encodeURIComponent(clubId)}/league-manager/status`);
}

export async function getAdminLeagueLiveStatus(clubId: string): Promise<ApiResult<AdminLeagueLiveStatusResponse>> {
  return fetchJson<AdminLeagueLiveStatusResponse>(`/admin/clubs/${encodeURIComponent(clubId)}/league-manager/live/status`);
}
