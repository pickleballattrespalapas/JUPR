import styles from "./leaderboards.module.css";
import { statLeaderboardHref } from "@/lib/statLeaderboardLinks";
import PublicPlayerSearch from "@/components/PublicPlayerSearch";
import { Display } from "@/components/ClubDisplay";
import Link from "@/components/PublicClubLink";
import { getClubLeaderboard } from "@/lib/api";
import type { LeaderboardEntry } from "@/lib/api";
import {
  DEFAULT_LEADERBOARD_CARDS, LEADERBOARD_CARD_LABELS, LEADERBOARD_CARD_DETAILS, leaderboardSettings,
  type DisplayKey, type LeaderboardCard,
} from "@/lib/clubSite";

type LeaderboardPageProps = {
  params: Promise<{ clubSlug: string }>;
  searchParams?: Promise<Record<string, string | string[] | undefined>>;
};

type SortKey = "rank" | "rating" | "matches" | "win_pct" | "wins" | "gain" | "name";
type StatusKey = "active" | "inactive" | "all";
type LeagueView = "active" | "past";

type ViewState = {
  league: string;
  leagueView: LeagueView;
  status: StatusKey;
  sort: SortKey;
  search: string;
  player: string;
  season: string;
  page: number;
  pageSize: number;
};

const DEFAULT_PAGE_SIZE = 50;
const cardStyle = {
  border: "1px solid #e2e8f0",
  borderRadius: "14px",
  padding: "1rem",
  background: "white"
};

function firstParam(searchParams: Awaited<LeaderboardPageProps["searchParams"]>, key: string): string | null {
  const value = searchParams?.[key];
  if (Array.isArray(value)) return value[0] ?? null;
  return value ?? null;
}

function normalizeSort(value: string | null): SortKey {
  if (value === "rating" || value === "matches" || value === "win_pct" || value === "wins" || value === "gain" || value === "name") return value;
  return "rank";
}

function normalizeStatus(value: string | null): StatusKey {
  if (value === "inactive" || value === "all") return value;
  return "active";
}

function normalizeLeagueView(value: string | null): LeagueView {
  return value === "past" ? "past" : "active";
}

function positiveInt(value: string | null, fallback: number, maximum = 100000): number {
  const parsed = Number(value);
  if (!Number.isFinite(parsed) || parsed < 1) return fallback;
  return Math.min(Math.floor(parsed), maximum);
}

function pageHref(
  clubSlug: string,
  state: ViewState,
  overrides: Partial<ViewState> = {},
  anchor?: string
): string {
  const next = { ...state, ...overrides };
  const params = new URLSearchParams();
  if (next.league && next.league !== "OVERALL") params.set("league", next.league);
  if (next.leagueView === "past") params.set("league_view", "past");
  if (next.status !== "active") params.set("status", next.status);
  if (next.sort !== "rank") params.set("sort", next.sort);
  if (next.search) params.set("q", next.search);
  if (next.player) params.set("player", next.player);
  if (next.season) params.set("season", next.season);
  if (next.page > 1) params.set("page", String(next.page));
  if (next.pageSize !== DEFAULT_PAGE_SIZE) params.set("per_page", String(next.pageSize));
  const query = params.toString();
  return `/clubs/${encodeURIComponent(clubSlug)}/leaderboards${query ? `?${query}` : ""}${anchor ? `#${anchor}` : ""}`;
}

function playerHref(clubSlug: string, playerId?: string | number | null): string {
  return playerId == null
    ? `/clubs/${encodeURIComponent(clubSlug)}/players`
    : `/clubs/${encodeURIComponent(clubSlug)}/players/${encodeURIComponent(String(playerId))}`;
}

function playerAnchor(playerId: string | number): string {
  return `leaderboard-player-${encodeURIComponent(String(playerId))}`;
}

function ratingLabel(value?: number | null): string {
  if (value == null || !Number.isFinite(Number(value))) return "—";
  return Number(value).toFixed(3);
}

function signedRatingLabel(value?: number | null): string {
  if (value == null || !Number.isFinite(Number(value))) return "—";
  const amount = Number(value);
  return `${amount >= 0 ? "+" : ""}${amount.toFixed(3)}`;
}

function percentLabel(value?: number | null): string {
  if (value == null || !Number.isFinite(Number(value))) return "—";
  return `${Number(value).toFixed(1)}%`;
}

function dateLabel(value: string): string {
  return new Intl.DateTimeFormat("en", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" }).format(new Date(`${value}T00:00:00Z`));
}

const legacyHighlightPresentation: Partial<Record<LeaderboardCard, {
  value: (row: LeaderboardEntry) => number;
  detail: (row: LeaderboardEntry) => string;
}>> = {
  highest_rating: { value: row => Number(row.rating_jupr ?? 0), detail: row => ratingLabel(row.rating_jupr) },
  most_improved: { value: row => Number(row.rating_gain_jupr ?? 0), detail: row => signedRatingLabel(row.rating_gain_jupr) },
  best_win_pct: { value: row => Number(row.win_pct ?? 0), detail: row => percentLabel(row.win_pct) },
  most_wins: { value: row => Number(row.wins ?? 0), detail: row => `${Number(row.wins ?? 0)} wins` },
  most_matches: { value: row => Number(row.matches_played ?? 0), detail: row => `${Number(row.matches_played ?? 0)} games` },
};
function highlightValue(key: LeaderboardCard, row: LeaderboardEntry): number {
  const value = row.metric_value !== undefined ? row.metric_value : legacyHighlightPresentation[key]?.value(row);
  return value != null && Number.isFinite(Number(value)) ? Number(value) : 0;
}
function highlightDetail(key: LeaderboardCard, row: LeaderboardEntry): string {
  return row.metric_display ?? legacyHighlightPresentation[key]?.detail(row) ?? "—";
}

function matchesPlayed(entry: LeaderboardEntry): number {
  return Number(entry.matches_played ?? (entry.wins ?? 0) + (entry.losses ?? 0));
}

function BarList({
  title,
  href,
  description,
  rows,
  value,
  detail,
  clubSlug
}: {
  title: string;
  href: string;
  description: string;
  rows: LeaderboardEntry[];
  value: (row: LeaderboardEntry) => number;
  detail: (row: LeaderboardEntry) => string;
  clubSlug: string;
}) {
  const max = Math.max(...rows.map((row) => Math.abs(value(row))), 0);
  return (
    <article id={`stat-card-${href.split("?")[0].split("/").pop()}`} style={cardStyle} data-testid="leaderboard-highlight-card">
      <h2 style={{ marginTop: 0, fontSize: "1.05rem" }}><Link href={href} prefetch={false} title={`View the full ${title.toLowerCase()} leaderboard`}>{title}</Link></h2>
      <p style={{ color: "#475569", fontSize: ".85rem", marginTop: "-.3rem" }}>{description}</p>
      {!rows.length ? <p style={{ color: "#64748b", marginBottom: 0 }}>Not enough qualifying data yet.</p> : null}
      <div style={{ display: "grid", gap: "0.65rem" }}>
        {rows.map((row, index) => {
          const amount = value(row);
          const width = max > 0 && amount !== 0 ? `${Math.min(100, Math.max(4, Math.round((Math.abs(amount) / max) * 100)))}%` : "0%";
          const team = row.team_members?.length === 2 ? row.team_members : null;
          const place = row.rank ?? index + 1;
          return (
            <div key={row.team_key ?? `${title}-${row.player_id ?? row.player_name}`} data-testid={team ? "leaderboard-team-row" : undefined}>
              <div style={{ display: "flex", justifyContent: "space-between", flexWrap: team ? "wrap" : undefined, gap: "0.75rem", fontSize: "0.86rem", marginBottom: "0.25rem", overflowWrap: "anywhere" }}>
                <span style={{ fontWeight: 700, minWidth: 0, flex: team ? "1 1 145px" : undefined }}>
                  {team ? <>
                    <span aria-label={`Place ${place}`} data-testid="leaderboard-team-place" style={{ color: "#475569", marginRight: ".4rem" }}>#{place}</span>
                    {team.map((member, memberIndex) => <span key={member.player_id}>
                      {memberIndex > 0 ? " & " : ""}<Link href={playerHref(clubSlug, member.player_id)}>{member.player_name}</Link>
                    </span>)}
                  </> : row.player_id != null ? <Link href={playerHref(clubSlug, row.player_id)}>{row.player_name}</Link> : row.player_name}
                </span>
                <span style={{ color: "#475569", textAlign: "right", minWidth: 0, marginLeft: team ? "auto" : undefined }}>{detail(row)}</span>
              </div>
              <div style={{ height: "0.55rem", borderRadius: "999px", background: "#e2e8f0", overflow: "hidden" }}>
                <div style={{ width, height: "100%", borderRadius: "999px", background: amount < 0 ? "#dc2626" : "#2563eb" }} />
              </div>
            </div>
          );
        })}
      </div>
    </article>
  );
}

function qualificationLabel(entry: LeaderboardEntry, overall: boolean): string {
  if (overall || entry.qualified == null) return "—";
  return entry.qualified ? "Qualified" : `${matchesPlayed(entry)}/${Number(entry.min_games ?? 0)} games`;
}

function RankMove({ row }: { row: LeaderboardEntry }) {
  if (row.rank_debut) return <span className={styles.new}>New</span>;
  const value = row.rank_delta;
  if (value == null) return null;
  const label = value === 0 ? "Rank unchanged" :
    `${value > 0 ? "Up" : "Down"} ${Math.abs(value)} ${Math.abs(value) === 1 ? "place" : "places"}`;
  return (
    <span className={value === 0 ? styles.flat : value > 0 ? styles.up : styles.down} title={label}>
      <span aria-hidden="true">{value === 0 ? "–" : `${value > 0 ? "↑" : "↓"}${Math.abs(value)}`}</span>
      <span className={styles.sr}>{label}</span>
    </span>
  );
}

function Trend({ row }: { row: LeaderboardEntry }) {
  const values = row.rating_trend_jupr;
  if (!values || values.length < 2) return null;
  const low = Math.min(...values);
  const high = Math.max(...values);
  const delta = values[values.length - 1] - values[0];
  const description = `Ratings after the last ${values.length} games, oldest first. ${values.map(ratingLabel).join(", ")}`;
  const coords = values.map((value, index) => {
    const y = high === low ? 12 : 21 - 18 * (value - low) / (high - low);
    return `${2 + 62 * index / (values.length - 1)},${y.toFixed(1)}`;
  });
  return (
    <svg className={styles.trend} viewBox="0 0 66 24" role="img" aria-label={description} data-testid="leaderboard-trend">
      <title>{description}</title>
      <polyline fill="none" stroke={delta < 0 ? "#b91c1c" : delta > 0 ? "#166534" : "#475569"}
        strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" points={coords.join(" ")} />
    </svg>
  );
}

function PlayerName({ row, clubSlug }: { row: LeaderboardEntry; clubSlug: string }) {
  return row.player_id == null ? row.player_name
    : <Link prefetch={false} href={playerHref(clubSlug, row.player_id)}>{row.player_name}</Link>;
}

const sortLabels: Record<SortKey, string> = {
  rank: "Standings", rating: "Rating", win_pct: "Win %", gain: "Gain", matches: "Games", wins: "Wins", name: "Name",
};

const sortFields: Partial<Record<SortKey, DisplayKey>> = {
  rating: "ratings", gain: "rating_changes", matches: "match_counts", wins: "records", win_pct: "win_percentage",
};

const podiumTitles: Record<SortKey, string> = {
  rank: "Standings leaders", win_pct: "Best win percentage", gain: "Rating gain", matches: "Most games played",
  wins: "Most wins", rating: "Rating leaders", name: "",
};

// The default rank carries movement and gaps. Only leagues scored by results
// have a standings order distinct from rating. Keep existing sort=rating links valid.
function displaySort(sort: SortKey, unified: boolean): SortKey {
  return sort === "rank" && !unified ? "rating" : sort;
}

// The podium, table and selected player share the same full-field placement.
// A missing stat has no place, even if the player has a standings rank.
function placeFor(row: LeaderboardEntry, sort: SortKey) {
  return sort === "rank" ? row.rank ?? row.rank_position : row.stat_place;
}

function PlayerRank({ row, sort }: { row: LeaderboardEntry; sort: SortKey }) {
  const place = placeFor(row, sort);
  if (place == null) return <>—</>;
  return <>#{place}{sort === "rank" && <Display field="rating_changes"><RankMove row={row} /></Display>}</>;
}

function statResult(row: LeaderboardEntry, sort: SortKey) {
  if (sort === "win_pct") return percentLabel(row.win_pct);
  if (sort === "gain") return signedRatingLabel(row.rating_gain_jupr);
  if (sort === "matches") return `${matchesPlayed(row)} ${matchesPlayed(row) === 1 ? "game" : "games"}`;
  if (sort === "wins") return `${row.wins} ${row.wins === 1 ? "win" : "wins"}`;
  return ratingLabel(row.rating_jupr);
}

function Podium({ rows, clubSlug, unified, order, count, selected, sort, standingsHref, ties }: {
  rows: LeaderboardEntry[]; clubSlug: string; unified: boolean; order?: string; count: number; selected: string;
  sort: SortKey; standingsHref: string; ties: LeaderboardEntry[];
}) {
  if (!rows.length || sort === "name") return null;
  const byRank = sort === "rank";
  // A cached earlier API response only knows about rank. Never present those
  // players as leaders of another statistic while the new API rolls out.
  if (!byRank && rows.some(row => row.stat_place == null)) return null;
  const pointsFirst = order === "points_then_point_differential";
  const stat = displaySort(sort, unified);
  const title = unified && stat === "gain" ? "League rating gain" : podiumTitles[stat];
  const groups = [1, 2, 3].map(place => ({
    place, people: rows.filter(row => placeFor(row, sort) === place),
  })).filter(group => group.people.length);
  return (
    <Display field={sortFields[stat]}>
      <section aria-label={title} data-testid="leaderboard-podium" data-stat={stat}>
        <div className={styles.podiumTitle}><strong>{title}</strong></div>
        <div className={styles.podium}>
          {groups.map(({ place, people }, index) => {
            const leader = people[0];
            const extra = index === groups.length - 1 ? Math.max(0, count - rows.length) : 0;
            const members = extra ? [...people, ...ties] : people;
            const tied = people.length + extra > 1;
            const names = <div className={styles.names}>
              {members.map(row => (
                <strong key={row.player_id ?? row.player_name}>
                  <PlayerName row={row} clubSlug={clubSlug} />
                </strong>
              ))}
              {extra > ties.length && <Link href={standingsHref}>View full standings</Link>}
            </div>;
            return (
              <article key={place} data-place={place} data-selected={members.some(row => String(row.player_id) === selected)}>
                <div className={styles.place}>
                  <strong>{tied ? "Tied " : ""}#{place}</strong>
                  {byRank && !tied && <Display field="rating_changes"><RankMove row={leader} /></Display>}
                </div>
                {extra ? <details className={styles.ties}>
                  <summary>View {people.length + extra} tied players</summary>
                  {names}
                </details> : names}
                {byRank && unified
                  ? <Display field="records"><b>{pointsFirst ? `${leader.points_for ?? 0} pts` : statResult(leader, "wins")}</b>
                    <small>{order === "wins_then_total_points" ? `${leader.points_for ?? 0} points` :
                      `${(leader.point_differential ?? 0) > 0 ? "+" : ""}${leader.point_differential ?? 0} diff`}</small></Display>
                  : <Display field={byRank ? "ratings" : undefined}><b>{statResult(leader, sort)}</b></Display>}
                {!tied && !(byRank && unified) && sort !== "wins" &&
                  <Display field="records"><small>{leader.wins ?? 0}–{leader.losses ?? 0} W–L</small></Display>}
              </article>
            );
          })}
        </div>
      </section>
    </Display>
  );
}

function FilterInputs({ state, omit = [] }: { state: ViewState; omit?: string[] }) {
  const values = {
    league: state.league !== "OVERALL" ? state.league : "",
    league_view: state.leagueView === "past" ? "past" : "",
    status: state.status !== "active" ? state.status : "",
    sort: state.sort !== "rank" ? state.sort : "",
    q: state.search,
    player: state.player,
    per_page: state.pageSize !== DEFAULT_PAGE_SIZE ? String(state.pageSize) : "",
    season: state.season,
  };
  return Object.entries(values).map(([key, value]) =>
    value && !omit.includes(key) ? <input key={key} type="hidden" name={key} value={value} /> : null);
}

function SortControls({ clubSlug, state, unified = false }: { clubSlug: string; state: ViewState; unified?: boolean }) {
  const active = displaySort(state.sort, unified);
  const options = (Object.keys(sortLabels) as SortKey[]).filter(key => unified || key !== "rank");
  return (
    <nav className={styles.sort} aria-label="Sort leaderboard" id="leaderboard-sort">
      <strong>Sort by</strong>
      {options.map(key => {
        const sort = key === "rating" && !unified ? "rank" : key;
        return (
          <Display key={key} field={sortFields[key]}>
            <Link href={pageHref(clubSlug, state, { sort, page: 1 }, "leaderboard-sort")}
              aria-current={active === key ? "page" : undefined}>
              {sortLabels[key]}
            </Link>
          </Display>
        );
      })}
    </nav>
  );
}

export default async function ClubLeaderboardPage(props: LeaderboardPageProps) {
  const searchParams = await props.searchParams;
  const params = await props.params;
  const { clubSlug } = params;
  const leagueView = normalizeLeagueView(firstParam(searchParams, "league_view"));
  const requestedLeague = firstParam(searchParams, "league") || (leagueView === "past" ? "" : "OVERALL");
  const selectedStatus = leagueView === "past" ? "all" : normalizeStatus(firstParam(searchParams, "status"));
  const selectedSort = normalizeSort(firstParam(searchParams, "sort"));
  const search = (firstParam(searchParams, "q") || "").trim().slice(0, 120);
  const selectedPlayer = (firstParam(searchParams, "player") || "").trim().slice(0, 120);
  const requestedSeason = (firstParam(searchParams, "season") || "").trim().slice(0, 80);
  const page = positiveInt(firstParam(searchParams, "page"), 1);
  const pageSize = positiveInt(firstParam(searchParams, "per_page"), DEFAULT_PAGE_SIZE, 100);
  const offset = (page - 1) * pageSize;
  const { data, error } = await getClubLeaderboard(clubSlug, {
    leagueName: requestedLeague,
    leagueView,
    status: selectedStatus,
    search,
    sort: selectedSort,
    playerId: selectedPlayer || null,
    season: requestedSeason || null,
    limit: pageSize,
    offset
  });

  if (error || !data) {
    const requested: ViewState = {
      league: requestedLeague, leagueView, status: selectedStatus, sort: selectedSort,
      search, player: selectedPlayer, season: requestedSeason, page, pageSize,
    };
    return (
      <section className={styles.board} data-testid="leaderboard-error-state">
        <div className={styles.heading}><h1>Leaderboards</h1></div>
        <SortControls clubSlug={clubSlug} state={requested} unified={requestedLeague !== "OVERALL"} />
        <div role="alert" style={{ ...cardStyle, borderColor: "#fecaca", background: "#fef2f2" }}>
          <strong>{selectedSort === "rank" ? "Leaderboards are unavailable right now."
            : `We couldn’t load the leaderboard sorted by ${sortLabels[selectedSort]}.`}</strong>
          <p>Please try again shortly or choose another sort.</p>
          <div className={styles.actions} style={{ marginTop: "0.75rem" }}>
            <a href={pageHref(clubSlug, requested)}>Retry leaderboards</a>
            <Link href={`/clubs/${encodeURIComponent(clubSlug)}`}>Return to club home</Link>
          </div>
        </div>
      </section>
    );
  }

  const selectedLeague = data.selected_scope || (data.filters.league_view === "active" ? "OVERALL" : "");
  const overall = selectedLeague === "OVERALL";
  const unified = data.scope?.rating_mode === "overall_stats";
  const settings = leaderboardSettings(data.leaderboard_settings);
  const selectedPeriod = data.period;
  const state: ViewState = {
    league: selectedLeague,
    leagueView: data.filters.league_view,
    status: data.filters.status,
    sort: normalizeSort(data.filters.sort),
    search: data.filters.search,
    player: selectedPlayer,
    season: overall ? selectedPeriod?.id || "all" : requestedSeason,
    page,
    pageSize
  };
  const entries = data.leaderboard ?? [];
  const minGames = Number(data.scope?.min_games ?? 0);
  const totalPages = Math.max(1, Math.ceil(Number(data.pagination.total || 0) / Number(data.pagination.limit || pageSize)));
  const currentPage = Math.min(page, totalPages);

  const base = `/clubs/${encodeURIComponent(clubSlug)}/leaderboards`;
  const standings = state.sort === "rank";
  const activeSort = displaySort(state.sort, unified);
  const showRank = state.sort !== "name";
  const rankField = sortFields[activeSort];
  const snapshot = data.snapshot;
  const pinned = snapshot?.player_id == null ? "" : String(snapshot.player_id);
  const playerVisible = entries.some(row => String(row.player_id) === pinned);
  const outsideStatus = snapshot && state.status !== "all" && snapshot.is_active === (state.status === "inactive");
  const position = snapshot?.board_position ?? (standings ? snapshot?.rank : null);
  const locate = pageHref(clubSlug, state, {
    player: pinned, search: "", status: outsideStatus ? "all" : state.status,
    page: Math.ceil((position || 1) / pageSize),
  }, `standing-${encodeURIComponent(pinned)}`);
  const choices = (data.player_options ?? entries).flatMap(row => row.player_id == null ? [] : [{
    value: String(row.player_id), label: standings && row.rank != null ? `${row.player_name} · #${row.rank}` : row.player_name,
  }]);
  const population = state.status === "all" ? data.summary.ranked_players :
    state.status === "active" ? data.summary.active_players : data.summary.inactive_players;
  const podium = data.podium ?? [];
  const sortDirection = (sort: SortKey) => activeSort !== sort ? undefined :
    sort === "name" || sort === "rank" ? "ascending" as const : "descending" as const;
  const leagues = data.scopes.filter(scope => scope.name !== "OVERALL");
  const past = state.leagueView === "past";
  const activeLeague = data.first_active_league ?? (past ? undefined : leagues[0]?.name);
  const hasHighlights = !!selectedLeague && (!overall || settings.cards.length > 0);
  const ratingTitle = unified ? past ? "Overall at last game" : "Overall rating" : "Rating";
  const movement = standings ? data.movement : null;
  const rankingRule = data.scope?.standings_order === "wins_then_total_points" ? "wins, then total points"
    : data.scope?.standings_order === "points_then_point_differential" ? "points, then point differential"
      : "wins, then point differential";
  const hasTrend = entries.some(row => (row.rating_trend_jupr?.length ?? 0) > 1) || !!snapshot?.rating_trend_jupr?.length;

  return (
    <section className={styles.board} id="leaderboards">
      <div className={styles.heading}>
        <h1>Leaderboards</h1>
      </div>
      <nav aria-label="Leaderboard groups" className={styles.tabs} data-testid="leaderboard-league-view-toggle">
        <Link data-testid="leaderboard-scope-overall" aria-current={overall ? "page" : undefined}
          href={pageHref(clubSlug, state, { leagueView: "active", league: "OVERALL", page: 1, search: "", player: "" })}>Overall</Link>
        {(activeLeague || (past && data.first_active_league === undefined)) && <Link data-testid="leaderboard-scope-league"
          aria-current={!past && !overall ? "page" : undefined}
          href={pageHref(clubSlug, state, { leagueView: "active", league: activeLeague ?? "OVERALL",
            status: past ? "active" : state.status, page: 1, search: "", player: "" })}>Active leagues</Link>}
        <Link aria-current={past ? "page" : undefined} href={pageHref(clubSlug, state, {
          leagueView: "past", league: "", status: "all", page: 1, search: "", player: "",
        })}>Past leagues</Link>
      </nav>

      {!overall && leagues.length > 0 && (
        <form className={styles.picker} method="get" action={base} data-testid="leaderboard-scope-tabs">
          <FilterInputs state={state} omit={["league", "q", "player"]} />
          <select key={selectedLeague} aria-label="Choose league" name="league" defaultValue={selectedLeague}>
            {leagues.map(scope => <option key={scope.name} value={scope.name}>{scope.label}</option>)}
          </select>
          <button type="submit">View league</button>
        </form>
      )}
      {past && <p className={styles.note}>All participants are included, regardless of current activity.</p>}
      {overall && settings.seasons.length > 0 && (
        <form className={styles.picker} method="get" action={base} data-testid="leaderboard-period-controls">
          <FilterInputs state={state} omit={["season"]} />
          <select key={state.season} name="season" aria-label="Statistics period" defaultValue={state.season}>
            <option value="all">All time</option>
            {settings.seasons.map(season => <option key={season.id} value={season.id}>{season.name}</option>)}
          </select>
          <button type="submit">Show period</button>
        </form>
      )}
      {overall && settings.seasons.length > 0 && !selectedPeriod?.id && <p className={styles.note}>Showing all-time statistics.</p>}
      {overall && selectedPeriod?.id && selectedPeriod.start_date && (
        <p className={styles.note} data-testid="leaderboard-period-description">
          {dateLabel(selectedPeriod.start_date)}{selectedPeriod.end_date ? ` – ${dateLabel(selectedPeriod.end_date)}` : " onward"}.
          Records and gain cover this period. Ratings are current.
        </p>
      )}
      <div className={styles.tools}>
        <form key={`${state.league}-${state.status}-${state.search}-${state.season}`} className={styles.search}
          method="get" action={`${base}#leaderboard-results`} data-testid="leaderboard-search-form">
          <FilterInputs state={state} omit={["q", "player"]} />
          <label>
            <span className={styles.sr}>Find player</span>
            <PublicPlayerSearch clubSlug={clubSlug} scope="leaderboards" defaultValue={search} unstyled
              localOptions={choices} limited={choices.length < population} />
          </label>
          <button type="submit">Search</button>
        </form>
        {!past && (
          <nav className={styles.status} aria-label="Player activity">
            {(["active", "all", "inactive"] as StatusKey[]).map(status => (
              <Link key={status} href={pageHref(clubSlug, state, { status, page: 1, player: "" })}
                aria-current={status === state.status ? "page" : undefined} data-testid={`leaderboard-status-${status}`}>
                {status === "active" ? "Active" : status === "inactive" ? "Inactive" : "All players"}
              </Link>
            ))}
          </nav>
        )}
      </div>

      {hasHighlights && <section id="highlights" className={styles.highlights}>
        <div className={styles.heading}>
          <h2>Highlights</h2>
          <a href={entries.length ? "#leaderboard-sort" : "#standings"}>Jump to rankings ↓</a>
        </div>
        {overall && settings.min_games > 0 && (
          <p className={styles.note} data-testid="leaderboard-performance-qualification">
            Performance cards require at least {settings.min_games} recorded game{settings.min_games === 1 ? "" : "s"} in this period. Individual cards may have additional minimums.
          </p>
        )}
        <div className={styles.cards}>
          {(overall ? settings.cards : DEFAULT_LEADERBOARD_CARDS).filter(key => !unified || key !== "highest_rating").map(key => {
            const card = LEADERBOARD_CARD_DETAILS[key];
            const minimum = overall ? settings.card_options?.[key]?.minimum ?? 0 : 0;
            const description = `${card.description}${minimum > 0 ? ` Minimum ${minimum} ${card.sample}.` : ""}`;
            const highlight = <BarList key={key} title={unified && key === "most_improved" ? "Biggest league gain" : LEADERBOARD_CARD_LABELS[key]} href={statLeaderboardHref(clubSlug, key, { league: state.league, leagueView: state.leagueView, status: state.status, season: state.season, search: state.search, returnTo: pageHref(clubSlug, state, {}, `stat-card-${key}`) })} description={unified && key === "most_improved" ? "Total rating change from rated games in this league." : description} rows={data.highlights[key] ?? []} value={row => highlightValue(key, row)} detail={row => highlightDetail(key, row)} clubSlug={clubSlug} />;
            // The Overall selector is the authority for its featured cards.
            // Table columns and default league cards retain display preferences.
            if (overall) return highlight;
            return card.fields.reduceRight((child, field) => <Display key={`${key}-${field}`} field={field}>{child}</Display>,
              highlight);
          })}
        </div>
      </section>}

      {search && <p id="leaderboard-results" className={styles.note}>{data.pagination.total} {data.pagination.total === 1 ? "result" : "results"} for “{search}” · <Link href={pageHref(clubSlug, state, { search: "", player: "", page: 1 })}>Clear search</Link></p>}

      {snapshot && (
        <article id={pinned ? playerAnchor(pinned) : undefined} className={styles.snapshot} data-testid="leaderboard-player-snapshot">
          <span id="player-snapshot" />
          <div className={styles.heading}>
            <div>
              <span className={styles.eyebrow}>{outsideStatus ? "Standing among all players" : "Player standing"}</span>
              <h2>{snapshot.player_name}</h2>
            </div>
            <Link href={pageHref(clubSlug, state, { player: "", search: "", page: search ? 1 : page })}>Clear</Link>
          </div>
          <dl className={styles.metrics}>
            {showRank && <Display field={rankField}>
              <div><dt>{activeSort === "rank" ? "Rank" : `${sortLabels[activeSort]} rank`}</dt><dd><PlayerRank row={snapshot} sort={state.sort} /></dd></div>
            </Display>}
            <Display field="ratings"><div><dt>{ratingTitle}</dt><dd>{ratingLabel(snapshot.rating_jupr)}</dd></div></Display>
            <Display field="rating_changes"><div><dt>{unified ? "League gain" : "Gain"}</dt><dd>{signedRatingLabel(snapshot.rating_gain_jupr)}</dd></div></Display>
            {standings && !unified && snapshot.gap_jupr != null && <Display field="rating_changes"><div><dt>Gap to #{Number(snapshot.rank) - 1}</dt><dd>{ratingLabel(snapshot.gap_jupr)}</dd></div></Display>}
            <Display field="records"><div><dt>W-L</dt><dd>{snapshot.wins ?? 0}–{snapshot.losses ?? 0}</dd></div></Display>
            <Display field="match_counts"><div><dt>Games</dt><dd>{matchesPlayed(snapshot)}</dd></div></Display>
            <Display field="win_percentage"><div><dt>Win %</dt><dd>{percentLabel(snapshot.win_pct)}</dd></div></Display>
            {!overall && <Display field="qualification"><div><dt>Qualification</dt><dd>{qualificationLabel(snapshot, overall)}</dd></div></Display>}
          </dl>
          {snapshot.rating_trend_jupr && <Display field="ratings"><Display field="rating_changes">
            <div className={styles.recent}><Trend row={snapshot} />
              <span>Last {snapshot.rating_trend_jupr.length} post-game ratings<br />
                {snapshot.rating_trend_jupr.map(ratingLabel).join(" → ")}</span>
            </div>
          </Display></Display>}
          <div className={styles.actions}>
            {playerVisible && !search ? <a href={`#standing-${encodeURIComponent(pinned)}`}>Jump to row</a>
              : <Link href={locate}>Show in full standings</Link>}
            <Link href={playerHref(clubSlug, snapshot.player_id)}>Player profile →</Link>
            <Link href={pageHref(clubSlug, state, { player: pinned, search: "", page: 1 }, "player-snapshot")}>Share this player</Link>
          </div>
        </article>
      )}
      {selectedPlayer && !snapshot && <p className={styles.note}>This player has no standing in this group. <Link href={pageHref(clubSlug, state, { player: "" })}>Clear player</Link></p>}

      {entries.length > 0 && <SortControls clubSlug={clubSlug} state={state} unified={unified} />}
      {!search && <Podium rows={podium} ties={data.podium_ties ?? []} count={data.podium_count ?? podium.length}
        clubSlug={clubSlug} selected={pinned} unified={unified} order={data.scope?.standings_order} sort={state.sort}
        standingsHref={pageHref(clubSlug, state, { page: 1 }, "standings")} />}
      <div id="standings" className={styles.heading}>
        <h2>{overall ? "Overall rankings" : selectedLeague || "Past leagues"}</h2>
        {(!overall || settings.show_summary) && (
          <span className={styles.note} data-testid="leaderboard-summary">{population} {population === 1 ? "player" : "players"}</span>
        )}
      </div>
      {unified && standings && <p className={styles.note}>Ranked by {rankingRule}.</p>}
      {!overall && selectedLeague && <Display field="qualification">
        <p className={styles.note} data-testid="leaderboard-qualification-note">
          {minGames > 0 ? `${minGames} games required for league awards.` : "All ranked players qualify for league awards."}
        </p>
      </Display>}
      {entries.length > 0 && (movement || hasTrend) && (
        <div className={styles.order}>
          <Display field="rating_changes">
            <div className={styles.legend}>
              {movement && <span>{movement.basis === "day" ? `↑ ↓ Places gained or lost on ${dateLabel(movement.date)} within this group.`
                : "↑ ↓ Rank change from this group’s order by starting rating."}</span>}
              <Display field="ratings">{hasTrend && <span>Lines show up to five post-game ratings, oldest first.</span>}</Display>
            </div>
          </Display>
        </div>
      )}

      {data.summary.ranked_players === 0 ? (
        <article style={cardStyle} data-testid="leaderboard-empty-state">
          <strong>{past && !selectedLeague ? "No past leagues have been published yet." : "No leaderboard results are available yet."}</strong>
          <p>{past && !selectedLeague ? "Finished leagues will appear here." : "Standings will appear after matches are recorded."}</p>
        </article>
      ) : entries.length === 0 ? (
        <article className={styles.empty} data-testid="leaderboard-filter-empty-state">
          <strong>{!search && state.status === "active" && !population
            ? "No players are currently marked active." : "No players match these filters."}</strong>
          <Link href={pageHref(clubSlug, state, { search: "", status: "all", player: "", page: 1 })}>
            See all {data.summary.ranked_players} players →
          </Link>
        </article>
      ) : (
        <div className={styles.tableBox}>
          <table className={styles.table} data-testid="leaderboard-table">
            <caption className={styles.sr}>{overall ? "Overall" : selectedLeague} leaderboard standings</caption>
            <thead><tr>
              {showRank && <Display field={rankField}><th scope="col" aria-sort={sortDirection("rank")}>Rank</th></Display>}
              <th scope="col" aria-sort={sortDirection("name")}>Player</th>
              <Display field="ratings"><th scope="col" aria-sort={sortDirection("rating")}>{ratingTitle}</th></Display>
              <Display field="rating_changes"><th scope="col" aria-sort={sortDirection("gain")}>{unified ? "League gain" : "Gain"}</th></Display>
              {unified ? <Display field="records"><th scope="col">Points / Diff</th></Display>
                : standings && <Display field="rating_changes"><th scope="col">Gap</th></Display>}
              <Display field="match_counts"><th scope="col" aria-sort={sortDirection("matches")}>Games</th></Display>
              <Display field="records"><th scope="col" aria-sort={sortDirection("wins")}>W-L</th></Display>
              <Display field="win_percentage"><th scope="col" aria-sort={sortDirection("win_pct")}>Win %</th></Display>
              {!overall && <Display field="qualification"><th scope="col">Qualification</th></Display>}
              <Display field="player_status"><th scope="col">Status</th></Display>
            </tr></thead>
            <tbody>
              {entries.map(entry => {
                const id = entry.player_id;
                const selected = id != null && String(id) === pinned;
                const snapshotLink = id == null ? null : pageHref(clubSlug, state, { player: String(id) }, "player-snapshot");
                return (
                  <tr key={id ?? entry.player_name} id={id != null ? `standing-${encodeURIComponent(String(id))}` : undefined}
                    data-testid="leaderboard-row" data-selected={selected} data-status={entry.is_active === false ? "inactive" : "active"}>
                    {showRank && <Display field={rankField}>
                      <td className={styles.rank}><PlayerRank row={entry} sort={state.sort} /></td>
                    </Display>}
                    <td className={styles.player}>
                      <strong id={id != null && !selected ? playerAnchor(id) : undefined}><PlayerName row={entry} clubSlug={clubSlug} /></strong>
                      {snapshotLink && (selected ? <a href="#player-snapshot">Selected ↑</a> :
                        <Link prefetch={false} href={snapshotLink} aria-label={`Show standing for ${entry.player_name}`}>Show standing</Link>)}
                    </td>
                    <Display field="ratings">
                      <td className={styles.rating} data-label={ratingTitle}>
                        {ratingLabel(entry.rating_jupr)}
                        <Display field="rating_changes"><Trend row={entry} /></Display>
                      </td>
                    </Display>
                    <Display field="rating_changes">
                      <td data-label={unified ? "League gain" : "Gain"} className={entry.rating_gain_jupr ? entry.rating_gain_jupr > 0 ? styles.up : styles.down : undefined}>
                        {signedRatingLabel(entry.rating_gain_jupr)}
                      </td>
                    </Display>
                    {unified ? <Display field="records"><td data-label="Points / Diff">{entry.points_for ?? 0} / {entry.point_differential ?? 0}</td></Display>
                      : standings && <Display field="rating_changes"><td data-label="Gap">{entry.rank === 1 ? "Leader" : ratingLabel(entry.gap_jupr)}</td></Display>}
                    <Display field="match_counts"><td data-label="Games">{matchesPlayed(entry)}</td></Display>
                    <Display field="records"><td data-label="W-L">{entry.wins ?? 0}–{entry.losses ?? 0}</td></Display>
                    <Display field="win_percentage"><td data-label="Win %">{percentLabel(entry.win_pct)}</td></Display>
                    {!overall && <Display field="qualification"><td data-label="Qualification">{qualificationLabel(entry, overall)}</td></Display>}
                    <Display field="player_status"><td data-label="Status">{entry.is_active === false ? "Inactive" : "Active"}</td></Display>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {data.pagination.total > 0 && (
        <nav aria-label="Leaderboard pages" data-testid="leaderboard-pagination" className={styles.pagination}>
          <span>Page {currentPage} of {totalPages} · {data.pagination.total} {data.pagination.total === 1 ? "player" : "players"}</span>
          <div className={styles.actions}>
            {page > 1 && <Link rel="prev" href={pageHref(clubSlug, state, { page: page - 1 }, "standings")}>Previous</Link>}
            {data.pagination.has_more && <Link rel="next" href={pageHref(clubSlug, state, { page: page + 1 }, "standings")}>Next</Link>}
          </div>
        </nav>
      )}

      {hasHighlights && <a href="#leaderboards">Back to top ↑</a>}
    </section>
  );
}
