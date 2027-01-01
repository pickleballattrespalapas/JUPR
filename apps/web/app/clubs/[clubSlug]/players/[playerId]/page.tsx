import PlayerCardActions, { type CardMetric } from "./PlayerCardActions";
import styles from "./profile.module.css";
import { getPublicSiteShell } from "@/lib/clubSiteServer";
import { visible, type DisplayKey } from "@/lib/clubSite";
import { publicLeagueResultsHref } from "@/components/PublicLeagueNav";
import MedalCard from "@/components/MedalCard";
import medalStyles from "@/components/ClubChampionshipHighlights.module.css";
import PublicControls from "@/components/PublicControls";
import { Display } from "@/components/ClubDisplay";
import Link from "@/components/PublicClubLink";
import { getClubLeagueResults, getClubPlayerProfile, type LeagueAwardProgressRow, type LeagueResultsResponse, type PublicMatch, type PublicRatingHistoryPoint, type PublicRelationship, type PublicTrophy } from "@/lib/api";
import { publicSocialEventTypeLabel } from "@/lib/publicMatchLabels";

type PlayerProfilePageProps = {
  params: Promise<{ clubSlug: string; playerId: string }>;
  searchParams?: Promise<Record<string, string | string[] | undefined>>;
};

type SectionKey = "overview" | "ratings" | "positions" | "trophies" | "social" | "matches";
type HistoryKey = "recent" | "all";
const HISTORY_PAGE_SIZE = 50;
type PlayerAwardPlacement = LeagueAwardProgressRow & { eligible_count?: number | null };

const cardStyle = { border: "1px solid #e2e8f0", borderRadius: "14px", padding: "1rem", background: "white" };
const thStyle = { textAlign: "left" as const, borderBottom: "1px solid #cbd5e1", padding: "0.6rem", whiteSpace: "nowrap" as const, color: "#475569", fontSize: "0.82rem" };
const tdStyle = { borderBottom: "1px solid #e2e8f0", padding: "0.6rem", whiteSpace: "nowrap" as const };
const pillStyle = { border: "1px solid #cbd5e1", borderRadius: "999px", padding: "0.45rem 0.75rem", color: "#0f172a", textDecoration: "none" };

const tournamentTrophyContexts = new Set(["tournament", "tournament_award", "tournament_podium", "podium"]);
const leagueTrophyContexts = new Set(["league", "league_award", "league_end", "league_end_award", "season_award"]);
const tournamentTrophyBadges = new Set(["podium", "tournament_champion", "tournament_runner_up", "tournament_third_place"]);
const leagueTrophyBadges = new Set([
  "podium", "league_champion", "league_runner_up", "league_third_place",
  "top_performer_highest_rating", "top_performer_most_improved", "top_performer_best_win_pct", "top_performer_most_wins",
]);

// Cached or older API responses must obey the same Trophy Case display rule.
function isTrophyCaseAward(trophy: PublicTrophy): trophy is PublicTrophy & { placement: 1 | 2 | 3 } {
  if (typeof trophy.placement !== "number" || !Number.isInteger(trophy.placement) || trophy.placement < 1 || trophy.placement > 3) return false;
  const context = (trophy.context_type || "").trim().toLowerCase();
  const badge = trophy.badge_id.trim().toLowerCase();
  if (context === "interclub") return trophy.award_key === "division_champion" || trophy.award_key === "club_cup_champion";
  return (tournamentTrophyContexts.has(context) && tournamentTrophyBadges.has(badge))
    || (leagueTrophyContexts.has(context) && leagueTrophyBadges.has(badge));
}

function firstParam(searchParams: Awaited<PlayerProfilePageProps["searchParams"]>, key: string): string | null {
  const value = searchParams?.[key];
  if (Array.isArray(value)) return value[0] ?? null;
  return value ?? null;
}

function normalizeSection(value: string | null): SectionKey {
  if (value === "awards") return "trophies";
  if (value === "ratings" || value === "positions" || value === "trophies" || value === "social" || value === "matches") return value;
  return "overview";
}

function normalizeHistory(value: string | null): HistoryKey {
  return value === "all" ? "all" : "recent";
}

function pageHref({ clubSlug, playerId, section, league, history, page }: { clubSlug: string; playerId: string; section?: SectionKey | null; league?: string | null; history?: HistoryKey | null; page?: number }): string {
  const params = new URLSearchParams();
  if (section && section !== "overview") params.set("section", section);
  if (league) params.set("league", league);
  if (history === "all") params.set("history", "all");
  if (history === "all" && page && page > 1) params.set("page", String(page));
  const query = params.toString();
  return `/clubs/${clubSlug}/players/${encodeURIComponent(playerId)}${query ? `?${query}` : ""}`;
}

function ratingLabel(value?: number | null, missing = "—"): string {
  return value == null || Number.isNaN(Number(value)) ? missing : Number(value).toFixed(3);
}

function signedRating(value?: number | null): string {
  if (value == null || Number.isNaN(Number(value))) return "—";
  return `${Number(value) >= 0 ? "+" : ""}${Number(value).toFixed(3)}`;
}

function pctLabel(wins?: number | null, losses?: number | null): string {
  const total = (wins ?? 0) + (losses ?? 0);
  return total ? `${(((wins ?? 0) / total) * 100).toFixed(1)}%` : "—";
}

function formatDate(value?: string | null): string {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value).slice(0, 10) : date.toISOString().slice(0, 10);
}

function teamLabel(clubSlug: string, players: Array<{ id?: string | number | null; name: string }>) {
  return players.length ? (
    <>{players.map((player, index) => <span key={`${player.id ?? player.name}-${index}`}>{index ? " / " : ""}{player.id != null ? <Link href={`/clubs/${clubSlug}/players/${player.id}`}>{player.name}</Link> : player.name}</span>)}</>
  ) : "—";
}

function matchScore(match: PublicMatch): string {
  return match.score_t1 == null || match.score_t2 == null ? "—" : `${match.score_t1}–${match.score_t2}`;
}

function sectionVisible(active: SectionKey, section: SectionKey): boolean {
  return active === section;
}

function gameLabel(value: number): string {
  return `${value} ${value === 1 ? "game" : "games"}`;
}

function isLeagueName(value?: string | null): value is string {
  const normalized = String(value || "").trim().toLowerCase();
  return Boolean(normalized) && !["overall", "popup", "pop up"].includes(normalized) && !normalized.startsWith("tournament ·");
}

function playerAwardPlacements(result: LeagueResultsResponse | null, playerId: string | number): PlayerAwardPlacement[] {
  const races = result?.award_progress.races || [];
  if (races.length) {
    return races.flatMap((race) => (race.entries || [])
      .filter((entry) => String(entry.player_id ?? "") === String(playerId))
      .map((entry) => ({ ...entry, eligible_count: race.eligible_count ?? race.entries.length })));
  }
  return (result?.award_progress.awards || [])
    .filter((award) => String(award.player_id ?? "") === String(playerId));
}

function relationshipCard(clubSlug: string, title: string, testId: string, relationship?: PublicRelationship | null) {
  return (
    <article style={cardStyle} data-testid={testId}>
      <strong>{title}</strong>
      {relationship ? (
        <><h3 style={{ marginBottom: "0.25rem" }}><Link href={`/clubs/${clubSlug}/players/${relationship.player_id}`}>{relationship.player_name}</Link></h3><p style={{ margin: 0, color: "#475569" }}>{relationship.matches} matches · {relationship.wins}-{relationship.losses} · {relationship.win_pct?.toFixed(1) ?? "—"}%</p></>
      ) : <p style={{ color: "#475569" }}>Not enough match history yet.</p>}
    </article>
  );
}

function RatingTrend({ points, clubSlug }: { points: PublicRatingHistoryPoint[]; clubSlug: string }) {
  const known = points.filter((point) => point.rating_after_jupr != null);
  if (!known.length) return <p data-testid="player-rating-trend-empty" style={{ color: "#475569" }}>No rating history is available yet.</p>;
  const values = known.map((point) => Number(point.rating_after_jupr));
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(max - min, 0.05);
  const width = 720;
  const height = 190;
  const padding = 24;
  const coordinates = known.map((point, index) => {
    const x = known.length === 1 ? width / 2 : padding + (index / (known.length - 1)) * (width - padding * 2);
    const y = height - padding - ((Number(point.rating_after_jupr) - min) / span) * (height - padding * 2);
    return { point, x, y };
  });
  const series = [
    { format: "doubles", label: "Doubles", color: "#2563eb" },
    { format: "singles", label: "Singles", color: "#7c3aed" }
  ].map((definition) => ({
    ...definition,
    coordinates: coordinates.filter(({ point }) => point.match_format === definition.format)
  })).filter((item) => item.coordinates.length > 0);
  return (
    <div data-testid="player-rating-trend" style={{ overflowX: "auto" }}>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Separate doubles and singles JUPR trends by rated match" style={{ width: "100%", height: "auto", border: "1px solid #e2e8f0", borderRadius: "10px", background: "#f8fafc" }}>
        <line x1={padding} y1={height - padding} x2={width - padding} y2={height - padding} stroke="#cbd5e1" />
        {series.map((item) => item.coordinates.length > 1 ? <polyline key={item.format} data-rating-series={item.format} points={item.coordinates.map(({ x, y }) => `${x},${y}`).join(" ")} fill="none" stroke={item.color} strokeWidth="4" strokeLinejoin="round" /> : null)}
        {series.flatMap((item) => item.coordinates.map(({ point, x, y }) => <circle key={`${item.format}-${point.match_id ?? point.match_number}-${point.match_number}`} data-rating-point={item.format} cx={x} cy={y} r="5" fill={item.color}><title>{`${formatDate(point.date)} · ${item.label} · ${ratingLabel(point.rating_after_jupr)}`}</title></circle>))}
      </svg>
      <p style={{ margin: "0.45rem 0 0", color: "#475569", fontSize: "0.88rem" }}>{series.map((item, index) => <span key={item.format}>{index ? " · " : ""}<span aria-hidden="true" style={{ color: item.color }}>●</span> {item.label}</span>)}. Each format has its own line so a switch between doubles and singles never looks like a rating jump or drop.</p>
      <ul style={{ display: "none" }}>{known.map((point) => <li key={`trend-${point.match_id ?? point.match_number}`}><Link href={`/clubs/${clubSlug}/matches/${point.match_id}`}>{formatDate(point.date)} {point.match_format_label} {ratingLabel(point.rating_after_jupr)}</Link></li>)}</ul>
    </div>
  );
}

function Metrics({ items }: { items: CardMetric[] }) {
  if (!items.length) return null;
  return (
    <dl className={styles.metrics}>
      {items.map(({ label, value }) => (
        <div key={label}><dt>{label}</dt><dd>{value}</dd></div>
      ))}
    </dl>
  );
}

function recentGame(match: PublicMatch, id: string | number, scores: boolean) {
  const result = match.player_result === "win" ? "W" : match.player_result === "loss" ? "L" : "—";
  const side = (member: { id?: string | number | null }) => String(member.id) === String(id);
  let score = "";
  if (scores && match.score_t1 != null && match.score_t2 != null) {
    if (match.team_1.some(side)) score = `${match.score_t1}–${match.score_t2}`;
    else if (match.team_2.some(side)) score = `${match.score_t2}–${match.score_t1}`;
  }
  const outcome = result === "W" ? "Win" : result === "L" ? "Loss" : "Result unavailable";
  const label = [outcome, score, match.match_format_label, formatDate(match.date)].filter(Boolean).join(", ");
  return { id: match.id, result, score, label };
}

function LeaguePicker({ path, section, names, current, history }: {
  path: string; section: "positions" | "matches"; names: string[]; current: string | null; history?: HistoryKey;
}) {
  if (!names.length) return null;
  if (names.length === 1 && section === "positions") return <h2 className={styles.leagueTitle}>{current}</h2>;
  return (
    <form className={styles.picker} action={path} method="get">
      <input type="hidden" name="section" value={section} />
      {history === "all" && <input type="hidden" name="history" value="all" />}
      <select key={current} name="league" aria-label={section === "matches" ? "Filter matches by league" : "League"} defaultValue={current || ""}>
        {section === "matches" && <option value="">All leagues</option>}
        {names.map(name => <option key={name} value={name}>{name}</option>)}
      </select>
      <button type="submit">{section === "matches" ? "Filter" : "View league"}</button>
    </form>
  );
}

export default async function PlayerProfilePage(props: PlayerProfilePageProps) {
  const searchParams = await props.searchParams;
  const params = await props.params;
  const { clubSlug, playerId } = params;
  // The club layout and metadata already use this request-cached shell.
  const site = await getPublicSiteShell(clubSlug);
  const show = (field: DisplayKey) => visible(site?.document.display, field);
  const pages = site?.document.page_visibility;
  const enabled: Record<SectionKey, boolean> = {
    overview: true, positions: show("profile_positions"), matches: show("profile_matches"),
    trophies: show("profile_trophies"), ratings: show("profile_ratings") && show("ratings"), social: show("profile_social"),
  };
  const requestedSection = normalizeSection(firstParam(searchParams, "section"));
  const section = enabled[requestedSection] ? requestedSection : "overview";
  const requestedLeague = firstParam(searchParams, "league") || null;
  const selectedLeague = section === "matches" ? requestedLeague : null;
  const historyView = section === "matches" ? normalizeHistory(firstParam(searchParams, "history")) : "recent";
  const requestedPage = Number(firstParam(searchParams, "page") || 1);
  const historyPage = historyView === "all" && Number.isSafeInteger(requestedPage) && requestedPage > 0 && Number.isSafeInteger(requestedPage * HISTORY_PAGE_SIZE) ? requestedPage : 1;
  const { data, error } = await getClubPlayerProfile(clubSlug, playerId, {
    recent: section === "matches" ? 12 : 5, history: historyView === "all" ? HISTORY_PAGE_SIZE : 12,
    offset: (historyPage - 1) * HISTORY_PAGE_SIZE, league: selectedLeague, trophyDetails: section === "trophies",
  });
  const player = data?.player;

  if (error || !player || !data) {
    return (
      <section data-testid="player-profile-error-state">
        <h1>Player unavailable</h1>
        <p style={{ color: "#b91c1c" }}>We couldn’t load this player profile. Please try again shortly.</p>
        <p><Link href={`/clubs/${clubSlug}/players`}>Back to players</Link></p>
      </section>
    );
  }

  const leagueRatings = data.league_ratings ?? [];
  const sourceMatches = historyView === "all" ? data.match_history : data.recent_matches;
  const leagues = Array.from(new Set([...leagueRatings.map((row) => row.league_name).filter(Boolean), ...(data.history.leagues ?? []), ...data.match_history.map((match) => match.league).filter(Boolean)] as string[])).sort((a, b) => a.localeCompare(b));
  const leaguePositionNames = leagues.filter(isLeagueName);
  const matches = selectedLeague ? sourceMatches.filter((match) => match.league === selectedLeague) : sourceMatches;
  const historyTotal = data.history.filtered_matches ?? data.history.total_matches;
  const historyOffset = data.history.history_offset ?? 0;
  const currentHistoryPage = Math.floor(historyOffset / data.history.history_limit) + 1;
  const awards = data.awards;
  const trophies = awards.trophies.filter(isTrophyCaseAward);
  const social = data.social;
  const verifiedLabel = data.verified_updates.status === "enabled" ? "Player updates are on" : data.verified_updates.status === "pending" ? "Player update request is pending" : "Player updates are available";
  const verifiedAction = data.verified_updates.can_request
    ? <Link prefetch={false} href={`/clubs/${clubSlug}/verified-updates?player_id=${encodeURIComponent(String(player.id))}`}>Request player updates</Link>
    : data.verified_updates.status === "pending"
      ? <span>Club staff will review this request.</span>
      : <span>Use the preferences link in a player update email to manage notifications.</span>;
  const path = pageHref({ clubSlug, playerId });
  const name = data.identity.display_name;
  const club = data.club?.name || site?.document.name || clubSlug;
  const playerKey = encodeURIComponent(String(player.id));
  const standingHref = `/clubs/${clubSlug}/leaderboards?player=${playerKey}${player.is_active === false ? "&status=all" : ""}#leaderboard-player-${playerKey}`;
  const sectionLink = (view: SectionKey, label: string) => {
    if (!enabled[view]) return null;
    const league = view === "positions" || view === "matches" ? requestedLeague : null;
    return (
      <Link data-testid={`player-section-${view}`} prefetch={false} aria-current={view === section ? "page" : undefined}
        href={pageHref({ clubSlug, playerId, section: view, league, history: view === "matches" ? historyView : null })}>
        {label}
      </Link>
    );
  };
  const record = (wins?: number | null, losses?: number | null): CardMetric[] => [
    ...(show("records") ? [{ label: "Record", value: `${wins ?? 0}–${losses ?? 0}` }] : []),
    ...(show("win_percentage") ? [{ label: "Win rate", value: pctLabel(wins, losses) }] : []),
  ];
  const doubles: CardMetric[] = [
    ...(show("ratings") ? [{ label: "Overall rating", value: ratingLabel(player.rating_jupr, "Not rated") }] : []),
    ...record(player.wins, player.losses),
  ];
  const singles: CardMetric[] = show("singles") ? [
    ...(show("ratings") ? [{ label: "Rating", value: ratingLabel(player.singles_rating_jupr, "Not rated") }] : []),
    ...record(player.singles_wins, player.singles_losses),
  ] : [];
  const honors = enabled.trophies ? `${trophies.length} major ${trophies.length === 1 ? "honor" : "honors"}` : "";
  const games = enabled.matches ? data.recent_matches.slice(0, 5).map(match => recentGame(match, player.id, show("result_scores"))) : [];
  const showStanding = pages?.leaderboards !== "private" && show("ratings") && player.rating_jupr != null;

  // A profile can span many seasons. Only read results for one actual league
  // when the visitor explicitly opens Leagues, never for an overview or export.
  const leagueName = section !== "positions" ? null
    : requestedLeague && leaguePositionNames.includes(requestedLeague) ? requestedLeague
    : data.recent_matches.find(match => match.league && leaguePositionNames.includes(match.league))?.league ?? leaguePositionNames[0] ?? null;
  const response = leagueName ? await getClubLeagueResults(clubSlug, leagueName, null, player.id) : null;
  const result = response?.error ? null : response?.data;
  const summary = result?.player_summary;
  const correctLeague = (!result?.selected_league || result.selected_league === leagueName)
    && (!result?.league?.name || result.league.name === leagueName);
  const stats = summary && correctLeague && String(summary.player_id) === String(player.id) ? summary : null;
  const minimum = result?.league?.min_games;
  const credit = result?.award_progress.rain_game_credits?.[String(player.id)]
    ?? result?.standings?.find(row => String(row.player_id) === String(player.id))?.rain_game_credit ?? 0;
  const needed = minimum != null && stats?.games != null ? Math.max(0, minimum - stats.games - credit) : null;
  const placements = stats && result ? playerAwardPlacements(result, player.id).filter(award => {
    if (!show("win_percentage") && /win_pct/.test(award.category_key)) return false;
    if (!show("records") && /most_wins/.test(award.category_key)) return false;
    return show("ratings") || !/rating/.test(award.category_key);
  }) : [];
  const leagueMetrics = stats ? [
    ...record(stats.wins, stats.losses),
    ...(show("match_counts") ? [{ label: "Games", value: String(stats.games ?? "—") }] : []),
  ] : [];

  return (
    <section data-testid="player-profile" className={styles.profile}>
      <header className={styles.header}>
        <Link prefetch={false} href={`/clubs/${clubSlug}/players`}>‹ All players</Link>
        <h1>{name}</h1>
        <p>{club}</p>
        {(show("last_played") || show("player_status")) && <small>{[
          show("last_played") && player.last_game_at && `Last played ${formatDate(player.last_game_at)}`,
          show("player_status") && (player.is_active === false ? "Inactive" : "Active"),
        ].filter(Boolean).join(" · ")}</small>}
      </header>
      <nav className={styles.tabs} aria-label="Player profile sections">
        {sectionLink("overview", "Overview")}
        {sectionLink("matches", "Matches")}
        {sectionLink("positions", "Leagues")}
        {sectionLink("trophies", "Trophies")}
        {sectionLink("social", "Club Social")}
      </nav>

      {section === "overview" ? (
        <section data-testid="player-overview">
          <div data-testid="player-summary-cards" className={styles.stack}>
            {doubles.length > 0 && (
              <article className={styles.box}>
                <div className={styles.heading}>
                  <h2>Doubles</h2>
                  {sectionLink("ratings", "Rating history")}
                </div>
                <Metrics items={doubles} />
                {showStanding && <div className={styles.footer}>
                  <Link data-testid="player-standing" prefetch={false} href={standingHref}>View my standing →</Link>
                </div>}
              </article>
            )}

            {singles.length > 0 && (
              <details data-testid="player-singles" className={styles.box}>
                <summary>Singles{show("ratings") && <strong>{ratingLabel(player.singles_rating_jupr, "Not rated")}</strong>}</summary>
                <Metrics items={singles} />
                {player.singles_matches_played === 0 && <p className={styles.note}>No rated singles games yet.</p>}
              </details>
            )}

            {enabled.trophies && (
              <article className={styles.box}>
                <div className={styles.row}>
                  <h2>Achievements</h2>
                  <Link prefetch={false} href={pageHref({ clubSlug, playerId, section: "trophies" })}>Trophy case →</Link>
                </div>
                <p className={styles.note}>{honors}</p>
              </article>
            )}

            {enabled.matches && (
              <article className={styles.box} data-testid="player-recent-games">
                <div className={styles.heading}>
                  <h2>{games.length === 5 ? "Last 5 games" : "Recent games"}</h2>
                  <Link prefetch={false} data-testid="player-all-matches" href={pageHref({ clubSlug, playerId, section: "matches", history: "all" })}>All matches</Link>
                </div>
                {games.length ? (
                  <>
                    <ol className={styles.form} aria-label="Game results, newest first">
                      {games.map(({ id, score, result, label }, index) => {
                        const content = <><strong>{result}</strong>{score && <small>{score}</small>}</>;
                        return <li key={id ?? index}>
                          {id != null && pages?.matches !== "private"
                            ? <Link href={`/clubs/${clubSlug}/matches/${encodeURIComponent(String(id))}`} aria-label={label} title={label} prefetch={false}>{content}</Link>
                            : <span aria-label={label} title={label}>{content}</span>}
                        </li>;
                      })}
                    </ol>
                    <small className={styles.caption}>Newest first</small>
                  </>
                ) : <p className={styles.row}>No games yet.</p>}
              </article>
            )}
          </div>
          {site && pages?.players !== "private" && <PlayerCardActions key={path} card={{
            name, club, path, doubles, singles, honors, form: games.map(game => game.result),
          }} />}
        </section>
      ) : (
        <div className={styles.summary} data-testid="player-summary-cards">
          {show("ratings") && <div><strong>Doubles / overall</strong><div>{ratingLabel(player.rating_jupr, "Not rated")}</div></div>}
          {show("ratings") && show("singles") && <div><strong>Singles</strong><div>{ratingLabel(player.singles_rating_jupr, "Not rated")}</div></div>}
          {enabled.trophies && <div><strong>Major honors</strong><div>{trophies.length}</div></div>}
          {sectionLink("ratings", "Rating history")}
        </div>
      )}

      {section === "positions" && (
        <section id="positions" data-testid="player-league-positions" className={styles.stack}>
          <LeaguePicker path={path} section="positions" names={leaguePositionNames} current={leagueName} />
          {!leagueName ? <article className={styles.box}><p className={styles.row}>No league positions yet.</p></article> : (
            <>
              <article className={styles.box} data-testid="player-league-position">
                <div className={styles.heading}>
                  <h2>League stats</h2>
                  {result?.league?.match_format === "singles" && <strong>Singles</strong>}
                </div>
                {!stats ? <p className={styles.row}>We can’t show this player’s league position right now.</p> : (
                  <>
                    <Metrics items={leagueMetrics} />
                    {result?.league?.rating_mode === "overall_stats"
                      ? show("rating_changes") && <div className={styles.footer}>League gain <strong>{signedRating(stats.rating_delta_jupr)}</strong></div>
                      : show("ratings") && <div className={styles.footer}>League rating <strong>{ratingLabel(stats.rating_jupr, "Not rated")}</strong></div>}
                    {show("qualification") && needed != null && (
                      <div className={styles.footer}>
                        <span>Award eligibility
                          {show("match_counts") && minimum != null && minimum > 0 && (
                            <small>{gameLabel(minimum)} required{credit > 0 ? ` · ${credit} rain ${credit === 1 ? "credit" : "credits"}` : ""}</small>
                          )}
                        </span>
                        {needed === 0 ? <strong className={styles.eligible}>Qualified</strong>
                          : <strong>{show("match_counts") ? `${gameLabel(needed)} needed` : "Not yet qualified"}</strong>}
                      </div>
                    )}
                  </>
                )}
              </article>
              {stats && (
                <article className={styles.box}>
                  <div className={styles.heading}><h2>Award standings</h2></div>
                  {placements.length ? <ul className={styles.awards}>
                    {placements.map(award => (
                      <li key={`${award.category_key}-${award.rank}`}>
                        <span>{award.category_label}{award.metric_display && (show("rating_changes") || !/improved|gain/.test(award.category_key)) && <small>{award.metric_display}</small>}</span>
                        <strong>{award.rank != null ? `#${award.rank}` : "—"}{award.is_co_winner ? " (tie)" : ""}
                          {show("qualification") && !!award.eligible_count && <small>of {award.eligible_count} eligible</small>}
                        </strong>
                      </li>
                    ))}
                  </ul> : <p className={styles.row}>No award standings for this player yet.</p>}
                </article>
              )}
              <div className={styles.actions}>
                {pages?.leagues !== "private" && <Link prefetch={false} href={publicLeagueResultsHref(clubSlug, leagueName, "overall")}>Full league standings →</Link>}
                {enabled.matches && <Link data-testid="player-league-matches" prefetch={false} href={pageHref({ clubSlug, playerId, section: "matches", league: leagueName, history: "all" })}>View league matches →</Link>}
              </div>
            </>
          )}
        </section>
      )}

      <Display field="profile_ratings">{sectionVisible(section, "ratings") ? (
        <section id="ratings" data-testid="player-ratings" className={styles.stack}>
          <article style={cardStyle}>
            <h2 style={{ marginTop: 0 }}>Rating history</h2>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: "0.65rem", marginBottom: "1rem" }}>
              <div><strong>Starting JUPR</strong><br />{ratingLabel(data.rating_summary.starting_rating_jupr, "Not rated")}</div>
              <div><strong>Highest JUPR</strong><br />{ratingLabel(data.rating_summary.highest_rating_jupr, "Not rated")}</div>
              <div><strong>Lowest JUPR</strong><br />{ratingLabel(data.rating_summary.lowest_rating_jupr, "Not rated")}</div>
              {show("records") && <div><strong>Last 10</strong><br />{data.rating_summary.last_10_record}</div>}
              {show("rating_changes") && <div><strong>Change over last 10</strong><br />{signedRating(data.rating_summary.last_10_delta_jupr)}</div>}
              {show("records") && <div><strong>Current streak</strong><br />{data.rating_summary.current_streak ?? "—"}</div>}
            </div>
            <RatingTrend points={data.rating_history.filter(point => show("singles") || point.match_format !== "singles")} clubSlug={clubSlug} />
          </article>

          <article style={cardStyle}>
            <h2 style={{ marginTop: 0 }}>Format breakdown</h2>
            <div className={styles.table}>
              <table>
                <thead><tr>
                  <th>Format</th>
                  {show("match_counts") && <th>Matches</th>}
                  {show("records") && <th>Record</th>}
                  {show("win_percentage") && <th>Win %</th>}
                  {show("rating_changes") && <th>Rating change</th>}
                </tr></thead>
                <tbody>
                  {data.rating_breakdowns.filter(row => show("singles") || row.format !== "singles").map(row => (
                    <tr key={row.format} data-testid="player-format-row" className={styles.breakdown}>
                      <td>{row.label}</td>
                      {show("match_counts") && <td data-label="Matches">{row.matches}</td>}
                      {show("records") && <td data-label="Record">{row.wins}–{row.losses}</td>}
                      {show("win_percentage") && <td data-label="Win %">{row.win_pct == null ? "—" : `${row.win_pct.toFixed(1)}%`}</td>}
                      {show("rating_changes") && <td data-label="Change">{signedRating(row.rating_delta_jupr)}</td>}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </article>

          <article style={cardStyle}>
            <h2 style={{ marginTop: 0 }}>{leagueRatings.some(row => row.rating_mode === "overall_stats") ? "League records" : "League rating breakdown"}</h2>
            {leagueRatings.length === 0 ? <p style={{ color: "#475569" }}>No league results yet.</p> : (
              <div className={styles.table}>
                <table>
                  <thead><tr>
                    <th>League</th><th>JUPR</th>
                    {show("rating_changes") && <th>Gain</th>}
                    {show("match_counts") && <th>Matches</th>}
                    {show("records") && <th>Record</th>}
                    {show("player_status") && <th>Status</th>}
                  </tr></thead>
                  <tbody>
                    {leagueRatings.map((row, index) => (
                      <tr key={`${row.league_name ?? "league"}-${index}`} className={styles.breakdown}>
                        <td>{row.league_name ?? "Overall"}
                          {row.rating_mode === "overall_stats" && <small>Overall doubles{show("rating_changes") && " · gain from league games"}</small>}
                        </td>
                        <td data-label="JUPR">{ratingLabel(row.rating_jupr, "Not rated")}</td>
                        {show("rating_changes") && <td data-label="Gain">{signedRating(row.rating_gain_jupr)}</td>}
                        {show("match_counts") && <td data-label="Matches">{row.matches_played ?? 0}</td>}
                        {show("records") && <td data-label="Record">{row.wins ?? 0}–{row.losses ?? 0}</td>}
                        {show("player_status") && <td data-label="Status">{row.is_active === false ? "Inactive" : "Active"}</td>}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </article>
        </section>
      ) : null}</Display>

      <Display field="profile_trophies">{sectionVisible(section, "trophies") ? (
        <section id="trophies" data-testid="player-trophies" style={{ display: "grid", gap: "1rem", marginBottom: "1rem" }}>
          <article style={cardStyle}>
            <h2 style={{ marginTop: 0 }}>Trophy case</h2>
            <p style={{ color: "#475569" }}>Top-three tournament podiums and end-of-league awards.</p>
            {trophies.length === 0 ? <p style={{ color: "#475569" }}>No top-three tournament or end-of-league awards yet.</p> : (
              <div className={medalStyles.medalGrid}>
                {trophies.map((trophy, index) => {
                  const context = (trophy.context_type || "").trim().toLowerCase();
                  const tournament = tournamentTrophyContexts.has(context);
                  const leagueName = leagueTrophyContexts.has(context) && leagueRatings.some(row => row.league_name === trophy.context_label) ? trophy.context_label : null;
                  const href = trophy.results_href || (leagueName ? publicLeagueResultsHref(clubSlug, leagueName, "overall") : undefined);
                  return <MedalCard key={`${trophy.badge_id}-${trophy.earned_at}-${index}`} profile
                    placement={trophy.placement} context={trophy.context_label}
                    title={tournament ? trophy.recipient || data.identity.display_name : trophy.title}
                    division={tournament ? trophy.division || trophy.title : undefined}
                    awardDate={trophy.earned_at} resultsHref={href}
                    linkLabel={tournament ? "View full results" : href?.includes("final-results") ? "View final season results" : "View league results"} />;
                })}
              </div>
            )}
          </article>
        </section>
      ) : null}</Display>

      <Display field="profile_social">{sectionVisible(section, "social") ? (
        <section id="social" data-testid="player-social" style={{ ...cardStyle, marginBottom: "1rem" }}>
          <h2 style={{ marginTop: 0 }}>Club Social results</h2>
          {social.available ? <p><strong>{social.identity.linked ? "Club Social activity is connected to this profile." : "No Club Social activity is connected to this profile."}</strong></p> : null}
          {!social.available ? <p style={{ color: "#92400e" }}>Club Social results are unavailable right now.</p> : null}
          {social.available && social.summary ? <>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))", gap: "0.65rem", marginBottom: "1rem" }}>
              <div><strong>Events</strong><br />{social.summary.events}</div><div><strong>Matches</strong><br />{social.summary.matches}</div><div><strong>Record</strong><br />{social.summary.wins}-{social.summary.losses}</div><div><strong>Score diff</strong><br />{social.summary.score_diff >= 0 ? "+" : ""}{social.summary.score_diff}</div><div><strong>Last appearance</strong><br />{formatDate(social.summary.last_appearance)}</div>
            </div>
            {social.skill_breakdown.length ? <div style={{ overflowX: "auto", marginBottom: "1rem" }}><h3>Skill-level breakdown</h3><table style={{ width: "100%", borderCollapse: "collapse", minWidth: "620px" }}><thead><tr><th style={thStyle}>Skill</th><th style={thStyle}>Events</th><th style={thStyle}>Matches</th><th style={thStyle}>Record</th><th style={thStyle}>Score difference</th></tr></thead><tbody>{social.skill_breakdown.map((row) => <tr key={row.label}><td style={tdStyle}>{row.label}</td><td style={tdStyle}>{row.events}</td><td style={tdStyle}>{row.matches}</td><td style={tdStyle}>{row.wins}-{row.losses}</td><td style={tdStyle}>{row.score_diff >= 0 ? "+" : ""}{row.score_diff}</td></tr>)}</tbody></table></div> : null}
            <h3>Recent Club Social events</h3>
            {social.recent_events.length ? <div style={{ overflowX: "auto" }}><table style={{ width: "100%", borderCollapse: "collapse", minWidth: "700px" }}><thead><tr><th style={thStyle}>Date</th><th style={thStyle}>Event</th><th style={thStyle}>Format</th><th style={thStyle}>Skill</th><th style={thStyle}>Record</th><th style={thStyle}>Score difference</th></tr></thead><tbody>{social.recent_events.map((event, index) => <tr key={`${event.date ?? index}-${event.name}`}><td style={tdStyle}>{formatDate(event.date)}</td><td style={tdStyle}>{event.name}</td><td style={tdStyle}>{publicSocialEventTypeLabel(event.event_type)}</td><td style={tdStyle}>{event.skill_labels.join(", ")}</td><td style={tdStyle}>{event.wins}-{event.losses}</td><td style={tdStyle}>{event.score_diff >= 0 ? "+" : ""}{event.score_diff}</td></tr>)}</tbody></table></div> : <p style={{ color: "#475569" }}>No Club Social results yet.</p>}
          </> : null}
          <div style={{ borderTop: "1px solid #e2e8f0", marginTop: "1rem", paddingTop: "1rem" }}>
            <h2>Match relationships</h2>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: "1rem" }}>
              {relationshipCard(clubSlug, "Best partner", "player-best-partner", data.relationships.best_partner)}
              {relationshipCard(clubSlug, "Rival", "player-rival", data.relationships.rival)}
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: "1rem", marginTop: "1rem" }}>
              <div><h3>Frequent partners</h3>{data.relationships.partners.length ? <ul>{data.relationships.partners.map((row) => <li key={`partner-${row.player_id}`}><Link href={`/clubs/${clubSlug}/players/${row.player_id}`}>{row.player_name}</Link> · {row.matches} · {row.wins}-{row.losses}</li>)}</ul> : <p style={{ color: "#475569" }}>No doubles partners yet.</p>}</div>
              <div><h3>Frequent opponents</h3>{data.relationships.rivals.length ? <ul>{data.relationships.rivals.map((row) => <li key={`rival-${row.player_id}`}><Link href={`/clubs/${clubSlug}/players/${row.player_id}`}>{row.player_name}</Link> · {row.matches} · {row.wins}-{row.losses}</li>)}</ul> : <p style={{ color: "#475569" }}>No opponents yet.</p>}</div>
            </div>
          </div>
        </section>
      ) : null}</Display>

      <Display field="profile_matches">{sectionVisible(section, "matches") ? (
        <section id="matches" data-testid="player-match-history" style={cardStyle}>
          <h2 style={{ marginTop: 0 }}>{historyView === "all" ? "Full match history" : "Recent matches"}</h2>
          <nav className={styles.views} aria-label="Match history">
            <Link data-testid="player-history-recent" aria-current={historyView === "recent" ? "page" : undefined} href={pageHref({ clubSlug, playerId, section: "matches", league: selectedLeague, history: "recent" })}>Recent {data.history.recent_limit}</Link>
            <Link data-testid="player-history-all" aria-current={historyView === "all" ? "page" : undefined} href={pageHref({ clubSlug, playerId, section: "matches", league: selectedLeague, history: "all" })}>Full history ({historyTotal})</Link>
          </nav>
          <LeaguePicker path={path} section="matches" names={leagues} current={selectedLeague} history={historyView} />
          {matches.length === 0 ? <p data-testid="player-match-empty" style={{ color: "#475569" }}>No matches match this view.</p> : (
            <div className={styles.table} aria-label="Match results" role="region">
              <table>
                <thead><tr>
                  <th>Date</th><th>Format</th><th>Result</th><th>Team 1</th>
                  {show("result_scores") && <th>Score</th>}
                  <th>Team 2</th>
                  {show("ratings") && show("rating_changes") && <th>JUPR before → after</th>}
                  <th>League</th>
                </tr></thead>
                <tbody>{matches.map((match, index) => {
                  const detailHref = match.id != null ? `/clubs/${clubSlug}/matches/${match.id}` : `/clubs/${clubSlug}/matches`;
                  return <tr key={match.id ?? index} data-testid="player-match-row" data-format={match.match_format ?? "doubles"}>
                    <td><Link prefetch={false} href={detailHref}>{formatDate(match.date)}</Link></td>
                    <td>{match.match_format_label ?? (match.match_format === "singles" ? "Singles" : "Doubles")}</td>
                    <td>{match.player_result === "win" ? "Win" : match.player_result === "loss" ? "Loss" : "—"}</td>
                    <td className={styles.team}>
                      <span>{teamLabel(clubSlug, match.team_1)}</span>
                      {show("result_scores") && <strong>{match.score_t1 ?? "—"}</strong>}
                    </td>
                    {show("result_scores") && <td className={styles.score}><Link prefetch={false} href={detailHref}>{matchScore(match)}</Link></td>}
                    <td className={styles.team}>
                      <span>{teamLabel(clubSlug, match.team_2)}</span>
                      {show("result_scores") && <strong>{match.score_t2 ?? "—"}</strong>}
                    </td>
                    {show("ratings") && show("rating_changes") && <td className={styles.context} data-label="JUPR">{match.rating_scope === "unrated" ? "Not rated" :
                      <>{ratingLabel(match.player_rating_before_jupr)} → {ratingLabel(match.player_rating_after_jupr)} ({signedRating(match.player_rating_delta_jupr)})</>}</td>}
                    <td className={styles.context}>
                      {match.team_results && pages?.tournaments !== "private" ? (
                        <Link prefetch={false} href={`/clubs/${clubSlug}/tournament-team-results/${encodeURIComponent(match.team_results.tournament_id)}/${encodeURIComponent(match.team_results.draw_id)}`}>
                          {match.league || "Team tournament"}
                        </Link>
                      ) : match.league ?? "—"}
                    </td>
                  </tr>;
                })}</tbody>
              </table>
            </div>
          )}
          {historyView === "all" && historyTotal > 0 ? <nav data-testid="player-history-pagination" aria-label="Match history pages" style={{ display: "flex", alignItems: "center", gap: "0.75rem", flexWrap: "wrap", marginTop: "1rem" }}>
            {historyOffset > 0 ? <Link data-testid="player-history-newer" href={pageHref({ clubSlug, playerId, section: "matches", league: selectedLeague, history: "all", page: currentHistoryPage - 1 })} style={pillStyle}>Newer matches</Link> : null}
            <span>Matches {historyOffset + 1}–{historyOffset + matches.length} of {historyTotal}</span>
            {data.history.has_more ? <Link data-testid="player-history-older" href={pageHref({ clubSlug, playerId, section: "matches", league: selectedLeague, history: "all", page: currentHistoryPage + 1 })} style={pillStyle}>Older matches</Link> : null}
          </nav> : null}
        </section>
      ) : null}</Display>

      {section === "matches" && <div className={styles.actions}>
        <Link prefetch={false} href={`/clubs/${clubSlug}/matches?q=${encodeURIComponent(name)}`}>Search this player in match history</Link>
        <Link prefetch={false} href={`/clubs/${clubSlug}/match-explorer?me=${playerKey}`}>Use in Match Explorer</Link>
      </div>}
      <PublicControls label="Player updates & privacy" resetKey={path}>
        <article data-testid="player-public-identity">
          <strong>{verifiedLabel}</strong>
          <p>This profile shows the player&apos;s approved public name. Contact information and other private details are not shown.</p>
          <div className={styles.actions}>
            {verifiedAction}
            <Link prefetch={false} href={`/profile-privacy?${new URLSearchParams({ club: clubSlug, player_id: String(playerId), player_name: name })}`}>Request an alias or privacy review</Link>
          </div>
        </article>
      </PublicControls>
    </section>
  );
}
