import { Display } from "@/components/ClubDisplay";
import PublicTournamentSponsors from "@/components/PublicTournamentSponsors";
import Link from "@/components/PublicClubLink";
import PublicTournamentNav from "@/components/PublicTournamentNav";
import styles from "./TournamentResults.module.css";
import {
  getPublicTournamentResults,
  getPublicTournamentResultsIndex,
  type PublicTournamentDrawResult,
  type PublicTournamentGameResult
} from "@/lib/tournamentResultsApi";

type Props = {
  params: Promise<{ clubSlug: string }>;
  searchParams?: Promise<{
    draw?: string;
    tournament_id?: string;
    tournament?: string;
    view?: string;
    tab?: string;
  }>;
};

const cardStyle = {
  border: "1px solid #e2e8f0",
  borderRadius: "14px",
  padding: "1rem",
  background: "white"
};

const stateColors: Record<string, { color: string; background: string }> = {
  COMPLETE: { color: "#166534", background: "#dcfce7" },
  LIVE: { color: "#9a3412", background: "#ffedd5" },
  READY: { color: "#1d4ed8", background: "#dbeafe" },
  SCHEDULED: { color: "#475569", background: "#f1f5f9" }
};

const medalLabels: Record<number, string> = { 1: "Gold", 2: "Silver", 3: "Bronze" };

function drawStateLabel(state: string): string {
  const labels: Record<string, string> = {
    COMPLETE: "Final",
    LIVE: "Live",
    READY: "Ready",
    SCHEDULED: "Upcoming"
  };
  const normalized = String(state || "").trim().toUpperCase();
  return labels[normalized] || "Upcoming";
}

function gameStateLabel(state: string): string {
  const labels: Record<string, string> = {
    FINAL: "Final",
    READY: "Ready",
    PENDING: "Upcoming"
  };
  const normalized = String(state || "").trim().toUpperCase();
  return labels[normalized] || "Upcoming";
}

function drawDivisionLabel(draw: Pick<PublicTournamentDrawResult, "event_family_label" | "division_name">): string {
  const family = String(draw.event_family_label || "").trim();
  const division = String(draw.division_name || "").trim();
  if (!family) return division;
  if (!division) return family;
  if (division.toLocaleLowerCase().startsWith(family.toLocaleLowerCase())) return division;
  return `${family} · ${division}`;
}

function scheduledDayLabel(day: PublicTournamentDrawResult["scheduled_days"][number]): string {
  const label = String(day.label || "").trim();
  const eventDate = String(day.event_date || "").trim();
  if (!eventDate) return label;
  const parsed = new Date(`${eventDate.slice(0, 10)}T00:00:00Z`);
  if (Number.isNaN(parsed.getTime())) return label.includes(eventDate) ? label : `${label} · ${eventDate}`;
  const shortDate = new Intl.DateTimeFormat("en-US", {
    month: "short",
    day: "numeric",
    timeZone: "UTC"
  }).format(parsed);
  const fullDate = new Intl.DateTimeFormat("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC"
  }).format(parsed);
  const normalize = (value: string) => value.toLocaleLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
  return normalize(label).includes(normalize(shortDate)) ? label : `${label} · ${fullDate}`;
}

function dateLabel(value?: string | null): string {
  if (!value) return "Date to be announced";
  const parsed = new Date(`${String(value).slice(0, 10)}T00:00:00Z`);
  if (Number.isNaN(parsed.getTime())) return "Date to be announced";
  return new Intl.DateTimeFormat("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC"
  }).format(parsed);
}

function gameTitle(game: PublicTournamentGameResult): string {
  const playoffRounds: Record<string, string> = {
    R16: "Round of 16",
    QF: "Quarterfinal",
    QUARTERFINAL: "Quarterfinal",
    SF: "Semifinal",
    SEMIFINAL: "Semifinal",
    BRONZE: "Bronze medal match",
    FINAL: "Final"
  };
  if (game.playoff_round) {
    const round = String(game.playoff_round).trim();
    return playoffRounds[round.toUpperCase()] || "Playoff";
  }
  if (game.round_number) return `${game.pool_name ? `${game.pool_name} · ` : ""}Round ${game.round_number}`;
  return game.stage === "PLAYOFF" ? "Playoff" : "Match";
}

function scoreText(game: PublicTournamentGameResult): string {
  if (game.state !== "FINAL") return gameStateLabel(game.state);
  if (game.outcome_label) {
    return game.winner_name
      ? `${game.outcome_label} · ${game.winner_name}`
      : game.outcome_label;
  }
  if (game.score_a != null && game.score_b != null) {
    return `${game.score_a}–${game.score_b}`;
  }
  return gameStateLabel(game.state);
}

function seriesGameScoresText(game: PublicTournamentGameResult): string | null {
  if (game.state !== "FINAL") return null;
  const scores = [...(game.game_scores || [])].sort(
    (left, right) => left.game_number - right.game_number
  );
  if (!scores.length) return null;
  return scores
    .map((score) => `Game ${score.game_number}: ${score.score_a}–${score.score_b}`)
    .join(" · ");
}

function tiebreakCriterionLabel(criterion: string): string {
  const labels: Record<string, string> = {
    WINS: "Wins",
    HEAD_TO_HEAD: "Head-to-head",
    POINT_DIFFERENTIAL: "Point differential",
    HEAD_TO_HEAD_POINT_DIFFERENTIAL: "Head-to-head point differential",
    POINTS_FOR: "Total points scored",
    TEAM_NUMBER: "Team number"
  };
  const normalized = String(criterion || "").trim().toUpperCase();
  return labels[normalized] || "Tiebreak";
}

function tiebreakOutcomeLabel(outcome: string, detail: string): string {
  if (/not applied/i.test(detail)) return "Skipped";
  const labels: Record<string, string> = {
    RESOLVED: "Tie broken",
    PARTIAL: "Some teams ranked",
    PARTIALLY_RESOLVED: "Some teams ranked",
    UNRESOLVED: "Still tied",
    NOT_APPLIED: "Skipped",
    SKIPPED: "Skipped",
    FALLBACK: "Team-number tiebreak"
  };
  const normalized = String(outcome || "").trim().toUpperCase();
  return labels[normalized] || "Tiebreak";
}

function StandingsTable({
  draw,
  title = "Standings",
  subtitle
}: {
  draw: PublicTournamentDrawResult;
  title?: string;
  subtitle?: string;
}) {
  const tiebreakExplanations = draw.tiebreak_explanations || [];
  const rankingPolicyDescription = draw.ranking_policy?.description?.trim() || null;
  const rankingCriteria = draw.ranking_policy?.criteria || [];
  const tiebreakCriteria = rankingCriteria.filter(
    (criterion) => String(criterion).trim().toUpperCase() !== "WINS"
  );
  return (
    <section>
      <h3>{title}</h3>
      {subtitle ? <p style={{ color: "#475569" }}>{subtitle}</p> : null}
      <div style={{ overflowX: "auto" }}>
        <table style={{ width: "100%", borderCollapse: "collapse" }}>
          <thead>
            <tr>
              {["Rank", "Team / player", "Wins", "Losses", "Points for", "Points against", "Difference"].map((label) => (
                <th key={label} scope="col" style={{ textAlign: label === "Team / player" ? "left" : "right", padding: "0.45rem", borderBottom: "1px solid #cbd5e1" }}>{label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {draw.standings.map((row) => (
              <tr key={row.public_team_key}>
                <td style={{ textAlign: "right", padding: "0.45rem" }}>{row.rank ?? "—"}</td>
                <th scope="row" style={{ textAlign: "left", padding: "0.45rem" }}>
                  {row.team_name}{row.retired ? " · Withdrawn" : ""}
                </th>
                <Display field="records"><td style={{ textAlign: "right", padding: "0.45rem" }}>{row.wins ?? 0}</td></Display>
                <Display field="records"><td style={{ textAlign: "right", padding: "0.45rem" }}>{row.losses ?? 0}</td></Display>
                <td style={{ textAlign: "right", padding: "0.45rem" }}>{row.points_for ?? 0}</td>
                <td style={{ textAlign: "right", padding: "0.45rem" }}>{row.points_against ?? 0}</td>
                <td style={{ textAlign: "right", padding: "0.45rem" }}>{row.differential ?? 0}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {tiebreakExplanations.length ? (
        <details
          data-testid="public-tiebreak-explanation"
          aria-label={`How tied teams were ranked in ${draw.name}`}
          style={{
            marginTop: "0.75rem",
            border: "1px solid #bfdbfe",
            borderRadius: "10px",
            background: "#eff6ff",
            color: "#172554",
            minWidth: 0
          }}
        >
          <summary
            style={{
              cursor: "pointer",
              padding: "0.7rem 0.8rem",
              fontWeight: 800,
              overflowWrap: "anywhere"
            }}
          >
            How tied teams were ranked
            <span
              style={{
                marginLeft: "0.45rem",
                color: "#1d4ed8",
                fontSize: "0.78rem",
                whiteSpace: "nowrap"
              }}
            >
              {draw.round_robin_complete ? "Final" : "Provisional"} · {tiebreakExplanations.length} {tiebreakExplanations.length === 1 ? "tie" : "ties"}
            </span>
          </summary>
          <div style={{ padding: "0 0.8rem 0.75rem" }}>
            {rankingPolicyDescription ? (
              <p style={{ margin: "0 0 0.35rem", color: "#334155", fontSize: "0.82rem" }}>
                {rankingPolicyDescription}
              </p>
            ) : null}
            {!rankingPolicyDescription && tiebreakCriteria.length ? (
              <p style={{ margin: "0 0 0.35rem", color: "#334155", fontSize: "0.82rem" }}>
                <strong>Ties are decided by:</strong>{" "}
                {tiebreakCriteria.map(tiebreakCriterionLabel).join(", then ")}.
              </p>
            ) : null}
            <p style={{ margin: "0 0 0.15rem", color: "#334155", fontSize: "0.82rem", fontWeight: 700 }}>
              {draw.round_robin_complete
                ? "These are the final round-robin standings."
                : "Provisional — this order may change until round-robin play is complete."}
            </p>
            {tiebreakExplanations.map((explanation, explanationIndex) => (
              <article
                key={`${explanation.title}:${explanationIndex}`}
                style={{
                  paddingTop: "0.65rem",
                  borderTop: "1px solid #bfdbfe",
                  overflowWrap: "anywhere"
                }}
              >
                <h4 style={{ margin: 0, color: "#0f172a", fontSize: "0.95rem" }}>{explanation.title}</h4>
                <p style={{ margin: "0.2rem 0 0", color: "#334155", fontSize: "0.86rem" }}>{explanation.summary}</p>
                <ol
                  aria-label={`Tie-break steps for ${explanation.title} in ${draw.name}`}
                  style={{ margin: "0.5rem 0 0", paddingLeft: "1.25rem", color: "#334155", fontSize: "0.82rem" }}
                >
                  {(explanation.steps || []).map((step, stepIndex) => (
                    <li key={`${step.criterion}:${stepIndex}`} style={{ marginTop: stepIndex ? "0.35rem" : 0 }}>
                      <span style={{ display: "flex", alignItems: "center", gap: "0.35rem", flexWrap: "wrap", marginBottom: "0.1rem" }}>
                        <strong>{tiebreakCriterionLabel(step.criterion)}</strong>
                        <span
                          style={{
                            border: "1px solid #bfdbfe",
                            borderRadius: "999px",
                            padding: "0.05rem 0.35rem",
                            background: "#dbeafe",
                            color: "#1e40af",
                            fontSize: "0.68rem",
                            fontWeight: 800,
                            textTransform: "uppercase"
                          }}
                        >
                          {tiebreakOutcomeLabel(step.outcome, step.detail)}
                        </span>
                      </span>
                      <span>{step.detail}</span>
                    </li>
                  ))}
                </ol>
              </article>
            ))}
          </div>
        </details>
      ) : null}
    </section>
  );
}

function DrawResults({ draw }: { draw: PublicTournamentDrawResult }) {
  const badge = stateColors[draw.state] || stateColors.SCHEDULED;
  return (
    <article style={{ ...cardStyle, marginBottom: "1rem" }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "flex-start",
          gap: "0.75rem",
          flexWrap: "wrap"
        }}
      >
        <div>
          <p style={{ color: "#2563eb", fontWeight: 800, margin: 0 }}>
            {drawDivisionLabel(draw)}
          </p>
          <h2 style={{ margin: "0.25rem 0" }}>{draw.name}</h2>
          <p style={{ color: "#64748b", margin: 0 }}>
            {draw.scheduled_days
              .map(scheduledDayLabel)
              .join(" · ") || "Schedule to be announced"}
          </p>
        </div>
        <span
          style={{
            borderRadius: "999px",
            padding: "0.3rem 0.65rem",
            fontWeight: 800,
            color: badge.color,
            background: badge.background
          }}
        >
          {drawStateLabel(draw.state)}
        </span>
      </div>

      {draw.podium.length ? (
        <section aria-label={`${draw.name} medalists`}>
          <h3>Medalists</h3>
          <ol style={{ display: "grid", gap: "0.4rem", paddingLeft: "1.5rem" }}>
            {draw.podium.map((entry) => (
              <li key={`${entry.placement}:${entry.team_name}`}>
                <strong>{entry.medal || `Place ${entry.placement}`}</strong>: {entry.team_name}
              </li>
            ))}
          </ol>
        </section>
      ) : null}

      {draw.pool_standings?.length ? (
        <section aria-label="Pool standings">
          <p style={{ color: "#475569" }}>
            Each pool is ranked separately. Playoff places are confirmed by the tournament director.
          </p>
          {draw.pool_standings.map((pool) => (
            <StandingsTable
              key={pool.public_pool_key}
              draw={{
                ...draw,
                name: pool.name,
                standings: pool.standings,
                round_robin_complete: pool.round_robin_complete,
                tiebreak_explanations: pool.tiebreak_explanations
              }}
              title={`${pool.name} standings`}
              subtitle={`${pool.standings.length} teams · ${pool.advance_count} playoff place${pool.advance_count === 1 ? "" : "s"} · ${pool.round_robin_complete ? "Pool play complete" : "Provisional standings"}`}
            />
          ))}
        </section>
      ) : draw.standings.length ? <StandingsTable draw={draw} /> : null}

      {draw.bracket.length ? (
        <section>
          <h3>Playoff bracket</h3>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "0.65rem" }}>
            {draw.bracket.map((game) => (
              <article key={game.public_game_key} style={{ border: "1px solid #cbd5e1", borderRadius: "10px", padding: "0.75rem", background: "#f8fafc" }}>
                <strong>{gameTitle(game)}</strong>
                <p style={{ margin: "0.4rem 0" }}>{game.team_a_name} vs. {game.team_b_name}</p>
                <Display field="result_scores"><p style={{ margin: 0, fontWeight: 800 }}>{scoreText(game)}</p></Display>
                {seriesGameScoresText(game) ? (
                  <Display field="result_scores"><p style={{ margin: "0.25rem 0 0", color: "#475569", fontSize: "0.85rem" }}>
                    {seriesGameScoresText(game)}
                  </p></Display>
                ) : null}
              </article>
            ))}
          </div>
        </section>
      ) : null}

      <section>
        <h3>Completed scores</h3>
        {draw.scores.length ? (
          <div style={{ display: "grid", gap: "0.5rem" }}>
            {draw.scores.map((game) => (
              <div key={game.public_game_key} style={{ display: "flex", justifyContent: "space-between", gap: "0.75rem", flexWrap: "wrap", borderBottom: "1px solid #e2e8f0", paddingBottom: "0.5rem" }}>
                <span><strong>{gameTitle(game)}</strong> · {game.team_a_name} vs. {game.team_b_name}</span>
                <span style={{ textAlign: "right" }}>
                  <Display field="result_scores"><strong>{scoreText(game)}</strong></Display>
                  {seriesGameScoresText(game) ? (
                    <Display field="result_scores"><small style={{ display: "block", marginTop: "0.2rem", color: "#475569" }}>
                      {seriesGameScoresText(game)}
                    </small></Display>
                  ) : null}
                </span>
              </div>
            ))}
          </div>
        ) : (
          <p style={{ color: "#64748b" }}>No scores yet.</p>
        )}
      </section>
    </article>
  );
}

type CompletedSummary = Pick<PublicTournamentDrawResult, "name" | "event_family_label" | "podium"> & { division_name?: string };

function CompletedDrawCard({ draw, href }: { draw: CompletedSummary; href: string }) {
  const podium = [...draw.podium].sort((left, right) => (left.placement ?? 99) - (right.placement ?? 99));
  const division = drawDivisionLabel({ ...draw, division_name: draw.division_name || "" });
  return (
    <Link href={href} prefetch={false} className={styles.completedCard} aria-label={`View full results for ${draw.name}`}>
      <div>
        {division && division !== draw.name ? <p className={styles.division}>{division}</p> : null}
        <h3 className={styles.drawTitle}>{draw.name}</h3>
      </div>
      {podium.length ? (
        <ol className={styles.podium} aria-label={`${draw.name} podium`}>
          {podium.map((entry) => (
            <li key={`${entry.placement}:${entry.team_name}`} className={styles.podiumRow}>
              <span className={styles.medal} data-placement={entry.placement}>
                {entry.medal || medalLabels[entry.placement ?? 0] || `Place ${entry.placement ?? "—"}`}
              </span>
              <span>{entry.team_name}</span>
            </li>
          ))}
        </ol>
      ) : <p className={styles.emptyPodium}>Podium to be confirmed.</p>}
      <span className={styles.resultsLink}>View full results <span aria-hidden="true">→</span></span>
    </Link>
  );
}

export default async function TournamentResultsPage(props: Props) {
  const searchParams = await props.searchParams;
  const params = await props.params;
  const tournamentId = String(searchParams?.tournament_id || searchParams?.tournament || "").trim();
  const view = searchParams?.view === "past" ? "past" : "current";

  if (!tournamentId) {
    const { data, error } = await getPublicTournamentResultsIndex(
      params.clubSlug,
      view
    );
    return (
      <section>
        <p style={{ margin: "0 0 0.5rem", color: "#2563eb", fontWeight: 800, textTransform: "uppercase", letterSpacing: "0.08em", fontSize: "0.78rem" }}>Tournament results</p>
        <h1 style={{ marginTop: 0 }}>Choose a tournament</h1>
        <p style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
          <Link href={`/clubs/${params.clubSlug}/tournament-results`}>Current tournaments</Link>
          <Link href={`/clubs/${params.clubSlug}/tournament-results?view=past`}>Past tournaments</Link>
          <Link href={`/clubs/${params.clubSlug}/tournaments`}>Tournament Home</Link>
        </p>
        {error ? <p role="alert" style={{ color: "#b91c1c" }}>Tournament results are unavailable right now. Please try again shortly.</p> : null}
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: "0.75rem" }}>
          {(data?.tournaments || []).map((tournament) => (
            <article key={tournament.id} style={cardStyle}>
              <h2 style={{ marginTop: 0 }}>{tournament.name}</h2>
              <p style={{ color: "#475569" }}>{dateLabel(tournament.start_date)}{tournament.end_date ? ` – ${dateLabel(tournament.end_date)}` : ""}</p>
              <Link href={`/clubs/${params.clubSlug}/tournament-results?tournament_id=${encodeURIComponent(tournament.id)}${view === "past" ? "&view=past" : ""}`} style={{ fontWeight: 800 }}>View results</Link>
            </article>
          ))}
        </div>
        {!error && !data?.tournaments.length ? (
          <p>{view === "past" ? "No past tournament results yet." : "No current tournament results yet."}</p>
        ) : null}
      </section>
    );
  }

  const { data, error, status } = await getPublicTournamentResults(
    params.clubSlug,
    tournamentId
  );
  if (error || !data) {
    const missing = status === 404;
    return (
      <section>
        <h1>{missing ? "Tournament results not found" : "Tournament results unavailable"}</h1>
        <p role="alert" style={{ color: "#b91c1c" }}>
          {missing
            ? "We couldn’t find those tournament results. They may no longer be public."
            : "We couldn’t load those tournament results. Please try again shortly."}
        </p>
        <Link href={`/clubs/${params.clubSlug}/tournament-results${view === "past" ? "?view=past" : ""}`}>Choose another tournament</Link>
      </section>
    );
  }

  const currentDraws = data.draws
    .filter((draw) => draw.state === "LIVE" || draw.state === "READY")
    .sort((left, right) => Number(right.state === "LIVE") - Number(left.state === "LIVE"));
  const selectedDrawKey = String(searchParams?.draw || "").trim();
  const selectedCurrentDraw = currentDraws.find((draw) => draw.public_draw_key === selectedDrawKey)
    || currentDraws[0]
    || null;
  const completedDraws = data.draws.filter((draw) => draw.state === "COMPLETE");
  const upcomingDraws = data.draws.filter((draw) => draw.state === "SCHEDULED");
  const teamDraws = data.team_draws ?? [];
  const completedTeams = teamDraws.filter(draw => draw.state === "COMPLETE");
  const liveTeams = teamDraws.filter(draw => draw.state === "LIVE");
  const completedCount = completedDraws.length + completedTeams.length;
  const liveCount = currentDraws.length + upcomingDraws.length + liveTeams.length;
  const teamHref = (drawId: string) =>
    `/clubs/${params.clubSlug}/tournament-team-results/${encodeURIComponent(data.tournament.id)}/${encodeURIComponent(drawId)}`;
  const selectedCompletedDraw = completedDraws.find((draw) => draw.public_draw_key === selectedDrawKey) || null;
  const resultsTab = selectedCompletedDraw || searchParams?.tab === "completed"
    || (!searchParams?.tab && !liveCount && completedCount)
    ? "completed"
    : "live";
  const resultsHref = (tab: "live" | "completed", publicDrawKey?: string) => {
    const query = new URLSearchParams({ tournament_id: data.tournament.id, tab });
    if (publicDrawKey) query.set("draw", publicDrawKey);
    if (view === "past") query.set("view", "past");
    return `/clubs/${params.clubSlug}/tournament-results?${query.toString()}`;
  };
  const drawHref = (publicDrawKey: string) => {
    const query = new URLSearchParams({
      tournament_id: data.tournament.id,
      draw: publicDrawKey
    });
    if (view === "past") query.set("view", "past");
    return `/clubs/${params.clubSlug}/tournament-results?${query.toString()}`;
  };
  const registrationSlug = data.tournament.settings.registration_slug || null;
  return (
    <section>
      <p style={{ margin: "0 0 0.75rem" }}>
        <Link href={`/clubs/${params.clubSlug}/tournament-results${data.tournament.status === "COMPLETED" ? "?view=past" : ""}`}>← Choose another tournament</Link>
      </p>
      <p style={{ margin: "0 0 0.5rem", color: "#2563eb", fontWeight: 800, textTransform: "uppercase", letterSpacing: "0.08em", fontSize: "0.78rem" }}>Live & Results</p>
      <PublicTournamentSponsors clubSlug={params.clubSlug} tournamentId={data.tournament.id} placement="header" title={data.tournament.name} />
      <p style={{ color: "#475569", maxWidth: "52rem" }}>Follow live scores, standings, brackets, and medal winners.</p>
      <PublicTournamentNav
        clubSlug={params.clubSlug}
        tournamentName={data.tournament.name}
        tournamentId={data.tournament.id}
        registrationSlug={registrationSlug}
        active="results"
      />
      <nav aria-label="Result views" className={styles.tabs}>
        <Link href={resultsHref("live")} prefetch={false} scroll={false} className={styles.tab} aria-current={resultsTab === "live" ? "page" : undefined}>
          Live &amp; upcoming <span className={styles.count}>{liveCount}</span>
        </Link>
        <Link href={resultsHref("completed")} prefetch={false} scroll={false} className={styles.tab} aria-current={resultsTab === "completed" ? "page" : undefined}>
          Completed <span className={styles.count}>{completedCount}</span>
        </Link>
      </nav>
      {resultsTab === "live" && currentDraws.length ? (
        <section aria-labelledby="current-draws-title" style={{ marginBottom: "1.25rem" }}>
          <h2 id="current-draws-title" style={{ marginBottom: "0.25rem" }}>Current draws</h2>
          <p style={{ color: "#475569", marginTop: 0 }}>Choose a draw to see its live standings, scores, and bracket.</p>
          <nav
            aria-label="Current tournament draws"
            style={{
              display: "flex",
              gap: "0.6rem",
              overflowX: "auto",
              padding: "0.15rem 0 0.55rem",
              marginBottom: "0.75rem"
            }}
          >
            {currentDraws.map((draw) => {
              const selected = selectedCurrentDraw?.public_draw_key === draw.public_draw_key;
              const badge = stateColors[draw.state] || stateColors.READY;
              return (
                <Link
                  key={draw.public_draw_key}
                  href={drawHref(draw.public_draw_key)}
                  prefetch={false}
                  scroll={false}
                  aria-current={selected ? "page" : undefined}
                  style={{
                    display: "grid",
                    gap: "0.15rem",
                    flex: "0 0 auto",
                    minWidth: "min(18rem, 76vw)",
                    padding: "0.7rem 0.85rem",
                    border: selected ? "2px solid #2563eb" : "1px solid #cbd5e1",
                    borderRadius: "12px",
                    background: selected ? "#eff6ff" : "#ffffff",
                    color: "#0f172a",
                    textDecoration: "none",
                    boxShadow: selected ? "0 0 0 2px rgb(37 99 235 / 10%)" : "none"
                  }}
                >
                  <strong>{drawDivisionLabel(draw)}</strong>
                  <span style={{ color: "#475569", fontSize: "0.9rem" }}>{draw.name}</span>
                  <span style={{ color: badge.color, fontSize: "0.78rem", fontWeight: 850 }}>{drawStateLabel(draw.state)}</span>
                </Link>
              );
            })}
          </nav>
          {selectedCurrentDraw ? <DrawResults draw={selectedCurrentDraw} /> : null}
        </section>
      ) : null}
      {resultsTab === "live" && liveTeams.length > 0 ? (
        <section aria-labelledby="team-draws-title">
          <h2 id="team-draws-title">Team draws</h2>
          <div className={styles.completedGrid}>
            {liveTeams.map(draw => (
              <Link key={draw.id} href={teamHref(draw.id)} prefetch={false} className={styles.completedCard}>
                <h3 className={styles.drawTitle}>{draw.name}</h3>
                <span className={styles.resultsLink}>View standings and bracket →</span>
              </Link>
            ))}
          </div>
        </section>
      ) : null}
      {resultsTab === "completed" ? (
        <section aria-labelledby="completed-draws-title">
          {selectedCompletedDraw ? (
            <>
              <h2 id="completed-draws-title" className={styles.srOnly}>Completed draw results</h2>
              <p><Link href={resultsHref("completed")} className={styles.backLink}>← Completed draws</Link></p>
              <DrawResults draw={selectedCompletedDraw} />
            </>
          ) : (
            <>
              <h2 id="completed-draws-title">Completed draws</h2>
              {completedCount ? (
                <div className={styles.completedGrid}>
                  {completedTeams.map(draw => <CompletedDrawCard key={draw.id} draw={draw} href={teamHref(draw.id)} />)}
                  {completedDraws.map((draw) => <CompletedDrawCard key={draw.public_draw_key} draw={draw} href={resultsHref("completed", draw.public_draw_key)} />)}
                </div>
              ) : <p className={styles.emptyPodium}>No completed draws yet. Finished draws and their podiums will appear here.</p>}
            </>
          )}
        </section>
      ) : null}
      {resultsTab === "live" && upcomingDraws.length ? (
        <section aria-labelledby="upcoming-draws-title">
          <h2 id="upcoming-draws-title">Upcoming draws</h2>
          {upcomingDraws.map((draw) => <DrawResults key={draw.public_draw_key} draw={draw} />)}
        </section>
      ) : null}
      {resultsTab === "live" && completedCount > 0 && !liveCount ? (
        <p>All draws are complete. <Link href={resultsHref("completed")}>See completed draws and podiums.</Link></p>
      ) : null}
      {!liveCount && !completedCount && resultsTab === "live" ? <article style={cardStyle}><h2 style={{ marginTop: 0 }}>No results yet</h2><p style={{ color: "#475569", marginBottom: 0 }}>Results will appear after organizers publish them.</p></article> : null}
      <p><Link href={`/clubs/${params.clubSlug}/tournament-team-results`}>Four-player team results</Link></p>
      <PublicTournamentSponsors clubSlug={params.clubSlug} tournamentId={data.tournament.id} placement="footer" />
    </section>
  );
}
