import PublicTournamentSponsors from "@/components/PublicTournamentSponsors";
import Link from "@/components/PublicClubLink";
import { getPublicSiteShell } from "@/lib/clubSiteServer";
import { getPublicTeamTournamentResults, type PublicTeamMatchup, type PublicTeamGame } from "@/lib/tournamentTeamCompetitionApi";
import styles from "@/components/tournaments/TournamentTeamCompetition.module.css";

type Props = {
  params: Promise<{ clubSlug: string; tournamentId: string; drawId: string }>;
};

function number(value: unknown): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : 0;
}

function matchupStatusLabel(status: string): string {
  const labels: Record<string, string> = {
    COMPLETE: "Final",
    COMPLETED: "Final",
    FINAL: "Final",
    LIVE: "In progress",
    IN_PROGRESS: "In progress",
    READY: "Ready",
    LINEUPS_PENDING: "Awaiting lineups",
    TIEBREAK_REQUIRED: "Tiebreak needed",
    CORRECTION_REQUIRED: "Result under review",
    SCHEDULED: "Upcoming",
    PENDING: "Upcoming",
    BYE: "Bye",
    VOID: "No result"
  };
  return labels[String(status || "").trim().toUpperCase()] || "Status unavailable";
}

function rosterSpotLabel(slot: string): string {
  const labels: Record<string, string> = {
    MAN_1: "Men’s roster spot 1",
    MAN_2: "Men’s roster spot 2",
    WOMAN_1: "Women’s roster spot 1",
    WOMAN_2: "Women’s roster spot 2"
  };
  return labels[String(slot || "").trim().toUpperCase()] || "Roster spot";
}

function matchupTitle(matchup: { playoff_game_code?: string | null; round_number: number; slot_number: number }): string {
  const code = String(matchup.playoff_game_code || "").trim().toUpperCase();
  const labels: Record<string, string> = {
    QUALIFIER: "Final qualifier",
    F: "Final",
    FINAL: "Final",
    B: "Bronze medal match",
    BRONZE: "Bronze medal match",
    SF1: "Semifinal 1",
    SF2: "Semifinal 2",
    QF1: "Quarterfinal 1",
    QF2: "Quarterfinal 2",
    QF3: "Quarterfinal 3",
    QF4: "Quarterfinal 4"
  };
  return labels[code] || `Round ${matchup.round_number} · Match ${matchup.slot_number}`;
}

function gameLabel(game: PublicTeamGame) {
  switch (game.game_code) {
    case "WOMENS": return "Women’s doubles";
    case "MENS": return "Men’s doubles";
    case "MIXED_1": return "Mixed doubles 1";
    case "MIXED_2": return "Mixed doubles 2";
    case "TIEBREAK":
      if (game.match_format === "SINGLES_RELAY") return "Dream Breaker · Singles relay";
      if (game.match_format === "SKINNY_RELAY") return "Relay tiebreak";
      return "Singles tiebreak";
  }
}

function GameSide({ team, players, points, won, clubSlug }: {
  team: string;
  players: PublicTeamGame["players_a"];
  points: number;
  won: boolean;
  clubSlug: string;
}) {
  return (
    <div className={styles.scoreLine}>
      <span className={styles.lineup}>
        <span className={players?.length ? styles.teamCaption : undefined}>{team}</span>
        {players?.map(player => (
          <Link key={player.player_id} href={`/clubs/${clubSlug}/players/${player.player_id}`} prefetch={false}>
            {player.name}
          </Link>
        ))}
      </span>
      <span className={won ? styles.winningScore : styles.score}>{points}</span>
    </div>
  );
}

function MatchCard({ matchup, teamNames, clubSlug, showLinks }: {
  matchup: PublicTeamMatchup;
  teamNames: Map<string, string>;
  clubSlug: string;
  showLinks: boolean;
}) {
  const a = teamNames.get(matchup.team_a_id || "") || "TBD";
  const b = teamNames.get(matchup.team_b_id || "") || "TBD";
  const games = matchup.games ?? [];
  const title = matchupTitle(matchup);
  const status = matchupStatusLabel(matchup.status);
  const finished = status === "Final";
  const showTally = finished || status === "In progress" || status === "Tiebreak needed";
  const summary = (
    <>
      <span className={styles.matchTop}>
        <strong>{title}</strong>
        <span className={styles.status}>{finished && title === "Final" ? "Completed" : status}</span>
      </span>
      {([a, b] as const).map((team, side) => {
        const id = side ? matchup.team_b_id : matchup.team_a_id;
        const won = finished && id && matchup.winner_team_id === id;
        const tally = side ? matchup.team_b_game_wins : matchup.team_a_game_wins;
        return (
          <span key={side} className={styles.scoreLine}>
            <span className={won ? styles.winner : undefined}>{team}{won && <span aria-label="Winner"> ✓</span>}</span>
            <span className={won ? styles.winningScore : styles.score}>{showTally ? tally ?? "—" : "—"}</span>
          </span>
        );
      })}
    </>
  );
  if (!games.length) {
    return <article className={styles.matchCard}><div className={styles.summary}>{summary}
      {finished && <small className={styles.hint}>Individual game scores unavailable.</small>}
    </div></article>;
  }
  const doubles = games.filter(game => game.match_format === "DOUBLES");
  const hasBreaker = games.some(game => game.game_code === "TIEBREAK");
  const scored = (side: "score_a" | "score_b") => doubles.reduce((sum, g) => sum + g[side], 0);
  return (
    <details className={styles.matchCard} id={`team-match-${matchup.id}`}>
      <summary className={styles.summary}>
        {summary}
        <span className={styles.toggle}>
          <span className={styles.whenClosed}>View {games.length} {games.length === 1 ? "game" : "games"}</span>
          <span className={styles.whenOpen}>Hide games</span>
          {hasBreaker && <span className={styles.tieLabel}>{games.some(g => g.match_format === "SINGLES_RELAY") ? "Dream Breaker" : "Tiebreak"}</span>}
        </span>
      </summary>
      <ol className={styles.gameList}>
        {games.map(game => (
          <li key={game.game_code} className={game.game_code === "TIEBREAK" ? styles.decider : undefined}>
            <div className={styles.matchTop}>
              <strong>{gameLabel(game)}</strong>
              {game.match_id && showLinks ? (
                <Link prefetch={false} href={`/clubs/${clubSlug}/matches/${game.match_id}`}
                  aria-label={`${title} · ${a} vs ${b} · ${gameLabel(game)} · Game details`}>Game details →</Link>
              ) : null}
            </div>
            <GameSide clubSlug={clubSlug} team={a} players={game.players_a} points={game.score_a} won={game.score_a > game.score_b} />
            <GameSide clubSlug={clubSlug} team={b} players={game.players_b} points={game.score_b} won={game.score_b > game.score_a} />
            {game.match_format === "DOUBLES" && !game.players_a?.length && <small className={styles.hint}>Pairings unavailable</small>}
          </li>
        ))}
      </ol>
      {finished && doubles.length && games.length === (matchup.team_a_game_wins ?? 0) + (matchup.team_b_game_wins ?? 0) ? (
        <div className={styles.totals}>
          <strong>Doubles points</strong>
          <span>{a} {scored("score_a")} · {b} {scored("score_b")}</span>
        </div>
      ) : null}
    </details>
  );
}

export default async function TournamentTeamResultsDetail(props: Props) {
  const params = await props.params;
  const [{ data, error, status }, site] = await Promise.all([
    getPublicTeamTournamentResults(params.clubSlug, params.tournamentId, params.drawId),
    getPublicSiteShell(params.clubSlug)
  ]);
  const showLinks = site?.document.page_visibility?.matches !== "private";
  const missing = status === 404;
  const finalWinner = data?.bracket.find(match =>
    ["F", "FINAL"].includes((match.playoff_game_code || "").trim().toUpperCase())
  )?.winner_team_id;
  const gold = data?.podium.find(place => place.placement === 1)?.team_id;
  const teamNames = new Map(
    (data?.teams || []).map((team) => [team.id, team.name])
  );

  return (
    <section>
      <p style={{ color: "#2563eb", fontWeight: 800, marginBottom: "0.4rem" }}>
        Four-player team results
      </p>
      <PublicTournamentSponsors clubSlug={params.clubSlug} tournamentId={data?.tournament.id} placement="header" title={data?.tournament.name || (missing ? "Team results not found" : "Team tournament results")} />
      {data?.draw.name ? <h2>{data.draw.division_name || data.draw.name}</h2> : null}
      {error ? (
        <p role="alert" style={{ color: "#b91c1c" }}>
          {missing
            ? "We couldn’t find these team results. They may no longer be public."
            : "These team results are unavailable right now. Please try again shortly."}
        </p>
      ) : null}

      {data ? (
        <>
          <p><Link href={`/clubs/${params.clubSlug}/tournament-results?tournament_id=${encodeURIComponent(data.tournament.id)}`}>← All divisions</Link></p>
          <section className={styles.card} style={{ marginTop: "1rem" }}>
            <h2>Medalists</h2>
            {gold && finalWinner && gold !== finalWinner ? (
              <p>The tournament director awarded the medals shown here. The bracket records the matches as played.</p>
            ) : null}
            {data.podium.length ? (
              <ol>
                {data.podium.map((place) => (
                  <li key={place.placement} value={place.placement}>
                    <strong>{["", "Gold", "Silver", "Bronze"][place.placement]}</strong> · {place.team_name}
                  </li>
                ))}
              </ol>
            ) : (
              <p>Medal winners will appear after the final matches.</p>
            )}
          </section>

          <section className={styles.card} style={{ marginTop: "1rem" }}>
            <h2>Round-robin standings</h2>
            {data.standings.length ? <div className={styles.tableWrap}>
              <table className={styles.table}>
                <thead>
                  <tr>
                    <th>Rank</th>
                    <th>Team</th>
                    <th>Matches</th>
                    <th>Games</th>
                    <th>Difference</th>
                  </tr>
                </thead>
                <tbody>
                  {data.standings.map((row, index) => (
                    <tr key={String(row.team_id || index)}>
                      <td>{number(row.rank) || index + 1}</td>
                      <td>{String(row.team_name || "Team")}</td>
                      <td>
                        {number(row.match_wins)}–{number(row.match_losses)}
                      </td>
                      <td>
                        {number(row.game_wins)}–{number(row.game_losses)}
                      </td>
                      <td>{number(row.game_differential)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div> : <p>Standings will appear after play begins.</p>}
          </section>

          <section className={styles.card} style={{ marginTop: "1rem" }}>
            <h2>Playoff bracket</h2>
            {data.bracket.length ? (
              <div className={styles.matchGrid}>
                {data.bracket.map(matchup => (
                  <MatchCard key={matchup.id} matchup={matchup} teamNames={teamNames} clubSlug={params.clubSlug} showLinks={showLinks} />
                ))}
              </div>
            ) : (
              <p>The playoff bracket will appear when it’s ready.</p>
            )}
          </section>

          {data.round_robin?.length ? (
            <section className={styles.card} style={{ marginTop: "1rem" }}>
              <h2>Round-robin matches</h2>
              <div className={styles.matchGrid}>
                {data.round_robin.map(matchup => (
                  <MatchCard key={matchup.id} matchup={matchup} teamNames={teamNames} clubSlug={params.clubSlug} showLinks={showLinks} />
                ))}
              </div>
            </section>
          ) : null}

          <section className={styles.card} style={{ marginTop: "1rem" }}>
            <h2>Team rosters</h2>
            {data.teams.length ? <div className={styles.grid}>
              {data.teams.map((team) => (
                <article className={styles.slot} key={team.id}>
                  <h3>{team.name}</h3>
                  <ul>
                    {team.members.map((member) => (
                      <li key={member.id}>
                        {member.display_name || member.display_name_snapshot || "Player"} ·{" "}
                        {rosterSpotLabel(member.slot)}
                      </li>
                    ))}
                  </ul>
                </article>
              ))}
            </div> : <p>No team rosters are available yet.</p>}
          </section>
        </>
      ) : null}

      <p style={{ marginTop: "1rem" }}>
        <Link href={`/clubs/${params.clubSlug}/tournament-team-results`}>
          All team tournaments
        </Link>
      </p>
      <PublicTournamentSponsors clubSlug={params.clubSlug} tournamentId={data?.tournament.id} placement="footer" />
    </section>
  );
}
