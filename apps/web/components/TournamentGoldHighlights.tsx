import MedalCard from "./MedalCard";
import type { TournamentGoldHighlight } from "@/lib/tournamentHighlights";
import styles from "./ClubChampionshipHighlights.module.css";

export default function TournamentGoldHighlights({ highlights }: { highlights: TournamentGoldHighlight[] }) {
  if (!highlights.length) return null;
  return (
    <section className={`${styles.championships} ${styles.tournamentHighlights}`} aria-label="Tournament gold medalists">
      <h2>Tournament gold medalists</h2>
      <div className={styles.medalGrid}>
        {highlights.map((highlight) => (
          <MedalCard key={highlight.id} placement={1} context={highlight.tournament_name} title={highlight.recipient}
            division={highlight.division} players={highlight.players} resultsHref={highlight.results_href} />
        ))}
      </div>
    </section>
  );
}
