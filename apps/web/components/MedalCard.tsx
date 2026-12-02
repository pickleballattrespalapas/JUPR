import Link from "./PublicClubLink";
import styles from "./ClubChampionshipHighlights.module.css";

const medals = {
  1: { icon: "🥇", label: "Gold" },
  2: { icon: "🥈", label: "Silver" },
  3: { icon: "🥉", label: "Bronze" },
} as const;

type Props = {
  placement: keyof typeof medals;
  context?: string | null;
  title: string;
  division?: string | null;
  players?: string[];
  awardDate?: string | null;
  resultsHref?: string;
  linkLabel?: string;
  profile?: boolean;
};

const dateFormat = new Intl.DateTimeFormat("en-US", {
  month: "short", day: "numeric", year: "numeric", timeZone: "UTC",
});

export default function MedalCard({
  placement, context, title, division, players, awardDate, resultsHref, linkLabel = "View full results", profile = false,
}: Props) {
  const medal = medals[placement];
  const date = awardDate ? new Date(awardDate) : null;
  return (
    <article className={`${styles.card} ${styles.medalCard}`} data-placement={placement}
      data-testid={profile ? "player-trophy" : undefined} data-home-tournament-gold={profile ? undefined : ""}>
      <span className={styles.trophy} aria-hidden="true">{medal.icon}</span>
      <div className={styles.details}>
        {context && <span className={styles.season}>{context}</span>}
        <h3>{title}</h3>
        {division && <span className={styles.division}>{division}</span>}
        {!!players?.length && <span className={styles.winners}>{players.join(" · ")}</span>}
        {profile && <span className={styles.medalMeta}>
          {medal.label}{date && !Number.isNaN(date.getTime()) && <> · <time dateTime={date.toISOString()} title="Date awarded">{dateFormat.format(date)}</time></>}
        </span>}
        {resultsHref && <Link href={resultsHref} prefetch={false} className={styles.resultLink}
          aria-label={[linkLabel, title, division, context, medal.label].filter(Boolean).join(" · ")}>
          {linkLabel} <span aria-hidden="true">→</span>
        </Link>}
      </div>
    </article>
  );
}
