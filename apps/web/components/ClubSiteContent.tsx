/* Images may be uploaded or hosted by clubs; render only validated sources. */
/* eslint-disable @next/next/no-img-element */
import Link from "next/link";
import ClubChampionshipHighlights from "./ClubChampionshipHighlights";
import TournamentGoldHighlights from "./TournamentGoldHighlights";
import type { SeasonTrophy } from "@/lib/interclubAwards";
import type { TournamentGoldHighlight } from "@/lib/tournamentHighlights";
import {
  publicClubLinks,
  canLinkClubPage,
  clubPageHref,
  accentTextColor,
  safeImageUrl,
  safeSiteUrl,
  type SiteDocument,
} from "@/lib/clubSite";
import { homepageTimezone } from "@/lib/homepageEvents";
import UpcomingEvents from "./UpcomingEvents";
import home from "./ClubHome.module.css";
import styles from "./ClubWebsite.module.css";
export default function ClubSiteContent({
  document: doc,
  slug,
  pageSlug = "home",
  initialMinute,
  trophies = [],
  tournamentHighlights = [],
}: {
  document: SiteDocument;
  slug: string;
  pageSlug?: string;
  initialMinute?: string;
  trophies?: SeasonTrophy[];
  tournamentHighlights?: TournamentGoldHighlight[];
}) {
  const page = doc.pages.find((p) => p.slug === pageSlug);
  const links = publicClubLinks(doc);
  const showPlayers = doc.page_visibility?.players !== "private";
  const shortcuts = [
    ["Latest results", "matches"], ["Leaderboards", "leaderboards"],
    ["Weekly recap", "weekly-recap"], ["Tournaments", "tournaments"],
  ].filter(([, key]) => links.some(([, path]) => path === key));
  const events = (doc.homepage_events ?? []).filter(e =>
    !e.url.startsWith("/") || (e.url.startsWith(`/clubs/${slug}/`) && canLinkClubPage(doc, slug, e.url)));
  const championships = doc.page_visibility?.trophies === "private" ? [] : trophies
    .filter((trophy) => trophy.recipient_type === "club" && trophy.is_current_champion !== false &&
      (trophy.award_key === "club_cup_champion" || trophy.award_key === "division_champion"))
    .sort((a, b) => b.earned_at.localeCompare(a.earned_at) ||
      a.award_key.localeCompare(b.award_key) || a.division.localeCompare(b.division) || a.id.localeCompare(b.id));
  if (!page) return <p>This page is unavailable.</p>;
  return (
    <div>
      {pageSlug === "home" ? (
        <div className={home.home}>
          <UpcomingEvents
            events={events}
            slug={slug}
            initialMinute={initialMinute}
            location={doc.location}
            accent={doc.accent}
            timezone={homepageTimezone(doc.leaderboard?.timezone)}
          />
          {(showPlayers || shortcuts.length > 0) && (
            <div className={`${styles.card} ${home.tools}`}>
              {showPlayers && (
                <form action={`/clubs/${slug}/players`} method="get" role="search" className={home.search}>
                  <label htmlFor="club-player">Find a player</label>
                  <input type="search" id="club-player" name="q" maxLength={80} placeholder="Player name" />
                  <button type="submit" className={styles.primary}>Search</button>
                </form>
              )}
              <div className={home.links}>
                {shortcuts.map(([label, path]) => (
                  <Link key={path} href={`/clubs/${slug}/${path}`} prefetch={false}>{label}</Link>
                ))}
              </div>
            </div>
          )}
          {(doc.description || doc.visitor_info || championships.length > 0) && (
            <section className={`${styles.card} ${home.info}`}>
              <div className={championships.length ? styles.heroWithChampionships : undefined}>
                <div className={styles.introduction}>
                  {doc.description && <p>{doc.description}</p>}
                  {doc.visitor_info && (
                    <>
                      <h2>Planning a visit?</h2>
                      <p>{doc.visitor_info}</p>
                    </>
                  )}
                </div>
                {championships.length > 0 && <ClubChampionshipHighlights trophies={championships} slug={slug} />}
              </div>
            </section>
          )}
        </div>
      ) : (
        <h1>{page.title}</h1>
      )}
      {pageSlug === "home" && doc.page_visibility?.tournaments !== "private" && (
        <TournamentGoldHighlights highlights={tournamentHighlights} />
      )}
      <div className={styles.blocks}>
        {page.blocks.map((block) => (
          <section
            key={block.id}
            className={styles.block}
            style={{
              gridColumn: `span ${block.span}`,
              textAlign: block.align,
              padding: { small: ".5rem", medium: "1.5rem", large: "3rem" }[
                block.padding
              ],
              background:
                block.tone === "accent"
                  ? doc.accent
                  : block.tone === "soft"
                    ? "#eff6ff"
                    : "white",
              color: block.tone === "accent" ? accentTextColor(doc.accent) : "#0f172a",
            }}
          >
            {block.heading && <h2>{block.heading}</h2>}
            {block.kind === "text" && (
              <p style={{ marginBottom: 0 }}>{block.text}</p>
            )}
            {block.kind === "image" && safeImageUrl(block.url) && (
              <figure style={{ margin: 0 }}>
                <img
                  src={safeImageUrl(block.url)}
                  alt={block.alt}
                  loading="lazy"
                />
                {block.text && <figcaption>{block.text}</figcaption>}
              </figure>
            )}
            {block.kind === "button" && safeSiteUrl(block.url) && canLinkClubPage(doc, slug, block.url, clubPageHref(slug, pageSlug)) && (
              <a className={styles.button} href={safeSiteUrl(block.url)}>
                {block.text || "Learn more"}
              </a>
            )}
            {block.kind === "divider" && <hr />}
            {block.kind === "links" && (
              <div className={styles.actions}>
                {links.map(([label, path]) => (
                  <Link
                    className={styles.button}
                    key={path}
                    href={`/clubs/${slug}/${path}`}
                  >
                    {label}
                  </Link>
                ))}
              </div>
            )}
          </section>
        ))}
      </div>
    </div>
  );
}
