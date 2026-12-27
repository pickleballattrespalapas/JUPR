import Link from "@/components/PublicClubLink";
import { getClubTournamentRoster } from "@/lib/tournamentRegistrationApi";
import { teamOpeningsLabel } from "@/lib/tournamentTeamPlacement";
import TeamJoinForm from "./TeamJoinForm";

type Props = {
  params: Promise<{ clubSlug: string }>;
  searchParams: Promise<{ tournament_id?: string; team?: string }>;
};

export default async function TeamJoinPage(props: Props) {
  const { clubSlug } = await props.params;
  const { tournament_id: tournamentId, team } = await props.searchParams;
  const path = `/clubs/${clubSlug}/tournament-roster`;
  if (typeof tournamentId !== "string" || !tournamentId || typeof team !== "string" || !team) {
    return <Link href={`/clubs/${clubSlug}/tournaments`}>Find a tournament</Link>;
  }
  const { data, error } = await getClubTournamentRoster(clubSlug, { tournamentId });
  const row = data?.tournament?.id === tournamentId
    ? data.roster?.registrations_by_event.find(entry => entry.team_request_key === team)
    : undefined;
  const opening = teamOpeningsLabel(row?.open_team_slots || []);
  return (
    <section style={{ maxWidth: "34rem", margin: "1rem auto", overflowWrap: "anywhere" }}>
      <Link href={`${path}?${new URLSearchParams({ tournament_id: tournamentId })}`}>← Back to roster</Link>
      {row && opening && !error ? (
        <>
          <p style={{ color: "#475569", margin: "1.5rem 0 0.35rem" }}>{data?.tournament?.name}</p>
          <h1 style={{ margin: 0 }}>Request to join {row.team_name || "this team"}</h1>
          <p style={{ color: "#145445", fontWeight: 700 }}>
            {[row.event_day_label, row.division, `Needs ${opening}`].filter(Boolean).join(" · ")}
          </p>
          <TeamJoinForm key={team} clubSlug={clubSlug} tournamentId={tournamentId} requestKey={team} />
        </>
      ) : (
        <p role="alert">{error ? "We couldn’t check the roster. Please try again." :
          "This opening is no longer available. Check the roster for other teams."}</p>
      )}
    </section>
  );
}
