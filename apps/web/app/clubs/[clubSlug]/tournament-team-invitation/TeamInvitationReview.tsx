"use client";

import { useEffect, useRef, useState } from "react";
import PublicTournamentSponsorsClient from "@/components/PublicTournamentSponsorsClient";
import { getClubTournamentRegistration, type TournamentRegistrationResponse } from "@/lib/tournamentRegistrationApi";
import TournamentRegistrationForm from "../tournament-registration/TournamentRegistrationForm";
import {
  resolvePublicTeamInvitation,
  respondPublicTeamInvitation
} from "@/lib/tournamentTeamCompetitionApi";

type Props = {
  clubSlug: string;
};

type Invitation = {
  tournament?: { id?: string; name?: string };
  team?: { name?: string };
  invitation?: {
    member_id?: string;
    event_option_id?: string;
    invited_name?: string;
    event_label?: string;
    needs_event_selection?: boolean;
    slot?: string;
    status?: string;
  };
  registration?: { id?: string; display_name?: string };
};

const button = {
  border: "1px solid #0f172a",
  borderRadius: "10px",
  padding: "0.7rem 1rem",
  fontWeight: 800,
  cursor: "pointer"
};

function rosterSpotLabel(slot?: string): string {
  const labels: Record<string, string> = {
    MAN_1: "Men’s spot 1",
    MAN_2: "Men’s spot 2",
    WOMAN_1: "Women’s spot 1",
    WOMAN_2: "Women’s spot 2"
  };
  return labels[String(slot || "").trim().toUpperCase()] || "Team spot";
}

export default function TeamInvitationReview({ clubSlug }: Props) {
  const token = useRef("");
  const idempotencyKeys = useRef(new Map<string, string>());
  const [invitation, setInvitation] = useState<Invitation | null>(null);
  const [message, setMessage] = useState("Checking your invitation…");
  const [pending, setPending] = useState(false);
  const [checkCount, setCheckCount] = useState(0);
  const [signup, setSignup] = useState<TournamentRegistrationResponse | null>(null);
  const [confirmationPath, setConfirmationPath] = useState("");
  const eventId = invitation?.invitation?.event_option_id;
  const memberId = invitation?.invitation?.member_id;
  const tournamentId = invitation?.tournament?.id;

  useEffect(() => {
    const raw = window.location.hash.slice(1);
    window.history.replaceState(
      null,
      "",
      `${window.location.pathname}${window.location.search}`
    );
    if (!raw && !token.current) {
      setMessage("This invitation link is incomplete. Open the original link from your invitation email.");
      return;
    }
    try {
      if (raw) token.current = decodeURIComponent(
        raw.startsWith("token=") ? raw.slice("token=".length) : raw
      );
    } catch {
      setMessage("This invitation link is incomplete. Open the original link from your invitation email.");
      return;
    }
    let active = true;
    void (async () => {
      const response = await resolvePublicTeamInvitation(
        clubSlug,
        token.current
      );
      if (!active) return;
      setPending(false);
      if (response.error || !response.data) {
        setMessage(response.error || "We couldn’t open this invitation. Try the original link again.");
        return;
      }
      const resolved = response.data as Invitation;
      setInvitation(resolved);
      setMessage(checkCount && !resolved.registration ? "We couldn’t find a confirmed registration for the invited email yet. If you just registered, check again or contact the organizer." : "");
    })();
    return () => { active = false; };
  }, [clubSlug, checkCount]);

  async function openSignup() {
    if (!tournamentId || !eventId || !memberId) {
      setMessage("Reopen the original invitation or contact the organizer to check your division.");
      return;
    }
    setPending(true);
    setMessage("");
    const { data, error } = await getClubTournamentRegistration(clubSlug, { tournamentId });
    setPending(false);
    if (!data?.available || data.tournament?.id !== tournamentId || !data.registration_open ||
        !data.events.some(event => event.id === eventId && event.competition_format === "FOUR_PLAYER_TEAM" && event.selectable)) {
      setMessage(error || data?.registration_closed_reason || "This division isn’t open for registration. Contact the organizer.");
      return;
    }
    setSignup(data);
  }

  function checkRegistration() {
    setPending(true);
    setMessage("Checking your registration…");
    setCheckCount(count => count + 1);
  }

  async function respond(action: "ACCEPT" | "DECLINE") {
    const registrationId = invitation?.registration?.id;
    if (!token.current || !registrationId) {
      setMessage("This invitation has expired or has already been answered.");
      return;
    }
    const key =
      idempotencyKeys.current.get(action) || crypto.randomUUID();
    idempotencyKeys.current.set(action, key);
    setPending(true);
    setMessage("");
    const response = await respondPublicTeamInvitation(clubSlug, {
      token: token.current,
      action,
      registration_id: registrationId,
      idempotency_key: key,
      website: ""
    });
    setPending(false);
    if (response.error) {
      setMessage(response.error);
      return;
    }
    token.current = "";
    idempotencyKeys.current.delete(action);
    setInvitation(null);
    setMessage(
      action === "ACCEPT"
        ? "You joined the team. The organizer can now confirm the roster."
        : "You declined the invitation."
    );
  }

  return (
    <section
      style={{
        border: "1px solid #e2e8f0",
        borderRadius: "14px",
        padding: "1rem",
        background: "white",
        maxWidth: "42rem"
      }}
    >
      {invitation ? (
        <>
          <PublicTournamentSponsorsClient clubSlug={clubSlug} tournamentId={invitation.tournament?.id} placement="header" title={invitation.tournament?.name || "Team invitation"} headingLevel="h2" />
          <h3>{invitation.team?.name || "Your team"}</h3>
          <p>
            {invitation.registration?.display_name ||
              invitation.invitation?.invited_name ||
              "Player"}
            , you were invited to{" "}
            <strong>{invitation.tournament?.name || "this tournament"}</strong>.
          </p>
          <p>
            Roster spot:{" "}
            {rosterSpotLabel(invitation.invitation?.slot)}
          </p>
          {invitation.invitation?.status === "ACCEPTED" ? (
            <p>You’ve already accepted this team invitation.</p>
          ) : signup && eventId && memberId && tournamentId ? (
            <TournamentRegistrationForm
              clubSlug={clubSlug}
              tournamentId={tournamentId}
              registrationSlug={signup.settings?.registration_slug}
              registrationOpen={signup.registration_open}
              timeZone={signup.settings?.timezone}
              days={signup.days}
              events={signup.events}
              commerce={signup.commerce}
              teamInvitation={{
                eventId, memberId, teamName: invitation.team?.name || "your team",
                onBack: () => setSignup(null),
                onSaved: path => {
                  setConfirmationPath(path);
                  setSignup(null);
                  checkRegistration();
                }
              }}
            />
          ) : !invitation.registration?.id || invitation.invitation?.needs_event_selection ? (
            <>
              {invitation.registration?.id ? (
                <>
                  <p>Add {invitation.invitation?.event_label || "the invited division"} to your existing registration, then come back to accept your spot.</p>
                  <a href={`/clubs/${encodeURIComponent(clubSlug)}/tournament-registration?tournament_id=${encodeURIComponent(tournamentId || "")}#manage-registration`} target="_blank" rel="noopener noreferrer">
                    Edit my registration
                  </a>
                </>
              ) : !confirmationPath ? (
                <>
                  <p>Register for {invitation.invitation?.event_label || "this division"} with the email that received this invitation. You’ll be able to accept your spot here after you register.</p>
                  <button type="button" disabled={pending} style={button} onClick={() => void openSignup()}>Register for this tournament</button>
                </>
              ) : null}
              <p><button type="button" disabled={pending} style={button} onClick={checkRegistration}>Check my registration</button></p>
              {invitation.registration?.id ? <button type="button" disabled={pending} style={button} onClick={() => void respond("DECLINE")}>Decline</button> : null}
            </>
          ) : (
          <>
          <p>You’re registered for {invitation.invitation?.event_label || "this division"}. Accept to join <strong>{invitation.team?.name || "the team"}</strong>.</p>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.65rem" }}>
            <button
              type="button"
              disabled={pending}
              onClick={() => void respond("ACCEPT")}
              style={{ ...button, background: "#0f172a", color: "white" }}
            >
              Accept invitation
            </button>
            <button
              type="button"
              disabled={pending}
              onClick={() => void respond("DECLINE")}
              style={{ ...button, background: "white", color: "#0f172a" }}
            >
              Decline
            </button>
          </div>
          </>
          )}
        </>
      ) : null}
      {message ? <p role="status">{message}</p> : null}
      {confirmationPath ? <p><a href={confirmationPath}>View registration confirmation</a></p> : null}
      {invitation ? <PublicTournamentSponsorsClient clubSlug={clubSlug} tournamentId={invitation.tournament?.id} placement="footer" /> : null}
    </section>
  );
}
