"use client";

import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  PublicRegistrationDay,
  PublicRegistrationEvent,
  PublicRegistrationPlayer,
  PublicRegistrationProfileResolutionResponse,
  PublicRegistrationRecoveryResponse,
  PublicRegistrationSelectionPayload,
  resolveClubTournamentPartnerProfile,
  resolveClubTournamentRegistrationProfile,
  submitClubTournamentRegistration
} from "@/lib/tournamentRegistrationApi";
import {
  TournamentCommerceCatalog,
  TournamentCommerceQuote,
  TournamentCommerceSelection
} from "@/lib/tournamentCommerceApi";
import {
  formatRegistrationRating,
  publicEventCapacityLabel,
  publicEventEligibilityReason,
  publicEventGenderNotice,
  publicEventFamilyKey,
  publicEventFormatLabel,
  publicScoringLabel,
  publicTournamentDayLabel,
  publicTournamentEventLabel
} from "@/lib/tournamentRegistrationEligibility";
import { createPublicFourPlayerTeam } from "@/lib/tournamentTeamCompetitionApi";
import FourPlayerTeamRegistrationCard, {
  newTeamMembers,
  teamRegistrationSummary,
  TeamRegistrationDraft,
  newTeamRegistrationDraft,
  validateTeamRegistrationDraft
} from "@/components/tournaments/FourPlayerTeamRegistrationCard";
import { automaticRegistrationProfile } from "@/lib/tournamentRegistrationProfile";
import { usePartnerInvitationRegistration, PartnerInvitationRegistrationNotice } from "@/components/tournaments/usePartnerInvitationRegistration";
import { invitationReturnPath } from "@/lib/tournamentPartnerInvitations";
import EditLinkRequestForm from "./EditLinkRequestForm";
import { useRegistrationAttempt } from "@/lib/useRegistrationAttempt";
import TournamentCommerceChooser from "./TournamentCommerceChooser";
import TournamentPartnerDetails, { type TournamentPartnerDetailsValue } from "@/components/tournaments/TournamentPartnerDetails";

type TournamentRegistrationFormProps = {
  clubSlug: string;
  tournamentId: string;
  registrationSlug?: string | null;
  registrationOpen: boolean;
  registrationClosedReason?: string | null;
  timeZone?: string | null;
  days: PublicRegistrationDay[];
  events: PublicRegistrationEvent[];
  commerce?: TournamentCommerceCatalog | null;
  overview?: ReactNode;
  teamInvitation?: {
    eventId: string;
    memberId: string;
    teamName: string;
    onSaved: (confirmationPath: string) => void;
    onBack: () => void;
  };
};

type ContactState = {
  firstName: string;
  lastName: string;
  email: string;
  phone: string;
  age: string;
  gender: string;
  notes: string;
};

type ProfileState = {
  candidateId: string;
  displayName: string;
  duprId: string;
  doublesSkill: string;
  singlesSkill: string;
};

type PartnerState = TournamentPartnerDetailsValue & {
  mode: "NONE" | "HAS_PARTNER" | "NEEDS_PARTNER";
  note: string;
  showOnBoard: boolean;
};

const cardStyle = {
  border: "1px solid #e2e8f0",
  borderRadius: "14px",
  padding: "1rem",
  background: "white"
};

const inputStyle = {
  width: "100%",
  boxSizing: "border-box" as const,
  padding: "0.55rem",
  border: "1px solid #cbd5e1",
  borderRadius: "8px",
  font: "inherit"
};

const primaryButtonStyle = {
  padding: "0.7rem 1rem",
  borderRadius: "10px",
  border: "1px solid #0f172a",
  background: "#0f172a",
  color: "white",
  fontWeight: 800,
  cursor: "pointer"
};

const secondaryButtonStyle = {
  ...primaryButtonStyle,
  background: "white",
  color: "#0f172a",
  borderColor: "#cbd5e1"
};

const doublesEventTypes = new Set(["DOUBLES", "GENDER_DOUBLES", "MIXED_DOUBLES", "MIXED"]);

function numericValue(value: string): number | null {
  if (!value.trim()) return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function isDoublesEvent(event: PublicRegistrationEvent): boolean {
  return Boolean(event.partner_required) || doublesEventTypes.has(String(event.event_type || "").toUpperCase());
}

function emptyPartnerState(event: PublicRegistrationEvent): PartnerState {
  return {
    mode: event.partner_required ? "NEEDS_PARTNER" : "NONE",
    name: "",
    email: "",
    phone: "",
    duprId: "",
    skill: "",
    age: "",
    gender: "",
    note: "",
    showOnBoard: false
  };
}

function eventMeta(event: PublicRegistrationEvent): string {
  const pieces = [
    event.skill_label,
    event.age_label,
    publicEventFormatLabel(event.event_format),
    publicScoringLabel(event.scoring)
  ]
    .filter((item) => item && String(item).trim())
    .map(String);
  if (event.price_usd != null) pieces.push(`$${Number(event.price_usd).toFixed(2)}`);
  const capacity = publicEventCapacityLabel(event);
  if (capacity) pieces.push(capacity);
  if (
    String(event.eligibility_mode || "").toUpperCase() ===
      "COMBINED_RATING_CAP" &&
    event.combined_rating_cap != null
  ) {
    pieces.push(
      `Combined rating must be below ${formatRegistrationRating(Number(event.combined_rating_cap))}`
    );
  }
  if (
    String(event.competition_format || "").toUpperCase() ===
    "FOUR_PLAYER_TEAM"
  ) {
    pieces.push("Four-player team");
  }
  return pieces.join(" • ");
}

function scheduledDaysLabel(
  event: PublicRegistrationEvent,
  daysById: Map<string, PublicRegistrationDay>
): string {
  const scheduledIds = event.scheduled_day_ids?.length
    ? event.scheduled_day_ids
    : [event.registration_day_id];
  return scheduledIds
    .map((dayId) => daysById.get(dayId))
    .filter(Boolean)
    .map((day) =>
      day ? publicTournamentDayLabel(day.label, day.event_date) : null
    )
    .join(" · ");
}

function candidateLabel(candidate: PublicRegistrationPlayer): string {
  const doubles = candidate.doubles_skill == null
    ? "Doubles not set"
    : `Doubles ${formatRegistrationRating(Number(candidate.doubles_skill))}`;
  const singles = candidate.singles_skill == null
    ? "Singles not set"
    : `Singles ${formatRegistrationRating(Number(candidate.singles_skill))}`;
  return `${candidate.display_name} · ${doubles} · ${singles}`;
}

export default function TournamentRegistrationForm({
  clubSlug,
  tournamentId,
  registrationSlug,
  registrationOpen,
  registrationClosedReason,
  timeZone,
  days,
  events,
  commerce,
  overview,
  teamInvitation
}: TournamentRegistrationFormProps) {
  const formRef = useRef<HTMLDivElement>(null);
  const partnerInvitation = usePartnerInvitationRegistration(clubSlug);
  const invitedEventId = partnerInvitation.invitation?.registration_prefill?.event_option_id;
  const [mode, setMode] = useState<"choose" | "new" | "edit" | "recovery">(teamInvitation ? "new" : "choose");
  // Confirmation emails/pages already link to this anchor. Open the same
  // recovery form used by the chooser instead of rendering a second form.
  useEffect(() => {
    const openEditLink = () => {
      if (window.location.hash === "#manage-registration") setMode("edit");
    };
    openEditLink();
    window.addEventListener("hashchange", openEditLink);
    return () => window.removeEventListener("hashchange", openEditLink);
  }, [clubSlug, tournamentId]);
  const [step, setStep] = useState(1);
  const [contact, setContact] = useState<ContactState>({
    firstName: "",
    lastName: "",
    email: "",
    phone: "",
    age: "",
    gender: "",
    notes: ""
  });
  const [profile, setProfile] = useState<ProfileState>({
    candidateId: "",
    displayName: "",
    duprId: "",
    doublesSkill: "",
    singlesSkill: ""
  });
  const profileRequestId = useRef(0);
  const nameRequestId = useRef(0);
  const [nameCandidates, setNameCandidates] = useState<PublicRegistrationPlayer[] | null>(null);
  const [nameLookupPending, setNameLookupPending] = useState(false);
  const [nameLookupError, setNameLookupError] = useState<string | null>(null);
  const [chosenNameProfile, setChosenNameProfile] = useState<PublicRegistrationPlayer | null>(null);
  const [profileChoiceMade, setProfileChoiceMade] = useState(false);
  const [resolution, setResolution] = useState<PublicRegistrationProfileResolutionResponse | null>(null);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [partnerDetails, setPartnerDetails] = useState<Record<string, PartnerState>>({});
  const [partnerConsent, setPartnerConsent] = useState(false);
  const [termsAccepted, setTermsAccepted] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [recoveryEmail, setRecoveryEmail] = useState("");
  const [recovery, setRecovery] = useState<PublicRegistrationRecoveryResponse | null>(null);
  const [commerceSelections, setCommerceSelections] = useState<
    TournamentCommerceSelection[]
  >([]);
  const [commerceQuote, setCommerceQuote] =
    useState<TournamentCommerceQuote | null>(null);
  const [commerceIdempotencyKey, setCommerceIdempotencyKey] = useState(() =>
    crypto.randomUUID()
  );
  const [teamDrafts, setTeamDrafts] = useState<
    Record<string, TeamRegistrationDraft>
  >({});
  const [teamEntryModes, setTeamEntryModes] = useState<Record<string, "team" | "solo">>({});
  const invitedTeamEvents = resolution?.invited_team_event_ids || [];
  const isTeamInvite = (id: string) => invitedTeamEvents.includes(id);
  const createsTeam = (id: string) => !isTeamInvite(id) && teamEntryModes[id] !== "solo";
  const [savedRegistration, setSavedRegistration] = useState<{
    registrationId: string;
    confirmationToken: string;
    emailStatus?: string | null;
  } | null>(null);
  const [createdTeamEventIds, setCreatedTeamEventIds] = useState<string[]>([]);
  const attemptId = useRegistrationAttempt({
    clubSlug, tournamentId, active: mode === "new", flow: "new",
    stage: pending ? "submit" : ["contact", "profile", "events", "review"][step - 1],
    name: `${contact.firstName} ${contact.lastName}`.trim(), email: contact.email, error,
    completed: Boolean(savedRegistration || recovery),
    selections: selectedIds.map(id => ({ event_option_id: id,
      partner_mode: isTeamInvite(id) ? "NONE" : teamDrafts[id] ? (teamEntryModes[id] === "solo" ? "NEEDS_PARTNER" : "NONE") : partnerDetails[id]?.mode,
      partner_name: partnerDetails[id]?.name,
      same_email_as_player: Boolean(partnerDetails[id]?.email && partnerDetails[id].email.trim().toLowerCase() === contact.email.trim().toLowerCase()) }))
  });

  useEffect(() => {
    const prefill = partnerInvitation.invitation?.registration_prefill;
    if (!prefill) return;
    const parts = prefill.name.trim().split(/\s+/);
    setContact(current => ({ ...current, firstName: parts[0] || "", lastName: parts.slice(1).join(" "), email: prefill.email }));
    setMode("new");
    setSelectedIds(current => Array.from(new Set([...current, prefill.event_option_id])));
  }, [partnerInvitation.invitation]);

  useEffect(() => {
    const name = `${contact.firstName.trim()} ${contact.lastName.trim()}`.trim();
    if (mode !== "new" || step !== 1 || name.length < 2 || profileChoiceMade) {
      setNameLookupPending(false);
      return;
    }
    const request = ++nameRequestId.current;
    setNameLookupPending(true);
    const timer = setTimeout(async () => {
      try {
        // Suggestions can be shown before contact details are complete. The
        // Continue action still performs the existing-registration preflight.
        const response = await resolveClubTournamentPartnerProfile(clubSlug, {
          tournament_id: tournamentId, registration_slug: registrationSlug || null,
          name, email: null
        });
        if (request !== nameRequestId.current) return;
        if (response.error || !response.data) {
          setNameLookupError("We couldn’t look up profiles right now. You can still enter your details and continue.");
        } else {
          setNameCandidates(response.data.profile_candidates);
        }
      } catch {
        if (request === nameRequestId.current) setNameLookupError("We couldn’t look up profiles right now. You can still enter your details and continue.");
      } finally {
        if (request === nameRequestId.current) setNameLookupPending(false);
      }
    }, 250);
    return () => { clearTimeout(timer); nameRequestId.current += 1; };
  }, [clubSlug, tournamentId, registrationSlug, mode, step, contact.firstName, contact.lastName, profileChoiceMade]);

  const selectedProfile = resolution?.profile_candidates.find((candidate) => candidate.id === profile.candidateId)
    ?? (chosenNameProfile?.id === profile.candidateId ? chosenNameProfile : null);
  const doublesSkillReadOnly = selectedProfile?.doubles_skill != null;
  const singlesSkillReadOnly = selectedProfile?.singles_skill != null;

  const selectableEvents = useMemo(() => events.filter((event) => event.selectable), [events]);
  const eventById = useMemo(() => new Map(events.map((event) => [event.id, event])), [events]);
  const daysById = useMemo(() => new Map(days.map((day) => [day.id, day])), [days]);
  const eligibilityProfile = useMemo(
    () => ({
      gender: contact.gender,
      age: numericValue(contact.age),
      doublesSkill: numericValue(profile.doublesSkill),
      singlesSkill: numericValue(profile.singlesSkill)
    }),
    [contact.gender, contact.age, profile.doublesSkill, profile.singlesSkill]
  );
  const eligibleEvents = useMemo(
    () => selectableEvents.filter((event) => !publicEventEligibilityReason(event, eligibilityProfile)),
    [selectableEvents, eligibilityProfile]
  );
  const groupedEvents = useMemo(
    () =>
      days
        .map((day) => ({ day, events: eligibleEvents.filter((event) => event.registration_day_id === day.id) }))
        .filter((row) => row.events.length > 0),
    [days, eligibleEvents]
  );
  const totalPrice = selectedIds.reduce((sum, id) => sum + Number(eventById.get(id)?.price_usd || 0), 0);
  const needsPartnerBoardConsent = selectedIds.some(
    (id) => partnerDetails[id]?.mode === "NEEDS_PARTNER" && partnerDetails[id]?.showOnBoard
  );
  const selectedTeamEvents = selectedIds
    .map((id) => eventById.get(id))
    .filter(
      (event): event is PublicRegistrationEvent =>
        Boolean(event) &&
        String(event?.competition_format || "").toUpperCase() ===
          "FOUR_PLAYER_TEAM"
    );

  function resetWizard(nextMode: "choose" | "new" | "edit" = "choose") {
    setMode(nextMode);
    setRecovery(null);
    setStep(1);
    profileRequestId.current += 1;
    nameRequestId.current += 1;
    setNameCandidates(null);
    setNameLookupError(null);
    setChosenNameProfile(null);
    setResolution(null);
    setProfileChoiceMade(false);
    setSelectedIds([]);
    setPartnerDetails({});
    setPartnerConsent(false);
    setTermsAccepted(false);
    setCommerceSelections([]);
    setCommerceQuote(null);
    setCommerceIdempotencyKey(crypto.randomUUID());
    setTeamDrafts({});
    setTeamEntryModes({});
    setSavedRegistration(null);
    setCreatedTeamEventIds([]);
    setError(null);
  }

  const updateCommerceReview = useCallback(
    (
      selections: TournamentCommerceSelection[],
      quote: TournamentCommerceQuote | null
    ) => {
      const priorFingerprint = commerceQuote?.quote_fingerprint || null;
      const nextFingerprint = quote?.quote_fingerprint || null;
      setCommerceSelections(selections);
      setCommerceQuote(quote);
      if (
        priorFingerprint &&
        priorFingerprint !== nextFingerprint
      ) {
        setCommerceIdempotencyKey(crypto.randomUUID());
      }
    },
    [commerceQuote?.quote_fingerprint]
  );

  function updateContact(key: keyof ContactState, value: string) {
    setContact((current) => ({ ...current, [key]: value }));
    if (["firstName", "lastName", "email"].includes(key)) {
      profileRequestId.current += 1;
      setPending(false);
      setResolution(null);
      // Entering contact information after tapping a suggestion must keep it.
      if (key === "email" && chosenNameProfile) return;
      if (key !== "email") {
        nameRequestId.current += 1;
        setNameCandidates(null);
        setNameLookupError(null);
        setChosenNameProfile(null);
      }
      setProfileChoiceMade(false);
      setProfile((current) => current.candidateId || key !== "email"
        ? { candidateId: "", displayName: "", duprId: "", doublesSkill: "", singlesSkill: "" }
        : current);
    }
  }

  function updateProfile(key: keyof ProfileState, value: string) {
    if ((key === "doublesSkill" && doublesSkillReadOnly) || (key === "singlesSkill" && singlesSkillReadOnly)) return;
    setProfile((current) => ({ ...current, [key]: value }));
  }

  function updatePartner(eventId: string, patch: Partial<PartnerState>) {
    const event = eventById.get(eventId);
    if (!event) return;
    setPartnerDetails((current) => ({
      ...current,
      [eventId]: { ...(current[eventId] || emptyPartnerState(event)), ...patch }
    }));
  }

  function toggleEvent(eventId: string, checked: boolean) {
    const nextEvent = eventById.get(eventId);
    if (!nextEvent) return;
    if (teamInvitation && eventId !== teamInvitation.eventId &&
        publicEventFamilyKey(nextEvent) === publicEventFamilyKey(eventById.get(teamInvitation.eventId)!)) {
      setError("This invitation is for a different division. Go back to your invitation to change plans.");
      return;
    }
    setSelectedIds((current) => {
      if (!checked) return current.filter((id) => id !== eventId);
      const sameFamily = current.filter((id) => {
        const row = eventById.get(id);
        return row && publicEventFamilyKey(row) === publicEventFamilyKey(nextEvent);
      });
      if (sameFamily.length) {
        setPartnerDetails((currentDetails) => {
          const nextDetails = { ...currentDetails };
          sameFamily.forEach((id) => delete nextDetails[id]);
          return nextDetails;
        });
      }
      return [...current.filter((id) => !sameFamily.includes(id) && id !== eventId), eventId];
    });
    if (checked) updatePartner(eventId, {});
    if (
      checked &&
      String(nextEvent.competition_format || "").toUpperCase() ===
        "FOUR_PLAYER_TEAM"
    ) {
      setTeamDrafts((current) => ({
        ...current,
        [eventId]:
          current[eventId] || newTeamRegistrationDraft(contact.gender)
      }));
    }
  }

  async function resolveProfile() {
    setError(null);
    const age = numericValue(contact.age);
    if (!contact.firstName.trim() || !contact.lastName.trim() || !contact.email.trim() || age == null || !contact.gender) {
      setError("First name, last name, email, age, and gender are required.");
      return;
    }
    if (age < 1 || age > 120) {
      setError("Age must be between 1 and 120.");
      return;
    }
    const request = ++profileRequestId.current;
    setPending(true);
    try {
      const response = await resolveClubTournamentRegistrationProfile(clubSlug, {
        attempt_id: attemptId,
        team_invitation_member_id: teamInvitation?.memberId,
        tournament_id: tournamentId,
        registration_slug: registrationSlug || null,
        first_name: contact.firstName,
        last_name: contact.lastName,
        email: contact.email,
        age,
        gender: contact.gender,
        website: ""
      });
      if (request !== profileRequestId.current) return;
      if (response.error || !response.data) {
        setError(response.error || "We couldn’t continue your registration. Please try again.");
        return;
      }
      if ("mode" in response.data) {
        setRecoveryEmail(contact.email.trim());
        setRecovery(response.data);
        setMode("recovery");
        return;
      }
      if (!response.data.can_start_new) {
        setRecoveryEmail(contact.email.trim());
        setMode("edit");
        setError(response.data.status === "closed"
          ? response.data.registration_closed_reason || "Registration is closed." : null);
        return;
      }
      if (teamInvitation && !response.data.invited_team_event_ids?.includes(teamInvitation.eventId)) {
        setError("Use the email that received this invitation. If it’s correct, reopen the latest invitation or contact the organizer.");
        return;
      }
      const fullName = `${contact.firstName.trim()} ${contact.lastName.trim()}`.trim();
      const candidates = [...response.data.profile_candidates];
      if (chosenNameProfile && !candidates.some((row) => row.id === chosenNameProfile.id)) candidates.unshift(chosenNameProfile);
      setResolution({ ...response.data, profile_candidates: candidates });
      // Back/Continue must preserve the player's explicit choice, including None.
      if (!profileChoiceMade || (profile.candidateId && !candidates.some((row) => row.id === profile.candidateId))) {
        const candidate = automaticRegistrationProfile(candidates, fullName, response.data.profile_match_kind);
        if (candidate) selectCandidate(candidate);
        else {
          setProfile((current) => ({ ...current, candidateId: "", displayName: current.displayName || fullName }));
          setProfileChoiceMade(candidates.length === 0);
        }
      }
      setStep(2);
    } catch {
      if (request === profileRequestId.current) setError("We couldn’t look up your profile. Please try again.");
    } finally {
      if (request === profileRequestId.current) setPending(false);
    }
  }

  function selectCandidate(candidate: PublicRegistrationPlayer | null) {
    setChosenNameProfile(candidate);
    setProfileChoiceMade(true);
    if (!candidate) {
      setProfile((current) => current.candidateId
        ? { candidateId: "", displayName: `${contact.firstName.trim()} ${contact.lastName.trim()}`, duprId: "", doublesSkill: "", singlesSkill: "" }
        : current);
      return;
    }
    setProfile({
      candidateId: candidate.id,
      displayName: candidate.display_name,
      duprId: String(candidate.dupr_id || ""),
      doublesSkill: candidate.doubles_skill == null ? "" : String(candidate.doubles_skill),
      singlesSkill: candidate.singles_skill == null ? "" : String(candidate.singles_skill)
    });
  }

  function selectNameSuggestion(candidate: PublicRegistrationPlayer) {
    nameRequestId.current += 1;
    setNameLookupPending(false);
    setNameLookupError(null);
    const parts = candidate.display_name.trim().split(/\s+/);
    setContact((current) => ({ ...current, firstName: parts[0] || "", lastName: parts.slice(1).join(" ") }));
    selectCandidate(candidate);
  }

  function validateSelections(): string | null {
    if (teamInvitation && !selectedIds.includes(teamInvitation.eventId)) return "Your invited division is required.";
    if (!selectedIds.length) return "Select at least one event.";
    for (const id of selectedIds) {
      const event = eventById.get(id);
      if (!event) return "A selected event is no longer available.";
      const partner = partnerDetails[id] || emptyPartnerState(event);
      if (partner?.mode === "HAS_PARTNER" && partner.profileLookupPending) return "Please wait while we find your partner’s profile.";
      if (partner?.mode === "HAS_PARTNER" && partner.profileChoiceRequired) return "Choose your partner’s profile, or select None of these is my partner.";
      const reason = publicEventEligibilityReason(event, eligibilityProfile);
      if (reason) return `${event.division_name}: ${reason}`;
      if (
        String(event.competition_format || "").toUpperCase() ===
        "FOUR_PLAYER_TEAM"
      ) {
        if (!createsTeam(id)) continue;
        const teamError = validateTeamRegistrationDraft(
          teamDrafts[id],
          contact.email,
          contact.gender
        );
        if (teamError) return `${event.division_name}: ${teamError}`;
        continue;
      }
      if (event.partner_required && !["HAS_PARTNER", "NEEDS_PARTNER"].includes(partner.mode)) {
        return `${event.division_name}: choose whether you have or need a partner.`;
      }
      if (String(event.event_type || "").toUpperCase() === "SINGLES" && partner.mode !== "NONE") {
        return `${event.division_name} does not accept partner information.`;
      }
      if (partner.mode === "HAS_PARTNER") {
        const savedPartner = partner.profileId ? partner.registeredPartner : null;
        if (!partner.name.trim() || (!savedPartner?.has_email && !partner.email.trim())
          || (!savedPartner?.has_age && !partner.age.trim()) || (!savedPartner?.has_gender && !partner.gender) || !partner.skill.trim()) {
          return `${event.division_name}: partner name, email, age, gender, and starting skill are required.`;
        }
        if (!savedPartner?.has_email && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(partner.email.trim())) {
          return `${event.division_name}: enter a valid partner email address.`;
        }
        const partnerSkill = numericValue(partner.skill);
        if (partnerSkill == null || partnerSkill < 1 || partnerSkill > 7) {
          return `${event.division_name}: partner starting skill must be between 1 and 7.`;
        }
        if (partner.email.trim().toLowerCase() === contact.email.trim().toLowerCase()) {
          return "A player cannot register themselves as their own partner.";
        }
        if (
          String(event.eligibility_mode || "").toUpperCase() ===
            "COMBINED_RATING_CAP" &&
          event.combined_rating_cap != null
        ) {
          const playerRating = numericValue(profile.doublesSkill);
          const partnerRating = numericValue(partner.skill);
          if (
            playerRating != null &&
            partnerRating != null &&
            Number((playerRating + partnerRating).toFixed(2)) >=
              Number(event.combined_rating_cap)
          ) {
            return `${event.division_name}: combined rating must be below ${formatRegistrationRating(
              Number(event.combined_rating_cap)
            )}.`;
          }
        }
      }
    }
    return null;
  }

  function advanceFromProfile() {
    setError(null);
    if (resolution?.profile_candidates.length && !profileChoiceMade) {
      setError("Choose your profile, or select None of these is me before continuing.");
      return;
    }
    if (!profile.displayName.trim()) {
      setError("Enter the display name tournament staff should use.");
      return;
    }
    for (const [label, value] of [
      ["Doubles skill", profile.doublesSkill],
      ["Singles skill", profile.singlesSkill]
    ]) {
      const parsed = numericValue(value);
      if (parsed != null && (parsed < 1 || parsed > 7)) {
        setError(`${label} must be between 1 and 7.`);
        return;
      }
    }
    const eligibleIds = new Set(eligibleEvents.map((event) => event.id));
    const nextSelectedIds = selectedIds.filter((id) => eligibleIds.has(id));
    if (teamInvitation && !eligibleIds.has(teamInvitation.eventId)) {
      setError("Your invited division isn’t available for this profile. Check your details or contact the organizer.");
      return;
    }
    const matching = invitedTeamEvents.filter(id => eligibleIds.has(id));
    if (matching.length === 1 && !nextSelectedIds.length) nextSelectedIds.push(matching[0]);
    if (nextSelectedIds.join() !== selectedIds.join()) {
      setSelectedIds(nextSelectedIds);
      setCommerceQuote(null);
    }
    setStep(3);
  }

  function advanceFromEvents() {
    setError(null);
    const validationError = validateSelections();
    if (validationError) {
      setError(validationError);
      return;
    }
    if (commerce?.available && !commerceQuote) {
      setError(
        "Update your total before continuing. You can choose zero extras."
      );
      return;
    }
    setStep(4);
  }

  function selectionsPayload(): PublicRegistrationSelectionPayload[] {
    return selectedIds.map((eventId) => {
      const event = eventById.get(eventId)!;
      const teamFormat =
        String(event.competition_format || "").toUpperCase() ===
        "FOUR_PLAYER_TEAM";
      const partner = teamFormat
        ? { ...emptyPartnerState(event), mode: !isTeamInvite(eventId) && teamEntryModes[eventId] === "solo" ? "NEEDS_PARTNER" as const : "NONE" as const }
        : partnerDetails[eventId] || emptyPartnerState(event);
      return {
        event_option_id: eventId,
        registration_day_id: event.registration_day_id,
        partner_mode: partner.mode,
        partner_name: partner.name,
        partner_email: partner.email,
        partner_registration_key: partner.profileId ? partner.registeredPartner?.key : undefined,
        partner_phone: partner.phone,
        partner_dupr_id: partner.duprId,
        partner_skill: numericValue(partner.skill),
        partner_age: numericValue(partner.age),
        partner_gender: partner.gender,
        partner_note: partner.note,
        show_on_partner_board: partner.mode === "NEEDS_PARTNER" && partner.showOnBoard
      };
    });
  }

  function confirmationPath(
    saved: {
      registrationId: string;
      confirmationToken: string;
      emailStatus?: string | null;
    },
    teamSetupNeedsAttention = false
  ): string {
    if (partnerInvitation.token) return invitationReturnPath(clubSlug, partnerInvitation.token);
    const query = new URLSearchParams({
      confirmation_token: saved.confirmationToken
    });
    if (saved.emailStatus) query.set("email_status", saved.emailStatus);
    if (registrationSlug) query.set("tournament", registrationSlug);
    else query.set("tournament_id", tournamentId);
    if (teamSetupNeedsAttention) query.set("team_setup", "attention");
    return `/clubs/${clubSlug}/tournament-registration/confirmation?${query.toString()}`;
  }

  async function submitRegistration() {
    setError(null);
    if (partnerInvitation.token && (!partnerInvitation.invitation || partnerInvitation.error)) {
      setError(partnerInvitation.error || "Please wait while we verify your partner request."); return;
    }
    const selectionError = validateSelections();
    if (selectionError) {
      setStep(3);
      setError(selectionError);
      return;
    }
    if (needsPartnerBoardConsent && !partnerConsent) {
      setError("Please confirm that organizers may contact you about finding a partner.");
      return;
    }
    if (!termsAccepted) {
      setError("Confirm the tournament policies before submitting.");
      return;
    }
    if (commerce?.available && !commerceQuote) {
      setStep(3);
      setError(
        "Update your total before submitting. Prices or availability may have changed."
      );
      return;
    }
    setPending(true);
    let saved = savedRegistration;
    if (!saved) {
      const response = await submitClubTournamentRegistration(clubSlug, {
        attempt_id: attemptId,
        partner_invitation_token: partnerInvitation.token || null,
        tournament_id: tournamentId,
        registration_slug: registrationSlug || null,
        first_name: contact.firstName,
        last_name: contact.lastName,
        display_name: profile.displayName,
        email: contact.email,
        phone: contact.phone,
        // Public profile suggestions are never identity proof. Staff links the row after review.
        player_id: null,
        dupr_id: profile.duprId,
        doubles_skill: numericValue(profile.doublesSkill),
        singles_skill: numericValue(profile.singlesSkill),
        age: numericValue(contact.age),
        gender: contact.gender,
        notes: contact.notes,
        wants_partner_board_contact:
          needsPartnerBoardConsent && partnerConsent,
        terms_accepted: termsAccepted,
        website: "",
        selections: selectionsPayload(),
        commerce: commerce?.available
          ? {
              item_selections: commerceSelections,
              expected_quote_fingerprint:
                commerceQuote?.quote_fingerprint || "",
              idempotency_key: commerceIdempotencyKey
            }
          : null
      });
      if (response.data?.mode === "existing_registration") {
        setPending(false);
        setRecoveryEmail(contact.email.trim());
        setRecovery(response.data);
        setMode("recovery");
        return;
      }
      if (response.error || !response.data?.registration_id) {
        setPending(false);
        if (response.status === 409 && response.current_quote) {
          const nextQuote = response.current_quote;
          if (
            nextQuote.quote_fingerprint !==
            (commerceQuote?.quote_fingerprint || null)
          ) {
            setCommerceIdempotencyKey(crypto.randomUUID());
          }
          setCommerceQuote(nextQuote);
          setCommerceSelections(nextQuote.request.item_selections || []);
          setStep(3);
          setError(
            "The total changed. Review the updated price before submitting."
          );
          return;
        }
        if (response.status === 409) {
          setRecoveryEmail(contact.email.trim());
          setMode("edit");
          setError(null);
          return;
        }
        setError(response.error || "We couldn’t submit your registration. Please try again.");
        return;
      }
      if (!response.data.confirmation_token) {
        setPending(false);
        setError(
          "We saved your registration but couldn’t open the confirmation page. Contact the organizer before trying again."
        );
        return;
      }
      saved = {
        registrationId: response.data.registration_id,
        confirmationToken: response.data.confirmation_token,
        emailStatus: response.data.email_delivery?.status
      };
      setSavedRegistration(saved);
      if (selectedTeamEvents.length) {
        // From this point the saved registration and its signed bearer proof
        // are the recovery source. If the tab reloads during team creation,
        // the confirmation page resumes from durable server state.
        window.history.replaceState(null, "", confirmationPath(saved));
      }
    }

    const completedTeamEvents = new Set(createdTeamEventIds);
    for (const teamEvent of selectedTeamEvents) {
      if (!createsTeam(teamEvent.id)) continue;
      if (completedTeamEvents.has(teamEvent.id)) continue;
      const draft = teamDrafts[teamEvent.id];
      const teamResponse = await createPublicFourPlayerTeam(clubSlug, {
        tournament_id: tournamentId,
        event_option_id: teamEvent.id,
        team_name: draft.teamName.trim(),
        captain_registration_id: saved.registrationId,
        confirmation_token: saved.confirmationToken,
        members: newTeamMembers(draft, {
          registration_id: saved.registrationId,
          email: contact.email.trim().toLowerCase(),
          display_name: profile.displayName.trim(),
          gender: contact.gender
        }),
        idempotency_key: draft.idempotencyKey,
        website: ""
      });
      if (teamResponse.error) {
        setPending(false);
        setCreatedTeamEventIds([...completedTeamEvents]);
        window.location.href = confirmationPath(saved, true);
        return;
      }
      completedTeamEvents.add(teamEvent.id);
      setCreatedTeamEventIds([...completedTeamEvents]);
    }
    setPending(false);

    if (teamInvitation) teamInvitation.onSaved(confirmationPath(saved));
    else window.location.href = confirmationPath(saved);
  }

  const formContent = mode === "choose" ? (
      <section style={{ ...cardStyle, display: "grid", gap: "0.9rem" }} data-testid="registration-mode-chooser">
        <h2 style={{ margin: 0 }}>
          {registrationOpen ? "Register or make changes" : "Registration is closed"}
        </h2>
        <p style={{ color: "#475569", margin: 0 }}>
          {registrationOpen
            ? "Start a registration or update one you’ve already submitted."
            : "Already registered? You can still edit your registration."}
        </p>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem" }}>
          {registrationOpen ? (
            <button type="button" onClick={() => resetWizard("new")} style={primaryButtonStyle}>
              Start a registration
            </button>
          ) : null}
          <button type="button" onClick={() => resetWizard("edit")} style={secondaryButtonStyle}>
            Edit my registration
          </button>
        </div>
        {!registrationOpen && registrationClosedReason ? (
          <p style={{ color: "#92400e", margin: 0 }}>{registrationClosedReason}</p>
        ) : null}
      </section>
    ) : mode === "recovery" && recovery ? (
      <section style={{ ...cardStyle, display: "grid", gap: "0.9rem" }} data-testid="registration-existing-handoff" role="status">
        <h2 style={{ margin: 0 }}>{recovery.edit_link_status === "sent" ? "Check your email" : "You’re already registered"}</h2>
        <p style={{ color: "#475569", margin: 0 }}>{recovery.message}</p>
        {recovery.edit_link_status !== "locked" ? <>
          <p style={{ color: "#475569", margin: 0 }}>Use the edit link to add events or change your registration.{step > 1 ? " The event choices from this form haven’t been saved." : ""}</p>
          <p style={{ color: "#475569", margin: 0 }}>A partner may have registered you already. Your existing events and partnerships are still in place.</p>
          <button type="button" onClick={() => setMode("edit")} style={secondaryButtonStyle}>Request another edit link</button>
        </> : null}
        <button type="button" onClick={() => resetWizard("choose")} style={secondaryButtonStyle}>Back to registration choices</button>
      </section>
    ) : mode === "edit" ? (
      <section style={{ ...cardStyle, display: "grid", gap: "0.9rem" }} data-testid="registration-edit-mode">
        <div>
          <p style={{ color: "#2563eb", fontWeight: 800, margin: "0 0 0.35rem" }}>Edit my registration</p>
          <h2 style={{ margin: 0 }}>Request an edit link</h2>
        </div>
        <p style={{ color: "#475569", margin: 0 }}>
          Enter the email you registered with. We’ll send your edit link there.
        </p>
        <EditLinkRequestForm clubSlug={clubSlug} tournamentId={tournamentId} registrationSlug={registrationSlug} initialEmail={recoveryEmail} />
        {error ? <p role="alert" style={{ color: "#b91c1c", margin: 0 }}>{error}</p> : null}
        <button type="button" onClick={() => resetWizard("choose")} style={secondaryButtonStyle}>Back to registration choices</button>
      </section>
    ) : (
    <section style={{ display: "grid", gap: "1rem" }} data-testid="registration-new-wizard">
      <div style={{ ...cardStyle, background: "#f8fafc" }}>
        <p style={{ margin: 0, color: "#2563eb", fontWeight: 800 }}>New registration · Step {step} of 4</p>
        <p style={{ margin: "0.35rem 0 0", color: "#475569" }}>Name and contact · Player profile · Events and partners · Review</p>
      </div>

      {step === 1 ? (
        <section style={cardStyle} data-testid="registration-step-contact">
          <PartnerInvitationRegistrationNotice invitation={partnerInvitation.invitation} error={partnerInvitation.error} />
          <h2 style={{ marginTop: 0 }}>1. Name and contact</h2>
          <p style={{ color: "#475569" }}>
            We use these details to check division requirements. Only
            organizers can see your contact details.
          </p>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "0.75rem" }}>
            <label>First name *<br /><input aria-label="First name" aria-describedby="player-name-search-help" placeholder="Start typing your name" autoComplete="off" value={contact.firstName} onChange={(event) => updateContact("firstName", event.target.value)} style={inputStyle} /></label>
            <label>Last name *<br /><input aria-label="Last name" aria-describedby="player-name-search-help" placeholder="Or search by last name" autoComplete="off" value={contact.lastName} onChange={(event) => updateContact("lastName", event.target.value)} style={inputStyle} /></label>
            <div style={{ gridColumn: "1 / -1" }}>
              <p id="player-name-search-help" style={{ margin: "0 0 0.5rem", color: "#475569" }}>Type at least 2 characters of your first or last name to find your club profile.</p>
              {chosenNameProfile ? <p role="status" style={{ margin: 0, color: "#166534" }}>Profile selected: <strong>{chosenNameProfile.display_name}</strong>. Your profile ratings will be filled in.</p> : null}
              {nameLookupPending ? <p role="status">Finding player profiles…</p> : null}
              {nameLookupError ? <p role="status">{nameLookupError}</p> : null}
              {!profileChoiceMade && nameCandidates?.length ? (
                <fieldset style={{ margin: 0, border: "1px solid #cbd5e1", borderRadius: "8px", padding: "0.75rem" }}>
                  <legend>Is one of these you?</legend>
                  <div style={{ display: "grid", gap: "0.5rem" }}>
                    {nameCandidates.map((candidate) => <button key={candidate.id} type="button" onClick={() => selectNameSuggestion(candidate)} style={{ ...secondaryButtonStyle, minHeight: "44px", textAlign: "left" }}>{candidateLabel(candidate)}</button>)}
                  </div>
                  {nameCandidates.length >= 8 ? <p style={{ marginBottom: 0 }}>Keep typing to narrow the list.</p> : null}
                </fieldset>
              ) : !chosenNameProfile && nameCandidates && !nameLookupPending && !nameLookupError ? <p role="status">No matching profile found. Try your first or last name, or enter your full name and continue.</p> : null}
            </div>
            <label>Email *<br /><input aria-label="Email" type="email" value={contact.email} onChange={(event) => updateContact("email", event.target.value)} style={inputStyle} /></label>
            <label>Phone / WhatsApp<br /><input aria-label="Phone / WhatsApp" value={contact.phone} onChange={(event) => updateContact("phone", event.target.value)} style={inputStyle} /></label>
            <label>Age *<br /><input aria-label="Age" type="number" min="1" max="120" value={contact.age} onChange={(event) => updateContact("age", event.target.value)} style={inputStyle} /></label>
            <label>Gender *<br />
              <select aria-label="Gender" value={contact.gender} onChange={(event) => updateContact("gender", event.target.value)} style={inputStyle}>
                <option value="">Select</option><option>Women</option><option>Men</option><option>Non-binary</option><option>Other</option><option>Prefer not to say</option>
              </select>
            </label>
          </div>
          <label style={{ display: "block", marginTop: "0.75rem" }}>Notes for tournament staff<br /><textarea aria-label="Notes for tournament staff" aria-describedby="staff-notes-help" rows={3} value={contact.notes} onChange={(event) => updateContact("notes", event.target.value)} style={inputStyle} /></label>
          <p id="staff-notes-help" style={{ margin: "0.35rem 0 0", color: "#475569", fontSize: "0.9rem" }}>These notes are shared with tournament staff and do not appear on the public Partner Board.</p>
        </section>
      ) : null}

      {step === 2 ? (
        <section style={cardStyle} data-testid="registration-step-profile">
          <h2 style={{ marginTop: 0 }}>2. Player profile</h2>
          <p style={{ color: "#475569" }}>
            {resolution?.profile_candidates.length
              ? profile.candidateId
                ? "Your matching profile is selected. Check the details below, then continue."
                : "Choose your profile, or select None of these is me."
              : "We didn’t find a matching player profile. You can still continue."}
          </p>
          {resolution?.profile_candidates.length ? (
            <div style={{ display: "grid", gap: "0.5rem", marginBottom: "1rem" }}>
              {resolution.profile_candidates.map((candidate) => (
                <label key={candidate.id} style={{ border: "1px solid #cbd5e1", borderRadius: "10px", padding: "0.65rem" }}>
                  <input type="radio" name="profile_candidate" checked={profile.candidateId === candidate.id} onChange={() => selectCandidate(candidate)} /> {candidateLabel(candidate)}
                </label>
              ))}
              <label style={{ padding: "0.4rem" }}><input type="radio" name="profile_candidate" checked={profileChoiceMade && !profile.candidateId} onChange={() => selectCandidate(null)} /> None of these is me</label>
            </div>
          ) : null}
          <aside style={{ borderLeft: "4px solid #2563eb", padding: "0.65rem 0.8rem", background: "#eff6ff", marginBottom: "1rem" }}>
            Choosing a profile only fills in this form. An organizer will
            confirm that it belongs to you.
          </aside>
          {doublesSkillReadOnly ? <p style={{ color: "#475569" }}>Your doubles rating comes from your club profile and can’t be changed here.</p> : null}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "0.75rem" }}>
            <label>Display name *<br /><input aria-label="Display name" value={profile.displayName} onChange={(event) => updateProfile("displayName", event.target.value)} style={inputStyle} /></label>
            {!profile.candidateId ? (
              <label>DUPR ID<br /><input aria-label="DUPR ID" value={profile.duprId} onChange={(event) => updateProfile("duprId", event.target.value)} style={inputStyle} /></label>
            ) : null}
            <label>Doubles skill<br /><input aria-label="Doubles skill" type="number" min="1" max="7" step="any" inputMode="decimal" value={profile.doublesSkill} readOnly={doublesSkillReadOnly} onChange={(event) => updateProfile("doublesSkill", event.target.value)} style={{ ...inputStyle, ...(doublesSkillReadOnly ? { background: "#f1f5f9" } : {}) }} /></label>
            <label>
              Singles skill<br />
              <input aria-label="Singles skill" type="number" min="1" max="7" step="any" inputMode="decimal" aria-describedby="singles-skill-help" value={profile.singlesSkill} readOnly={singlesSkillReadOnly} onChange={(event) => updateProfile("singlesSkill", event.target.value)} style={{ ...inputStyle, ...(singlesSkillReadOnly ? { background: "#f1f5f9" } : {}) }} />
              <span id="singles-skill-help" style={{ display: "block", color: "#64748b", fontSize: "0.9rem", marginTop: "0.35rem" }}>
                {singlesSkillReadOnly ? "Your club profile rating can’t be changed here." : "No singles rating? Enter your current level or leave it blank."}
              </span>
            </label>
          </div>
        </section>
      ) : null}

      {step === 3 ? (
        <section style={cardStyle} data-testid="registration-step-events">
          <h2 style={{ marginTop: 0 }}>3. Events and partners</h2>
          <p style={{ color: "#475569" }}>
            Choose one division for each event on a given day. Picking another
            division will replace your earlier choice.
          </p>
          {groupedEvents.map(({ day, events: dayEvents }) => (
            <div key={day.id} style={{ marginBottom: "1rem" }}>
              <h3>{publicTournamentDayLabel(day.label, day.event_date)}</h3>
              <div style={{ display: "grid", gap: "0.6rem" }}>
                {dayEvents.map((eventOption) => {
                  const selected = selectedIds.includes(eventOption.id);
                  const partner = partnerDetails[eventOption.id] || emptyPartnerState(eventOption);
                  const genderNotice = selected ? publicEventGenderNotice(eventOption, eligibilityProfile, partner.mode === "HAS_PARTNER" ? partner.gender : null) : null;
                  return (
                    <article key={eventOption.id} style={{ border: "1px solid #e2e8f0", borderRadius: "12px", padding: "0.75rem", background: selected ? "#f8fafc" : "white" }}>
                      <label style={{ display: "flex", gap: "0.5rem", alignItems: "flex-start" }}>
                        <input type="checkbox" aria-label={`${eventOption.event_family_label} ${eventOption.division_name}`} checked={selected} disabled={eventOption.id === invitedEventId || eventOption.id === teamInvitation?.eventId} onChange={(event) => toggleEvent(eventOption.id, event.target.checked)} />
                        <span><strong>{publicTournamentEventLabel(eventOption.event_family_label, eventOption.division_name)}</strong><br /><span style={{ color: "#64748b" }}>{scheduledDaysLabel(eventOption, daysById) || "Schedule TBD"}<br />{eventMeta(eventOption)}</span></span>
                      </label>
                      {genderNotice ? <p role="status" style={{ color: "#92400e" }}>{genderNotice}</p> : null}
                      {isTeamInvite(eventOption.id) && (
                        <p style={{ color: "#166534" }}>
                          {teamInvitation ? `You’re invited to join ${teamInvitation.teamName}.` : "You have a team invitation for this division."}
                          {selected && (teamInvitation
                            ? " Submit your registration, then accept or decline here."
                            : " After registering, open your team invitation email to accept or decline.")}
                        </p>
                      )}
                      {selected && eventOption.id === invitedEventId ? <p>Partner: <strong>{partnerInvitation.invitation?.target_name}</strong>. PCS will add your partner automatically after registration.</p> : null}
                      {selected && eventOption.id !== invitedEventId &&
                      eventOption.partner_required &&
                      String(
                        eventOption.competition_format || ""
                      ).toUpperCase() !== "FOUR_PLAYER_TEAM" ? (
                        <div style={{ display: "grid", gap: "0.65rem", marginTop: "0.75rem" }}>
                          <label>Partner plan<br />
                            <select aria-label={`${eventOption.division_name} partner plan`} value={partner.mode} onChange={(event) => updatePartner(eventOption.id, { mode: event.target.value as PartnerState["mode"] })} style={inputStyle}>
                              <option value="HAS_PARTNER">I have a partner</option>
                              <option value="NEEDS_PARTNER">I need a partner</option>
                            </select>
                          </label>
                          {partner.mode === "HAS_PARTNER" ? (
                            <TournamentPartnerDetails
                              clubSlug={clubSlug}
                              tournamentId={tournamentId}
                              registrationSlug={registrationSlug}
                              labelPrefix={eventOption.division_name}
                              value={partner}
                              onChange={(patch) => updatePartner(eventOption.id, patch)}
                            />
                          ) : (
                            <label style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
                              <input type="checkbox" checked={partner.showOnBoard} disabled={!eventOption.partner_board_enabled} onChange={(event) => updatePartner(eventOption.id, { showOnBoard: event.target.checked })} /> List me as looking for a partner in this division
                            </label>
                          )}
                          <label>Public partner note (optional)<br /><textarea aria-label={`${eventOption.division_name} public partner note`} aria-describedby={`partner-note-help-${eventOption.id}`} rows={2} value={partner.note} onChange={(event) => updatePartner(eventOption.id, { note: event.target.value })} style={inputStyle} /></label>
                          <p id={`partner-note-help-${eventOption.id}`} style={{ margin: 0, color: "#475569", fontSize: "0.9rem" }}>Visible to everyone when you are listed in Players Needing Partners. Use Notes for tournament staff for private messages to organizers.</p>
                        </div>
                      ) : null}
                    </article>
                  );
                })}
              </div>
            </div>
          ))}
          {!eligibleEvents.length ? (
            <p>{selectableEvents.length ? "No available divisions match your age and skill level." : "No events are open for registration."}</p>
          ) : null}
          {selectedTeamEvents.filter(event => !isTeamInvite(event.id)).map((teamEvent) => (
            <section key={teamEvent.id} style={{ ...cardStyle, marginTop: "1rem" }} data-testid="four-player-entry-plan">
              <h3 style={{ marginTop: 0 }}>{publicTournamentEventLabel(teamEvent.event_family_label, teamEvent.division_name)}</h3>
              <label>
                How are you registering?
                <select
                  aria-label={`${teamEvent.division_name} team plan`}
                  style={{ ...inputStyle, marginTop: "0.4rem" }}
                  value={teamEntryModes[teamEvent.id] || "team"}
                  onChange={(change) => setTeamEntryModes(current => ({ ...current, [teamEvent.id]: change.target.value as "team" | "solo" }))}
                >
                  <option value="team">I’m registering a full or partial team</option>
                  <option value="solo">I need a team</option>
                </select>
              </label>
              {teamEntryModes[teamEvent.id] === "solo" ? (
                <p style={{ color: "#475569", marginBottom: 0 }}>
                  Your name will appear under players needing a team. The organizer can place you on a team later.
                </p>
              ) : (
                <FourPlayerTeamRegistrationCard
                  event={teamEvent}
                  captainName={profile.displayName}
                  captainEmail={contact.email}
                  captainGender={contact.gender}
                  value={
                    teamDrafts[teamEvent.id] ||
                    newTeamRegistrationDraft(contact.gender)
                  }
                  onChange={(draft) =>
                    setTeamDrafts((current) => ({
                      ...current,
                      [teamEvent.id]: draft
                    }))
                  }
                />
              )}
            </section>
          ))}
          <p><strong>Estimated total:</strong> ${totalPrice.toFixed(2)}</p>
          {commerce?.available ? (
            <TournamentCommerceChooser
              clubSlug={clubSlug}
              tournamentId={tournamentId}
              eventOptionIds={selectedIds}
              catalog={commerce}
              timeZone={timeZone}
              initialSelections={commerceSelections}
              disabled={pending}
              onReviewChange={updateCommerceReview}
            />
          ) : null}
        </section>
      ) : null}

      {step === 4 ? (
        <section style={cardStyle} data-testid="registration-step-review">
          <h2 style={{ marginTop: 0 }}>4. Review and submit</h2>
          <p><strong>Player:</strong> {profile.displayName} · {contact.age} · {contact.gender}</p>
          <p><strong>Email:</strong> {contact.email}</p>
          <ul>
            {selectedIds.map((id) => {
              const event = eventById.get(id)!;
              const partner = partnerDetails[id] || emptyPartnerState(event);
              const teamDraft = teamDrafts[id];
              const entryLabel =
                String(event.competition_format || "").toUpperCase() ===
                "FOUR_PLAYER_TEAM"
                  ? isTeamInvite(id)
                    ? `${teamInvitation?.teamName || "Team invitation"} · Accept after registration`
                    : teamEntryModes[id] === "solo" ? "Individual signup · Needs a team" : teamRegistrationSummary(teamDraft)
                  : id === invitedEventId ? `Partner: ${partnerInvitation.invitation?.target_name} (automatic pairing)` : event.partner_required
                ? partner.mode === "HAS_PARTNER" ? `Partner: ${partner.name}` : "Needs partner"
                : isDoublesEvent(event) ? "Registered as an individual" : "Singles";
              return <li key={id}>{scheduledDaysLabel(event, daysById) || "Schedule TBD"} · {publicTournamentEventLabel(event.event_family_label, event.division_name)} · {entryLabel}</li>;
            })}
          </ul>
          <p>
            <strong>Amount due to organizer:</strong>{" "}
            {commerceQuote
              ? `$${(commerceQuote.total_minor / 100).toFixed(2)}`
              : `$${totalPrice.toFixed(2)}`}
          </p>
          {commerceQuote?.lines.some(
            (line) => line.line_type !== "EVENT"
          ) ? (
            <>
              <h3>Extras and bundles</h3>
              <ul>
                {commerceQuote.lines
                  .filter((line) => line.line_type !== "EVENT")
                  .map((line) => (
                    <li key={line.line_key}>
                      {line.quantity} × {line.label}
                      {line.option_label ? ` — ${line.option_label}` : ""} · $
                      {(line.final_total_minor / 100).toFixed(2)}
                    </li>
                  ))}
              </ul>
            </>
          ) : null}
          {commerceQuote ? (
            <p style={{ color: "#475569" }}>
              You’ll pay the tournament organizer separately; we won’t charge
              you here.
            </p>
          ) : null}
          {needsPartnerBoardConsent ? (
            <label style={{ display: "flex", gap: "0.5rem", alignItems: "flex-start", marginBottom: "0.75rem" }}>
              <input type="checkbox" checked={partnerConsent} onChange={(event) => setPartnerConsent(event.target.checked)} /> The organizers may contact me about finding a partner.
            </label>
          ) : null}
          <label style={{ display: "flex", gap: "0.5rem", alignItems: "flex-start" }}>
            <input type="checkbox" checked={termsAccepted} onChange={(event) => setTermsAccepted(event.target.checked)} /> My information is correct, and I agree to the tournament rules and refund policy.
          </label>
        </section>
      ) : null}

      {error ? <p role="alert" style={{ color: "#b91c1c", margin: 0 }}>{error}</p> : null}
      <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem" }}>
        {step > 1 ? <button type="button" disabled={Boolean(savedRegistration) || pending} onClick={() => { setError(null); setStep((current) => current - 1); }} style={secondaryButtonStyle}>Back</button> : <button type="button" onClick={teamInvitation?.onBack ?? (() => resetWizard("choose"))} style={secondaryButtonStyle}>Back</button>}
        {step === 1 ? <button type="button" onClick={resolveProfile} disabled={pending} style={primaryButtonStyle}>{pending ? "Checking…" : "Continue"}</button> : null}
        {step === 2 ? <button type="button" onClick={advanceFromProfile} style={primaryButtonStyle}>Continue to events</button> : null}
        {step === 3 ? <button type="button" onClick={advanceFromEvents} style={primaryButtonStyle}>Review registration</button> : null}
        {step === 4 ? <button type="button" onClick={submitRegistration} disabled={pending} style={primaryButtonStyle}>{pending ? "Submitting…" : savedRegistration ? "Finish team registration" : "Submit registration"}</button> : null}
      </div>
    </section>
  );

  return (
    <>
      {registrationOpen && mode !== "new" && mode !== "recovery" ? (
        <article
          style={{
            ...cardStyle,
            marginBottom: "1rem",
            display: "flex",
            flexWrap: "wrap",
            gap: "1rem",
            alignItems: "center",
            justifyContent: "space-between",
            background: "#eff6ff",
            borderColor: "#93c5fd"
          }}
        >
          <div>
            <h2 style={{ margin: 0 }}>Ready to register?</h2>
            <p style={{ color: "#475569", margin: "0.35rem 0 0" }}>
              Choose from {selectableEvents.length} open division
              {selectableEvents.length === 1 ? "" : "s"} below.
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              resetWizard("new");
              requestAnimationFrame(() => {
                formRef.current?.scrollIntoView({ block: "start" });
                formRef.current?.querySelector<HTMLInputElement>('[aria-label="First name"]')?.focus({ preventScroll: true });
              });
            }}
            style={{
              display: "inline-block",
              border: 0,
              font: "inherit",
              cursor: "pointer",
              padding: "0.7rem 1rem",
              borderRadius: "999px",
              background: "#0f172a",
              color: "white",
              textDecoration: "none",
              fontWeight: 800
            }}
          >
            Register now
          </button>
        </article>
      ) : null}

      {overview}
      <div id="manage-registration" style={{ scrollMarginTop: "1rem" }}>
        <div id="registration-form" ref={formRef} style={{ scrollMarginTop: "1rem" }}>
          {formContent}
        </div>
      </div>
    </>
  );
}
