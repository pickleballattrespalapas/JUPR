import type { PublicTournamentRosterEntry } from "./tournamentRegistrationApi";

/** Count registered people once per event, including across repeated roster rows. */
export function countIndividualEventEntries(entries: PublicTournamentRosterEntry[]): number {
  const keys = new Set<string>();
  entries.forEach((entry, rowIndex) => {
    entry.members.forEach((member, memberIndex) => {
      if (member.registration_pending) return;
      // Older API responses have no opaque member key. Keep those responses
      // usable without merging different players who happen to share a name.
      keys.add(member.event_entry_key || `legacy:${entry.public_entry_key || rowIndex}:${memberIndex}`);
    });
    // Only a saved selection has a public event key. An invitation by itself
    // neither enters the player nor counts as acceptance.
    for (const invitee of entry.invited_team_members || []) {
      if (invitee.event_entry_key) keys.add(invitee.event_entry_key);
    }
  });
  return keys.size;
}
