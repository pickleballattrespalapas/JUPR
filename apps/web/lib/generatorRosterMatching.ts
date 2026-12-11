import { playerSearchKey } from "@/lib/playerSearch";

type DirectoryPlayer = { id: number | string; name: string };
type Profile = { id: number; name: string; key: string };

export function normalizeRosterName(value: string): string {
  return String(value || "").trim().replace(/\s+/g, " ").toLowerCase();
}

export function indexRosterProfiles(players: DirectoryPlayer[]) {
  const byName = new Map<string, Profile[]>();
  const profiles: Profile[] = [];
  const seenIds = new Set<number>();
  for (const player of players) {
    const id = Number(player.id);
    const name = (player.name || "").trim().replace(/\s+/g, " ");
    if (!Number.isSafeInteger(id) || id <= 0 || !name || seenIds.has(id)) continue;
    seenIds.add(id);
    const profile = { id, name, key: playerSearchKey(name) };
    const group = byName.get(profile.key);
    if (group) group.push(profile);
    else byName.set(profile.key, [profile]);
    profiles.push(profile);
  }
  return { byName, profiles };
}

// Bounded edit distance, counting a swap of two adjacent letters as one typo.
function typoDistance(left: string, right: string, limit: number): number {
  if (Math.abs(left.length - right.length) > limit) return Infinity;
  let previous = Array.from({ length: right.length + 1 }, (_, index) => index);
  let older = [...previous];
  let current = [...previous];
  for (let i = 1; i <= left.length; i++) {
    current[0] = i;
    let best = i;
    for (let j = 1; j <= right.length; j++) {
      current[j] = Math.min(previous[j] + 1, current[j - 1] + 1,
        previous[j - 1] + Number(left[i - 1] !== right[j - 1]));
      if (i > 1 && j > 1 && left[i - 1] === right[j - 2] && left[i - 2] === right[j - 1]) {
        current[j] = Math.min(current[j], older[j - 2] + 1);
      }
      best = Math.min(best, current[j]);
    }
    if (best > limit) return Infinity;
    [older, previous, current] = [previous, current, older];
  }
  return previous[right.length] <= limit ? previous[right.length] : Infinity;
}

function suggestedProfiles(query: string, profiles: Profile[]): Profile[] {
  if (query.length < 2) return [];
  const parts = query.split(" ");
  const limit = Math.min(3, Math.floor(query.length / 4));
  const ranked = [];
  for (const profile of profiles) {
    let distance = typoDistance(query, profile.key, limit);
    // Also offer partial or reversed names. These always require a selection.
    const words = profile.key.split(" ");
    if (parts.length === 1 && limit > 0 && words.length > 1) {
      for (const word of words) distance = Math.min(distance, typoDistance(query, word, limit) + 1);
    }
    const prefix = parts.every(part => words.some(word => word.startsWith(part)));
    if (Number.isFinite(distance) || prefix) ranked.push({ profile, distance });
  }
  return ranked.sort((a, b) => a.distance - b.distance
    || a.profile.name.localeCompare(b.profile.name) || a.profile.id - b.profile.id)
    .slice(0, 4).map(entry => entry.profile);
}

export function matchRosterProfiles(
  names: string[], linkedIds: Record<string, number>, directory: ReturnType<typeof indexRosterProfiles>
) {
  const usedIds = new Set<number>();
  const occurrences = new Map<string, number>();
  for (const name of names) {
    const key = playerSearchKey(name);
    occurrences.set(key, (occurrences.get(key) || 0) + 1);
    const id = linkedIds[normalizeRosterName(name)];
    if (id > 0) usedIds.add(id);
  }
  const automatic = new Map<string, Profile>();
  const review = [];
  for (const name of names) {
    const rosterKey = normalizeRosterName(name);
    if (linkedIds[rosterKey] > 0) continue;
    const key = playerSearchKey(name);
    const exact = directory.byName.get(key);
    if (exact?.length === 1 && occurrences.get(key) === 1 && !usedIds.has(exact[0].id)) {
      automatic.set(rosterKey, exact[0]);
    } else {
      review.push({ name, candidates: exact || suggestedProfiles(key, directory.profiles) });
    }
  }
  return { automatic, review };
}
