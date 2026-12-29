import type { PlayGeneratorStanding } from "@/components/PlayGeneratorStandingsTable";

export type CupSetup = {
  pool_size: number;
  championship_size: number;
  placement_size: number;
  draw: "snake" | "manual";
};
export type CupAction =
  | { action: "review"; championship_size: number; placement_size: number }
  | { action: "resolve"; orders: Record<string, string[]> }
  | { action: "start_finals" }
  | { action: "manual_finals"; pools: string[][] };
export type CupTable = {
  label: string;
  rows: Array<PlayGeneratorStanding & {
    place: number; pool: string; tied?: boolean; decided?: boolean; wildCard?: boolean;
  }>;
};
export type PoolGame = {
  id: string; round: number; court: number; sideA: string[]; sideB: string[];
  byes?: string[];
  scoreA: number | null; scoreB: number | null; version: number;
};
export type PoolCard = {
  key: string; label: string; players: { id: string; name: string }[];
  managerId?: string | null;
  games: PoolGame[];
};
export type CupView = {
  pools: PoolCard[];
  openingSchedule?: PoolCard[];
  phase: "pool" | "final";
  stageScored: boolean;
  advancement?: "manual" | "automatic" | null;
  poolSize: number;
  finalSizes: number[];
  opening: CupTable[];
  projected: CupTable[];
  finals: CupTable[];
  ties: Array<{ key: string; label: string; players: Array<{ id: string; name: string }> }>;
  champion: string | null;
};
export type CupPreview = { openingPools: Array<{ label: string; ids: string[] }> };

// Allow only full pools and reserve a championship spot for every winner.
export const openingSizes = (n: number) => n === 10 ? [5] : [4, 8].filter(size => n % size === 0 && n / size >= 2 && n / size <= 8);
export const cupCounts = Array.from({ length: 40 }, (_, i) => i + 1).filter(n => openingSizes(n).length);
export const cupCount = (count: number) => cupCounts.find(n => n >= count) ?? 40;
export const championshipSizes = (n: number, size: number) => n === 10 ? [5, 4] : [4, 8].filter(k => k >= n / size && k < n);
export const placementSizes = (n: number, championship: number) => n === 10 ? [n - championship] : [4, 8].filter(k => (n - championship) % k === 0);
export const poolRounds = (size: number) => size === 5 ? 5 : size === 6 ? 9 : size - 1;
export const poolGames = (size: number) => size === 6 ? 6 : size - 1;

export function cupSettings(n: number, settings?: Partial<CupSetup>): CupSetup {
  const valid = (values: number[], desired?: number) => desired && values.includes(desired) ? desired : values[0];
  const pool_size = valid(openingSizes(n), settings?.pool_size);
  const championship_size = valid(championshipSizes(n, pool_size),
    n === 10 && settings?.pool_size !== 5 ? undefined : settings?.championship_size);
  const placement_size = valid(placementSizes(n, championship_size), settings?.placement_size);
  return { pool_size, championship_size, placement_size, draw: settings?.draw === "manual" ? "manual" : "snake" };
}

export function qualification(groups: number, size: number) {
  const guaranteed = Math.floor(size / groups);
  const extras = size % groups;
  const places = ["", "", "runners-up", "third-place players", "fourth-place players"];
  const direct = guaranteed === 1 ? "Each pool winner qualifies" : "The top " + guaranteed + " from each pool qualify";
  return direct + (extras ? ", plus the best " + (extras === 1 ? (guaranteed === 1 ? "runner-up" : "third-place player") : extras + " " + places[guaranteed + 1]) : "") + ".";
}

export const cupTiebreak = "Rank by wins, then point differential, then points scored. The organizer settles any remaining tie.";
