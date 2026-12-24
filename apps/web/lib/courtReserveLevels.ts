import { normalizeCourtReserveName } from "./courtReserveRosterImport";

export type LevelPlayer = {
  id: number; name: string; current: number | null; peak: number | null;
  games: number; peak_date: string | null; level: string | null; protected: boolean; flags: string[];
};
export type LevelReport = {
  period: { start_date: string; end_date: string; timezone: string };
  as_of: string; season_start: string; levels: string[]; rows: LevelPlayer[];
};
export type Check = { assigned: string; note: string; update: boolean; verify: boolean };
export type Comparison = { checks: Map<number, Check>; unmatched: string[] };

// Only pasted spreadsheet cells are inspected. Never guess identities or treat a
// missing row as evidence that a person's CourtReserve rating is blank.
export function compareLevels(report: LevelReport, cells: string): Comparison {
  const lines = cells.split(/\r?\n/).filter(line => line.trim()).map(line => line.split("\t").map(v => v.trim()));
  const header = (lines.shift() || []).map(value => value.toLowerCase().replace(/[^a-z]/g, ""));
  const full = header.findIndex(value => ["fullname", "name", "playername", "membername"].includes(value));
  const first = header.indexOf("firstname"), last = header.indexOf("lastname"), rating = header.indexOf("jupr");
  if (rating < 0 || header.lastIndexOf("jupr") !== rating || (full < 0 && (first < 0 || last < 0)) || !lines.length) {
    throw new Error("Copy the column headings and rows from the spreadsheet. Include Full Name or First Name and Last Name, plus JUPR.");
  }
  const byName = new Map<string, LevelPlayer[]>();
  for (const row of report.rows) {
    const key = normalizeCourtReserveName(row.name);
    byName.set(key, [...(byName.get(key) || []), row]);
  }
  const checks = new Map<number, Check>(), unmatched: string[] = [];
  const normalize = (s: string) => s.replace(/[–—]/g, "-").replace(/\s/g, "");
  for (const line of lines) {
    const name = full >= 0 ? line[full] : [line[first], line[last]].join(" ").trim();
    if (!name || line.length !== header.length) throw new Error("A row has a missing name or column. Check the pasted cells.");
    const candidates = byName.get(normalizeCourtReserveName(name)) || [];
    if (!candidates.length) { unmatched.push(name); continue; }
    for (const row of candidates) {
      const assigned = line[rating];
      if (checks.has(row.id) || candidates.length > 1) {
        checks.set(row.id, { assigned: "", note: "Duplicate name", update: false, verify: true });
        continue;
      }
      const existing = report.levels.findIndex(level => level === normalize(assigned));
      const proposed = report.levels.indexOf(row.level || "");
      if (assigned && existing < 0) {
        checks.set(row.id, { assigned, note: "Unknown level", verify: true, update: false });
      } else if (proposed < 0 || row.flags.length || existing > proposed) {
        checks.set(row.id, { assigned, note: existing > proposed ? "Keep and review" : "Check record", verify: true, update: false });
      } else {
        const note = existing === proposed ? "Same level" : existing === -1 ? "Set level" : "Raise level";
        checks.set(row.id, { assigned, note, verify: false, update: existing !== proposed });
      }
    }
  }
  return { checks, unmatched };
}

export function suggestedCheck(row: LevelPlayer, comparison: Comparison | null): Check {
  return comparison?.checks.get(row.id) || {
    assigned: "", note: comparison ? "No name match" : "", update: false, verify: Boolean(comparison)
  };
}

function cell(value: string | number | null) {
  const text = String(value ?? "");
  // Prevent user-entered names being interpreted as spreadsheet formulas.
  return '"' + (/^[\s\u0000-\u001f]*[=+@-]/.test(text) ? "'" : "") + text.replace(/"/g, '""') + '"';
}

export function levelCsv(report: LevelReport, rows: LevelPlayer[], comparison: Comparison | null): string {
  const data = rows.map(row => {
    const check = suggestedCheck(row, comparison);
    return [row.name, row.id, row.current, row.peak, row.peak_date, row.games, row.level,
      row.protected ? "Yes" : "No", check.assigned, [check.note, ...row.flags].filter(Boolean).join(" / "),
      report.period.start_date, report.period.end_date];
  });
  return "\uFEFF" + [["Player", "PCS ID", "Current PCS", "Highest PCS", "First observed", "Rated games",
    "Proposed JUPR", "Higher band retained", "Existing JUPR (pasted)", "Review", "From", "Through"], ...data]
    .map(row => row.map(cell).join(",")).join("\r\n");
}
