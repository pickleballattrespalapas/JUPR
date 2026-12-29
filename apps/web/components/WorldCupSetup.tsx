"use client";

import { championshipSizes, cupSettings, cupTiebreak, openingSizes, placementSizes, poolGames, poolRounds, qualification, type CupPreview, type CupSetup } from "@/lib/worldCup";

const grid = { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 185px), 1fr))", gap: ".85rem" };
const select = { width: "100%", font: "inherit", fontWeight: 500, color: "#0f172a", padding: ".6rem", border: "1px solid #94a3b8", background: "white", borderRadius: 8, marginTop: ".3rem" };

type Props = { count: number; value: CupSetup; onChange: (settings: CupSetup) => void; finalsOnly?: boolean };

export function WorldCupSetup({ count, value, onChange, finalsOnly = false }: Props) {
  const { pool_size: size, championship_size: championship, placement_size: placement } = value;
  const groups = count / size;
  const games = poolGames(size) + poolGames(championship);
  const otherGames = poolGames(size) + poolGames(placement);
  const update = (change: Partial<CupSetup>) => onChange(cupSettings(count, { ...value, ...change }));
  return <section style={{ border: "1px solid #99d6ce", background: "#f0fdfa", borderRadius: 12, padding: "1rem", minWidth: 0 }}>
    <h3 style={{ margin: "0 0 .75rem" }}>{finalsOnly ? "Final pool sizes" : "World Cup format"}</h3>
    <div style={{ ...grid, fontWeight: 700 }}>
      {!finalsOnly && <>
        <label>Opening pools
          <select value={size} style={select} onChange={e => update({ pool_size: Number(e.target.value) })}>
            {openingSizes(count).map(k => <option key={k} value={k}>{count / k} pools of {k}</option>)}
          </select>
        </label>
        <label>Opening draw
          <select value={value.draw} style={select} onChange={e => update({ draw: e.target.value as CupSetup["draw"] })}>
            <option value="snake">Snake seeding</option><option value="manual">Manual pool order</option>
          </select>
        </label>
      </>}
      <label>Championship pool
        <select value={championship} style={select} onChange={e => update({ championship_size: Number(e.target.value) })}>
          {championshipSizes(count, size).map(k => <option key={k} value={k}>{k} players · {poolGames(k)} games each</option>)}
        </select>
      </label>
      {count === 10 ? <div>Places {championship + 1}–10
        <div style={{ marginTop: ".7rem", fontWeight: 500 }}>{placement} players · {poolGames(placement)} games each</div>
      </div> : <label>Placement pools
        <select value={placement} style={select} onChange={e => update({ placement_size: Number(e.target.value) })}>
          {placementSizes(count, championship).map(k => <option key={k} value={k}>{(count - championship) / k} × {k} players · {k - 1} games</option>)}
        </select>
      </label>}
    </div>
    <p style={{ marginBottom: ".4rem" }}><strong>{Math.floor(count / 4)} courts · {poolRounds(size)} opening rounds · {championship === placement
      ? games + " games per player" : games + " games for finalists, " + otherGames + " for everyone else"}</strong></p>
    {count === 10 && <p style={{ margin: ".4rem 0" }}>Each player sits out once in pool play. {placement === 6
      ? "The championship takes 3 rounds. Places 5–10 take 9 rounds on the second court. Each of those six players sits out three times and repeats one partner."
      : "Both final pools play 5 rounds with one bye per player."}</p>}
    <p style={{ margin: ".4rem 0" }}>{qualification(groups, championship)} Everyone else plays for placement, grouped by pool finish. All final pools start at 0–0.</p>
    {!finalsOnly && <p style={{ margin: ".4rem 0 0", color: "#334155" }}>{value.draw === "snake"
      ? "List players strongest to weakest. Seeds go across the pools and back in reverse order."
      : "Enter the first " + size + " players for Pool A, then the next " + size + " for Pool B, and so on."}
      {" "}Everyone partners once with each player in their opening pool. {cupTiebreak} Confirm all players before starting. The roster locks and every match needs a score.</p>}
  </section>;
}

type PreviewGame = { court?: number; sideA?: string[]; sideB?: string[]; byeParticipantIds?: string[] };
type PreviewRound = { number: number; matches?: PreviewGame[] };
type DrawNames = Map<string, { name: string }>;

export function openingCards(draw: CupPreview, names: DrawNames, rounds: PreviewRound[]) {
  const side = (ids: string[] = []) => ids.map(id => names.get(id)?.name || id).join(" + ");
  return draw.openingPools.map(pool => ({
    ...pool,
    games: rounds.flatMap(round => (round.matches ?? []).filter(game => pool.ids.includes(game.sideA?.[0] ?? ""))
      .map(game => ({ round: round.number, court: game.court, a: side(game.sideA), b: side(game.sideB), bye: side(game.byeParticipantIds) })))
  }));
}

export function WorldCupDraw({ draw, names, rounds }: { draw: CupPreview; names: DrawNames; rounds: PreviewRound[] }) {
  return <div style={{ ...grid, gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 310px), 1fr))", marginBlock: "1rem" }}>
    {openingCards(draw, names, rounds).map(pool => <article key={pool.label} style={{ background: "#f0fdfa", border: "1px solid #99d6ce", borderRadius: 10, padding: ".8rem", overflowWrap: "anywhere" }}>
      <strong style={{ color: "#115e59" }}>{pool.label}</strong>
      <p style={{ margin: ".45rem 0" }}>{pool.ids.map(id => names.get(id)?.name || id).join(" · ")}</p>
      <details open={pool.ids.length <= 5}>
        <summary style={{ cursor: "pointer", fontWeight: 700 }}>{pool.games.length} games</summary>
        {pool.games.map(g => <div key={g.round + "-" + g.court} style={{ borderTop: "1px solid #99d6ce", padding: ".4rem 0", fontSize: ".9rem" }}>
          <small>Round {g.round} · Court {g.court}</small><br />{g.a} vs. {g.b}
          {g.bye && <div>Sitting out · {g.bye}</div>}
        </div>)}
      </details>
    </article>)}
  </div>;
}
