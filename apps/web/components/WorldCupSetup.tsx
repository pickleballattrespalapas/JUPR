"use client";

import { championshipSizes, cupSettings, cupTiebreak, openingSizes, placementSizes, qualification, type CupPreview, type CupSetup } from "@/lib/worldCup";

const grid = { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 185px), 1fr))", gap: ".85rem" };
const select = { width: "100%", font: "inherit", fontWeight: 500, color: "#0f172a", padding: ".6rem", border: "1px solid #94a3b8", background: "white", borderRadius: 8, marginTop: ".3rem" };

type Props = { count: number; value: CupSetup; onChange: (settings: CupSetup) => void; finalsOnly?: boolean };

export function WorldCupSetup({ count, value, onChange, finalsOnly = false }: Props) {
  const { pool_size: size, championship_size: championship, placement_size: placement } = value;
  const groups = count / size;
  const games = size + championship - 2;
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
          {championshipSizes(count, size).map(k => <option key={k} value={k}>{k} players · {k - 1} games</option>)}
        </select>
      </label>
      <label>Placement pools
        <select value={placement} style={select} onChange={e => update({ placement_size: Number(e.target.value) })}>
          {placementSizes(count, championship).map(k => <option key={k} value={k}>{(count - championship) / k} × {k} players · {k - 1} games</option>)}
        </select>
      </label>
    </div>
    <p style={{ marginBottom: ".4rem" }}><strong>{count / 4} courts · {size - 1} opening rounds · {championship === placement
      ? games + " games per player" : games + " games for finalists, " + (size + placement - 2) + " for everyone else"}</strong></p>
    <p style={{ margin: ".4rem 0" }}>{qualification(groups, championship)} Everyone else plays for placement, grouped by pool finish. All final pools start at 0–0.</p>
    {!finalsOnly && <p style={{ margin: ".4rem 0 0", color: "#334155" }}>{value.draw === "snake"
      ? "List players strongest to weakest. Seeds go across the pools and back in reverse order."
      : "Enter the first " + size + " players for Pool A, then the next " + size + " for Pool B, and so on."}
      {" "}Partners rotate once through each pool. {cupTiebreak} Confirm all players before starting. The roster locks and every match needs a score.</p>}
  </section>;
}

export function WorldCupDraw({ draw, names }: { draw: CupPreview; names: Map<string, { name: string }> }) {
  return <div style={{ ...grid, marginBlock: "1rem" }}>
    {draw.openingPools.map(pool => <article key={pool.label} style={{ background: "#f0fdfa", border: "1px solid #99d6ce", borderRadius: 10, padding: ".8rem", overflowWrap: "anywhere" }}>
      <strong style={{ color: "#115e59" }}>{pool.label}</strong>
      <ol style={{ margin: ".5rem 0 0", paddingLeft: "1.3rem" }}>{pool.ids.map(id => <li key={id}>{names.get(id)?.name}</li>)}</ol>
    </article>)}
  </div>;
}
