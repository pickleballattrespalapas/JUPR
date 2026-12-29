"use client";

import { useState } from "react";
import { cupTiebreak, qualification, type CupAction, type CupSetup, type CupTable, type CupView } from "@/lib/worldCup";
import { WorldCupSetup } from "./WorldCupSetup";

const box = { background: "#fff", border: "1px solid #cbd5e1", borderRadius: 12, padding: "1rem", minWidth: 0 };
const grid = { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 330px), 1fr))", gap: ".8rem", alignItems: "start" };
const button = { border: 0, padding: ".7rem 1rem", borderRadius: 25, background: "#0f172a", color: "white", cursor: "pointer", fontWeight: 800, marginTop: ".75rem" };
const cell = { padding: ".55rem .25rem", textAlign: "right" as const, whiteSpace: "nowrap" as const };
const name = { padding: ".55rem .3rem", textAlign: "left" as const, overflowWrap: "anywhere" as const, width: "100%" };

function Tables({ tables, projection = false, moved }: {
  tables: CupTable[]; projection?: boolean; moved?: Map<string, string>;
}) {
  return <div style={grid}>{tables.map(table => {
    const top = table.label === "Championship";
    return <section key={table.label} style={{ ...box, padding: ".8rem", borderColor: top ? "#0f766e" : "#cbd5e1" }}>
      <h3 style={{ margin: "0 0 .35rem", color: top ? "#0f766e" : "#0f172a" }}>{table.label}</h3>
      <div style={{ overflowX: "auto" }}><table aria-label={table.label} style={{ width: "100%", borderCollapse: "collapse", fontSize: ".9rem", fontVariantNumeric: "tabular-nums" }}>
        <thead><tr style={{ color: "#475569" }}>
          <th style={cell}>{projection ? "From" : "#"}</th><th style={name}>Player</th>
          <th style={cell}>W–L</th><th style={cell}>Diff</th><th style={cell}>Pts</th>
        </tr></thead>
        <tbody>{table.rows.map(row => <tr key={row.participantId} style={{ borderTop: "1px solid #e2e8f0", background: top && !projection && row.rank === 1 && !row.tied && row.matches > 0 ? "#ccfbf1" : undefined }}>
          <td style={cell}>{projection ? row.pool.slice(-1) + row.place : !row.matches ? "–" : row.tied ? "=" : row.rank}</td>
          <th scope="row" style={name}>{row.name}
            {moved?.has(row.participantId) && <small style={{ display: "block", color: "#92400e" }}>PCS recommended {moved.get(row.participantId)}</small>}
            {row.wildCard && !moved?.has(row.participantId) && <small style={{ display: "block", color: "#0f766e" }}>Wild card</small>}
            {row.decided && <small style={{ display: "block", color: "#475569" }}>Organizer decision</small>}
          </th>
          <td style={cell}>{row.wins}–{row.losses}</td>
          <td style={cell}>{row.differential > 0 ? "+" : ""}{row.differential}</td>
          <td style={cell}>{row.pointsFor}</td>
        </tr>)}</tbody>
      </table></div>
    </section>;
  })}</div>;
}

type Controls = { busy?: boolean; onAction?: (action?: CupAction) => void };
function TieReview({ ties, busy, onAction }: { ties: CupView["ties"] } & Controls) {
  const [orders, setOrders] = useState<Record<string, string[]>>({});
  const ready = ties.every(tie => orders[tie.key]?.length === tie.players.length);
  return <section style={{ ...box, background: "#fffbeb", borderColor: "#fcd34d" }}>
    <h3 style={{ margin: 0 }}>Organizer decision needed</h3>
    <p>These players are level on wins, differential and points. {onAction ? "Select each tied group in finishing order, highest first. Use Undo to change a selection." : "The organizer will confirm their order."}</p>
    <div style={grid}>{ties.map(tie => {
      const picked = orders[tie.key] || [];
      return <section key={tie.key} aria-label={tie.label + " tie"}><strong>{tie.label}</strong>
        {onAction ? <>
          <div style={{ display: "flex", gap: ".4rem", flexWrap: "wrap", margin: ".5rem 0" }}>
            {tie.players.filter(p => !picked.includes(p.id)).map(p => <button type="button" key={p.id} disabled={busy}
              style={{ ...button, margin: 0, padding: ".6rem .8rem" }}
              onClick={() => setOrders({ ...orders, [tie.key]: [...picked, p.id] })}>{p.name}</button>)}
          </div>
          {picked.length > 0 && <div>{picked.map(id => tie.players.find(p => p.id === id)?.name).join(" → ")}{" "}
            <button type="button" disabled={busy} onClick={() => setOrders({ ...orders, [tie.key]: picked.slice(0, -1) })}>Undo</button></div>}
        </> : <p>{tie.players.map(p => p.name).join(", ")}</p>}
      </section>;
    })}</div>
    {onAction && <button type="button" style={{ ...button, opacity: ready ? 1 : .55 }} disabled={busy || !ready}
      onClick={() => onAction({ action: "resolve", orders })}>Confirm tie order</button>}
  </section>;
}

function Advancement({ recommended, allowManual, onAction, busy }: {
  recommended: CupTable[]; allowManual: boolean;
} & Controls) {
  const choose = allowManual && !!onAction;
  const [mode, setMode] = useState<"automatic" | "manual" | null>(choose ? null : "automatic");
  const [draft, setDraft] = useState(recommended);
  const [first, setFirst] = useState("");
  const [second, setSecond] = useState("");
  const manual = mode === "manual";
  const tables = manual ? draft : recommended;
  const assigned = tables.flatMap(table => table.rows.map(row => ({ row, label: table.label })));
  const left = assigned.find(item => item.row.participantId === first);
  const right = assigned.find(item => item.row.participantId === second);
  const moved = new Map<string, string>();
  for (const { row, label } of assigned) {
    const original = recommended.find(pool => pool.rows.some(r => row.participantId === r.participantId));
    if (original && label !== original.label) moved.set(row.participantId, original.label);
  }

  function swap() {
    if (!left || !right || left.label === right.label) return;
    setDraft(draft.map(table => ({ ...table, rows: table.rows.map(row =>
      row.participantId === first ? right.row : row.participantId === second ? left.row : row
    ) })));
    setFirst("");
    setSecond("");
  }

  const select = { display: "block", width: "100%", minWidth: 0, padding: ".65rem", marginTop: ".3rem", borderRadius: 8, border: "1px solid #94a3b8", background: "white", color: "#0f172a" };
  return <>
    {choose && <section style={box}>
      <h3 style={{ margin: "0 0 .65rem" }}>How should players advance?</h3>
      <div style={grid}>{(["automatic", "manual"] as const).map(option => (
        <button type="button" key={option} disabled={busy} aria-pressed={mode === option}
          aria-label={option === "automatic" ? "Advance automatically" : "Advance manually"}
          style={{ ...box, textAlign: "left", cursor: "pointer", color: "#0f172a", fontSize: "1rem",
            background: mode === option ? "#f0fdfa" : "white", border: mode === option ? "2px solid #0f766e" : "2px solid #cbd5e1" }}
          onClick={() => setMode(option)}>
          <strong style={{ display: "block", marginBottom: ".25rem" }}>{option === "automatic" ? "Advance automatically" : "Advance manually"}</strong>
          <span style={{ fontSize: ".9rem", color: "#475569" }}>{option === "automatic"
            ? "Use the recommended pools based on results." : "Start with the PCS recommendations and swap players before confirming."}</span>
        </button>
      ))}</div>
      {manual && <fieldset disabled={busy} style={{ border: 0, margin: "1rem 0 0", padding: 0, minWidth: 0 }}>
        <div style={grid}>
          <label>First player<select value={first} style={select} onChange={event => { setFirst(event.target.value); setSecond(""); }}>
            <option value="">Choose a player</option>
            {assigned.map(({ row, label }) => <option key={row.participantId} value={row.participantId}>{row.name} · {label}</option>)}
          </select></label>
          <label>Swap with<select value={second} style={select} disabled={!first} onChange={event => setSecond(event.target.value)}>
            <option value="">Choose from another pool</option>
            {assigned.filter(item => item.label !== left?.label).map(({ row, label }) => <option key={row.participantId} value={row.participantId}>{row.name} · {label}</option>)}
          </select></label>
        </div>
        <button type="button" style={{ ...button, opacity: second ? 1 : .5 }} disabled={!second} onClick={swap}>Swap players</button>{" "}
        {moved.size > 0 && <button type="button" style={{ ...button, background: "#e2e8f0", color: "#0f172a" }}
          onClick={() => { setDraft(recommended); setFirst(""); setSecond(""); }}>Restore recommendations</button>}
        <p role="status" style={{ marginBottom: 0 }}>{moved.size ? moved.size + " players moved. Their original recommendations appear below." : "All players are in their recommended pools."}</p>
      </fieldset>}
    </section>}
    <h3 style={{ margin: 0 }}>{manual && moved.size ? "Your final pools" : "PCS recommended pools"}</h3>
    <p style={{ margin: 0 }}>A1 means first in Pool A. These are the opening results. Everyone starts the finals at 0–0.</p>
    <Tables tables={tables} projection moved={moved} />
    {onAction && mode && <div style={box}>
      {manual && first ? "Finish your swap or clear the first player to continue." : "Starting finals locks the opening scores and the pools shown above."}<br />
      <button type="button" style={button} disabled={busy || (manual && !!first)}
        onClick={() => onAction(manual
          ? { action: "manual_finals", pools: draft.map(table => table.rows.map(row => row.participantId)) }
          : { action: "start_finals" })}>{manual ? "Confirm manual pools and start finals" : "Confirm pools and start finals"}</button>
    </div>}
  </>;
}

export default function WorldCupStandings({ view, onAction, busy, allowManual = false }: { view: CupView; allowManual?: boolean } & Controls) {
  const final = view.phase === "final";
  const review = !final && view.stageScored;
  const [choice, setChoice] = useState<CupSetup | null>(null);
  const [title, placement] = view.finalSizes;
  const pendingChange = choice && (choice.championship_size !== title || choice.placement_size !== placement);
  const count = view.poolSize * view.opening.length;
  return <section aria-label="World Cup standings" style={{ display: "grid", gap: ".9rem", minWidth: 0 }}>
    <header style={{ ...box, background: "#f0fdfa", borderColor: "#99d6ce" }}>
      <h2 style={{ margin: 0, color: "#115e59" }}>{view.champion ? "World Cup champion · " + view.champion : final ? "Final pools" : review ? "Pool play complete" : "Pool play"}</h2>
      <p style={{ marginBottom: 0 }}>{final ? "Only championship games decide the winner. Each placement pool has its own range of finishing places." : qualification(view.opening.length, title) + " All remaining players move into placement pools."} {cupTiebreak}</p>
    </header>
    {review && onAction && <details style={box} open={count === 10 || pendingChange || undefined}>
      <summary style={{ cursor: "pointer", fontWeight: 750 }}>{count === 10 ? "Choose a final four or final five" : "Change final pool sizes"}</summary>
      <fieldset style={{ border: 0, padding: 0, margin: ".75rem 0 0", minWidth: 0 }} disabled={busy}>
        <WorldCupSetup count={count} finalsOnly value={choice ?? { pool_size: view.poolSize, championship_size: title, placement_size: placement, draw: "manual" }} onChange={setChoice} />
        {pendingChange && <button type="button" style={button} onClick={() => onAction({ action: "review", championship_size: choice.championship_size, placement_size: choice.placement_size })}>Update proposed pools</button>}
      </fieldset>
    </details>}
    {pendingChange ? <p role="status">Update the proposed pools to review the new qualifiers.</p> : <>
      {view.ties.length > 0 && <TieReview key={view.ties.map(t => t.key).join("|")} ties={view.ties} busy={busy} onAction={onAction} />}
      {view.projected.length > 0 && <Advancement recommended={view.projected} allowManual={allowManual} onAction={onAction} busy={busy} />}
    </>}
    {final && allowManual && view.advancement && <strong>Advancement · {view.advancement === "manual" ? "Manual draw confirmed" : "Automatic draw confirmed"}</strong>}
    {final && <Tables tables={view.finals} />}
    {final && view.stageScored && !view.ties.length && onAction && <div style={box}>
      <strong>{view.finals[0].rows[0].name} leads the championship pool.</strong><br />
      <button type="button" disabled={busy} style={button} onClick={() => onAction()}>Finish World Cup</button>
    </div>}
    {final ? <details style={box}><summary style={{ fontWeight: 800, cursor: "pointer", marginBottom: ".6rem" }}>Opening pool standings</summary><Tables tables={view.opening} /></details>
      : <><h3 style={{ margin: 0 }}>Opening pool standings</h3><Tables tables={view.opening} /></>}
  </section>;
}
