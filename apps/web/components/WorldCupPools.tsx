"use client";

import Link from "next/link";
import { QRCodeSVG } from "qrcode.react";
import { useEffect, useEffectEvent, useRef, useState, type ReactNode } from "react";
import type { CupView, PoolCard, PoolGame } from "@/lib/worldCup";

const card = { background: "white", border: "1px solid #cbd5e1", borderRadius: 14, padding: "1rem", minWidth: 0, overflowWrap: "anywhere" as const };
const grid = { display: "grid", gap: "1rem", gridTemplateColumns: "repeat(auto-fit,minmax(min(100%,370px),1fr))", alignItems: "start" };
const line = { display: "flex", flexWrap: "wrap" as const, gap: ".55rem", alignItems: "center" };
const button = { padding: ".55rem .8rem", fontSize: ".9rem", fontWeight: 750, cursor: "pointer", background: "#fff", color: "#0f172a", border: "1px solid #cbd5e1", borderRadius: 22, textDecoration: "none" };
const primary = { ...button, color: "white", background: "#0f172a", borderColor: "#0f172a" };
const subtle = { color: "#475569", fontSize: ".9rem", margin: ".35rem 0" };
const field = { background: "white", color: "#0f172a", fontSize: "1rem", border: "1px solid #94a3b8", borderRadius: 8, padding: ".55rem", minWidth: 0 };
const split = { ...line, justifyContent: "space-between" };
const path = encodeURIComponent;
const side = (names: string[]) => names.join(" + ");
const saved = (game: PoolGame) => game.scoreA != null && game.scoreB != null;
const complete = (pool: PoolCard) => pool.games.every(saved);
const managerName = (pool: PoolCard) => pool.players.find(player => player.id === pool.managerId)?.name;

type Access = {
  apiBase: string | null; clubId: string; sessionKey: string; adminToken?: string;
  editToken?: string; shared?: boolean;
};
type Control = Access & {
  disabled?: boolean; reload: () => Promise<boolean>; invalidate?: () => void;
};
type BoardProps = Control & {
  view: CupView; version: string | number; standingsHref: string; active: boolean; canScore: boolean;
};
type Pending = { match_id: string; version: number; score_a: number; score_b: number; idempotency_key: string };

function endpoint(access: Access, poolKey?: string) {
  const { adminToken, apiBase, clubId, sessionKey } = access;
  const root = (apiBase || "").replace(/\/$/, "") + (adminToken ? "/admin" : "") + "/clubs/" + path(clubId);
  return root + (poolKey && !adminToken ? "/shared-play-generators" : "/play-generators") + "/sessions/" +
    path(sessionKey) + (poolKey ? "/pools/" + path(poolKey) : "/sharing");
}

function headers(access: Access) {
  return { "Content-Type": "application/json", ...(access.adminToken ? { Authorization: "Bearer " + access.adminToken } : {}) };
}

// Refresh the visible board, leaving in-progress edits intact.
function usePoolRefresh(when: boolean, reload: () => Promise<boolean>) {
  const refresh = useEffectEvent(() => { if (when && document.visibilityState === "visible") void reload(); });
  useEffect(() => {
    if (!when) return;
    const timer = window.setInterval(refresh, 15000);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [when]);
}

function Delegate({ pool, access }: { pool: PoolCard; access: BoardProps }) {
  const [selected, setSelected] = useState("");
  const [invite, setInvite] = useState<{ id: string; url: string } | null>(null);
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const playerId = selected || pool.managerId || "";
  const manager = managerName(pool);
  const link = invite && invite.id === pool.managerId && playerId === invite.id ? invite.url : "";

  async function assign(action: "pool_assign" | "pool_revoke") {
    if (busy || !access.apiBase) return;
    setBusy(true);
    setMessage("");
    setInvite(null);
    try {
      const response = await fetch(endpoint(access), {
        method: "POST", headers: headers(access),
        body: JSON.stringify({ action, pool_key: pool.key, player_id: playerId, expected_version: access.version,
          ...(access.adminToken ? {} : { edit_token: access.editToken }) })
      });
      if (!response.ok) {
        await access.reload();
        throw new Error(response.status === 409 ? "The event changed. Check the manager and try again." : "Couldn’t update pool access. Refresh and try again.");
      }
      const data = await response.json();
      if (action === "pool_assign" && data.pool_token) {
        const url = window.location.origin + "/clubs/" + path(data.club_slug) + "/round-robin-generator/shared/" +
          path(access.sessionKey) + "/pools/" + path(pool.key) + "#manage=" + path(data.pool_token);
        setInvite({ id: playerId, url });
      } else {
        setSelected("");
        setMessage("The previous link is disabled.");
      }
      if (!await access.reload()) setMessage("Refresh pools to verify the change.");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Check your connection and retry.");
    } finally { setBusy(false); }
  }

  async function copy() {
    try { await navigator.clipboard.writeText(link); setMessage("Private pool link copied."); }
    catch { setMessage("Select and copy the link below."); }
  }
  async function send() {
    if (!navigator.share) return copy();
    try {
      await navigator.share({ title: pool.label + " manager", text: "Please call the matchups and enter the scores for " + pool.label + ". Keep this link private.", url: link });
    } catch (error) { if (!(error instanceof Error && error.name === "AbortError")) await copy(); }
  }

  return <details style={{ padding: ".65rem 0", borderTop: "1px solid #e2e8f0", marginTop: ".8rem" }}>
    <summary style={{ cursor: "pointer", fontWeight: 750, color: "#1d4ed8" }}>{manager ? "Manager · " + manager : "Assign pool manager"}</summary>
    <p style={subtle}>Choose a player to call matchups and enter scores for {pool.label} only. You can still score every game.</p>
    <fieldset disabled={busy || access.disabled} style={{ padding: 0, margin: 0, minWidth: 0, border: 0 }}>
      <select aria-label={pool.label + " manager"} style={{ ...field, width: "100%" }} value={playerId}
        onChange={event => { setSelected(event.target.value); setMessage(""); }}>
        <option value="">Select a player</option>
        {pool.players.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}
      </select>
      {manager && playerId !== pool.managerId && <p style={{ ...subtle, color: "#92400e" }}>Reassigning disables the link for {manager}.</p>}
      <div style={{ ...line, marginTop: ".65rem" }}>
        <button type="button" style={{ ...primary, opacity: playerId ? 1 : .5 }} disabled={!playerId} onClick={() => void assign("pool_assign")}>
          {busy ? "Updating…" : !manager ? "Create private link" : playerId === pool.managerId ? "Show private link" : "Reassign manager"}
        </button>
        {manager && <button type="button" style={button} onClick={() => void assign("pool_revoke")}>Revoke link</button>}
      </div>
    </fieldset>
    {link && <div style={{ background: "#f8fafc", borderRadius: 10, marginTop: ".8rem", padding: ".8rem" }}>
      <strong>Share privately with {manager}</strong>
      <p style={subtle}>Anyone with this link can score this pool until the stage ends or you revoke it.</p>
      <div style={line}>
        {typeof navigator !== "undefined" && typeof navigator.share === "function" &&
          <button type="button" style={primary} onClick={() => void send()}>Share link</button>}
        <button type="button" style={button} onClick={() => void copy()}>Copy link</button>
      </div>
      <input readOnly aria-label={"Private link for " + pool.label} style={{ ...field, width: "100%", marginTop: ".6rem", boxSizing: "border-box" }} value={link} onFocus={e => e.target.select()} />
      <details style={{ marginTop: ".65rem" }}><summary style={{ cursor: "pointer", fontWeight: 700 }}>Show private QR code</summary>
        <QRCodeSVG value={link} size={218} marginSize={4} role="img" aria-label={pool.label + " private manager QR code"} />
      </details>
    </div>}
    {message && <p role="status" style={subtle}>{message}</p>}
  </details>;
}

function Announce({ pool, games }: { pool: PoolCard; games: PoolGame[] }) {
  const [note, setNote] = useState("");
  const call = pool.label + ", round " + games[0].round + ". " + games.map(game =>
    "Court " + game.court + ". " + game.sideA.join(" and ") + " versus " + game.sideB.join(" and ") + "."
      + (game.byes?.length ? " " + game.byes.join(" and ") + (game.byes.length === 1 ? " sits out." : " sit out.") : "")
  ).join(" ");
  function speak() {
    if (!window.speechSynthesis || !window.SpeechSynthesisUtterance) { setNote(call); return; }
    window.speechSynthesis.cancel();
    const voice = new SpeechSynthesisUtterance(call);
    voice.rate = .92;
    voice.onerror = () => setNote(call);
    window.speechSynthesis.speak(voice);
    setNote(call);
  }
  async function copy() {
    try { await navigator.clipboard.writeText(call); setNote("Matchups copied."); }
    catch { setNote(call); }
  }
  return <>
    <div style={line}>
      <button type="button" style={button} onClick={speak}>Announce matchups</button>
      <button type="button" style={button} onClick={() => void copy()}>Copy matchups</button>
    </div>
    {note && <p role="status" style={subtle}>{note}</p>}
  </>;
}

function GameEditor({ game, pool, access, onCancel }: { game: PoolGame; pool: PoolCard; access: Control; onCancel?: () => void }) {
  const [values, setValues] = useState([String(game.scoreA ?? ""), String(game.scoreB ?? "")]);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState("");
  const pending = useRef<Pending | null>(null);
  const [uncertain, setUncertain] = useState(false);
  async function save() {
    if (!access.apiBase || saving || access.disabled) return;
    if (values.some(v => !/^\d{1,2}$/.test(v)) || Number(values[0]) === Number(values[1])) {
      setMessage("Enter two different scores from 0 to 99."); return;
    }
    const request = pending.current ?? { match_id: game.id, version: game.version, score_a: Number(values[0]), score_b: Number(values[1]),
      idempotency_key: "pool-" + (crypto.randomUUID?.() || Date.now() + "-" + Math.random().toString(16).slice(2)) };
    pending.current = request;
    setSaving(true);
    setMessage("");
    try {
      const response = await fetch(endpoint(access, pool.key) + "/scores", {
        method: "PATCH", headers: headers(access),
        body: JSON.stringify({ ...request, ...(access.adminToken ? {} : { edit_token: access.editToken }) })
      });
      if (response.status >= 500) throw new Error();
      if (!response.ok) {
        pending.current = null;
        setUncertain(false);
        if (response.status === 403) access.invalidate?.();
        if (response.status === 409 || response.status === 403) await access.reload();
        setMessage(response.status === 409 ? "This game changed. Review the saved score before editing." :
          response.status === 403 ? "Scoring access ended. Check with the organizer." :
          response.status === 429 ? "Please wait a moment and retry." : "Check both scores and the game order.");
        return;
      }
      if (!await access.reload()) throw new Error();
      onCancel?.();
    } catch {
      setUncertain(true);
      setMessage("Couldn’t confirm the score. Retry to check the same save.");
    } finally { setSaving(false); }
  }

  return <form onSubmit={e => { e.preventDefault(); void save(); }} style={{ marginTop: ".55rem" }}>
    <div style={split}><strong>Round {game.round} · Court {game.court}</strong>{onCancel && !uncertain && <button style={button} type="button" disabled={saving} onClick={onCancel}>Cancel</button>}</div>
    {game.byes?.length ? <div style={subtle}>Sitting out · {game.byes.join(" and ")}</div> : null}
    {[game.sideA, game.sideB].map((team, i) => <label key={i} style={{ ...split, flexWrap: "nowrap", marginTop: ".45rem", fontWeight: 650 }}>
      <span>{side(team)}</span>
      <input aria-label={"Round " + game.round + " Court " + game.court + " side " + (i ? "B" : "A") + " score"}
        type="text" inputMode="numeric" maxLength={2} autoComplete="off" value={values[i]} disabled={saving || uncertain}
        style={{ ...field, width: "3rem", fontWeight: 750, textAlign: "center", flexShrink: 0 }}
        onChange={event => setValues(values.map((v, index) => index === i ? event.target.value : v))} />
    </label>)}
    <button type="submit" style={{ ...primary, width: "100%", marginTop: ".6rem", background: "#0f766e", borderColor: "#0f766e" }}
      disabled={access.disabled || saving}>{saving ? "Saving…" : uncertain ? "Retry save" : onCancel ? "Save correction" : "Save score"}</button>
    {message && <p role="alert" style={{ ...subtle, color: "#92400e" }}>{message}</p>}
  </form>;
}

function MatchLine({ game, children }: { game: PoolGame; children?: ReactNode }) {
  return <div style={{ ...split, borderTop: "1px solid #e2e8f0", padding: ".55rem 0", fontSize: ".91rem" }}>
    <div style={{ flex: "1 1 11rem", minWidth: 0 }}>
      <small style={{ display: "block", color: "#475569", fontWeight: 650 }}>Round {game.round} · Court {game.court}</small>
      {side(game.sideA)} <span style={{ color: "#64748b" }}>vs.</span> {side(game.sideB)}
      {game.byes?.length ? <small style={{ display: "block" }}>Sitting out · {game.byes.join(" and ")}</small> : null}
    </div>
    {saved(game) && <strong style={{ whiteSpace: "nowrap", fontVariantNumeric: "tabular-nums" }}>{game.scoreA}–{game.scoreB}</strong>}
    {children}
  </div>;
}

function PoolPanel({ pool, access, delegation }: { pool: PoolCard; access?: Control; delegation?: ReactNode }) {
  const [editing, setEditing] = useState("");
  const played = pool.games.filter(saved);
  const round = pool.games.find(g => !saved(g))?.round;
  const current = pool.games.filter(g => g.round === round && !saved(g));
  const later = pool.games.filter(g => round && g.round > round);
  const courts = [...new Set(pool.games.map(g => g.court))];
  return <section aria-label={pool.label} style={{ ...card, borderTop: "4px solid " + (round ? "#2563eb" : "#0f766e") }}>
    <div style={split}>
      <h3 style={{ margin: 0, fontSize: "1.22rem" }}>{pool.label}</h3>
      <strong style={{ fontSize: ".87rem", color: round ? "#1d4ed8" : "#0f766e" }}>
        {round ? played.length + " of " + pool.games.length + " scored" : "Pool complete"}
      </strong>
    </div>
    <p style={subtle}>{courts.length > 1 ? "Courts " : "Court "}{courts.join(" & ")} · {pool.players.length} players</p>
    <progress aria-label={pool.label + " games scored"} max={pool.games.length} value={played.length} style={{ width: "100%", height: 8, accentColor: "#0f766e" }} />
    {delegation}
    {round && <div style={{ background: "#f0fdfa", border: "1px solid #99d6ce", borderRadius: 12, margin: ".5rem 0 .85rem", padding: ".7rem" }}>
      {access && <Announce key={current.map(g => g.id).join()} pool={pool} games={current} />}
      {current.map(game => access ? <GameEditor key={game.id + "-" + game.version} game={game} pool={pool} access={access} />
        : <MatchLine key={game.id} game={game} />)}
    </div>}
    {later.length > 0 && <details open={pool.players.length === 4}>
      <summary style={{ fontWeight: 700, cursor: "pointer", marginBottom: ".4rem" }}>Upcoming games ({later.length})</summary>
      {later.map(game => <MatchLine key={game.id} game={game} />)}
    </details>}
    {played.length > 0 && <details open={!round} style={{ marginTop: ".75rem" }}>
      <summary style={{ fontWeight: 700, cursor: "pointer", marginBottom: ".4rem" }}>Saved scores ({played.length})</summary>
      {played.map(game => access && editing === game.id ?
        <GameEditor key={game.id + "-" + game.version} game={game} pool={pool} access={access} onCancel={() => setEditing("")} />
        : <MatchLine key={game.id} game={game}>{access && <button style={button} type="button" onClick={() => setEditing(game.id)}>Edit</button>}</MatchLine>)}
    </details>}
  </section>;
}

export function PoolResults({ pools }: { pools: PoolCard[] }) {
  return <div style={grid}>{pools.map(pool => <PoolPanel key={pool.key} pool={pool} />)}</div>;
}

export function WorldCupPools(props: BoardProps) {
  const { view, active, shared, canScore, disabled, standingsHref, reload } = props;
  const [error, setError] = useState(false);
  const final = view.phase === "final";
  const finished = view.pools.filter(complete).length;
  async function sync() {
    const ok = await reload();
    setError(!ok);
    return ok;
  }
  usePoolRefresh(active && !disabled && (view.pools.some(pool => pool.managerId) || !canScore || !!shared), sync);
  const access = { ...props, reload: sync };
  return <section aria-label="World Cup pools" style={{ display: "grid", gap: "1rem", minWidth: 0 }}>
    <div style={card}>
      <div style={split}>
        <h2 style={{ margin: 0 }}>{final ? "Final pools" : "Pool play"}</h2>
        <div style={line}>
          {active && <button type="button" style={button} disabled={disabled} onClick={() => void sync()}>Refresh pools</button>}
          <Link href={standingsHref} style={view.stageScored ? primary : button}>
            {active && canScore && view.stageScored ? final ? "Review World Cup results" : "Review final pools" : "Standings"}
          </Link>
        </div>
      </div>
      <p style={subtle}>{finished} of {view.pools.length} pools complete. {active && !view.stageScored ?
        "Each pool plays at its own pace." + (canScore && !shared ? " Score here or assign a player in each pool to manage it." : "") :
        active && canScore ? "All scores are in. Review the standings to continue." : "View standings for the results."}</p>
      {error && <p role="alert">Couldn’t refresh the pools. Check your connection and refresh again.</p>}
    </div>
    <div style={grid}>{view.pools.map(pool => <PoolPanel key={pool.key} pool={pool} access={canScore ? access : undefined}
      delegation={active && canScore && !shared ? <Delegate pool={pool} access={access} /> : null} />)}</div>
    {view.openingSchedule && <details style={card}>
      <summary style={{ cursor: "pointer", fontWeight: 750, marginBottom: ".75rem" }}>Opening pool games</summary>
      <PoolResults pools={view.openingSchedule} />
    </details>}
  </section>;
}

export function ManagedPool({ apiBase, clubId, sessionKey, poolKey }: Access & { poolKey: string }) {
  const [data, setData] = useState<{ pool: PoolCard; title: string; editToken: string } | null>(null);
  const [message, setMessage] = useState("Opening your pool…");
  const token = useRef("");
  const generation = useRef(0);
  const storageKey = "pcs:pool:" + JSON.stringify([clubId, sessionKey, poolKey]);
  const base = endpoint({ apiBase, clubId, sessionKey }, poolKey);

  function invalidate() {
    generation.current++;
    token.current = "";
    try { sessionStorage.removeItem(storageKey); } catch { /* storage is optional */ }
    setData(null);
    setMessage("This pool link is no longer active. Ask the organizer for a new link.");
  }
  async function load() {
    if (!token.current || !apiBase) { invalidate(); return false; }
    const request = ++generation.current;
    try {
      const response = await fetch(base, { cache: "no-store", headers: { Authorization: "Bearer " + token.current } });
      if (request !== generation.current) return false;
      if ([401, 403, 404].includes(response.status)) { invalidate(); return false; }
      if (!response.ok) throw new Error();
      const next = await response.json();
      if (request !== generation.current) return false;
      setData({ pool: next.pool, title: next.title, editToken: token.current });
      setMessage("");
      return true;
    } catch {
      if (request === generation.current) setMessage("Couldn’t refresh the pool. Check your connection and try again.");
      return false;
    }
  }
  const open = useEffectEvent(() => { void load(); });
  const cancelLoad = useEffectEvent(() => { generation.current++; });
  useEffect(() => {
    const incoming = new URLSearchParams(window.location.hash.slice(1)).get("manage");
    if (incoming) token.current = incoming;
    try {
      if (incoming) sessionStorage.setItem(storageKey, incoming);
      else token.current = sessionStorage.getItem(storageKey) || "";
      if (incoming) window.history.replaceState(window.history.state, "", window.location.pathname + window.location.search);
    } catch { /* Keep the in-memory credential if tab storage is blocked. */ }
    const timer = window.setTimeout(open, 0);
    return () => { window.clearTimeout(timer); cancelLoad(); };
  }, [storageKey, base]);
  usePoolRefresh(!!data, load);
  if (!data) return <div style={card}><p role="status">{message}</p>
    {message.includes("refresh") && <button type="button" style={button} onClick={() => void load()}>Retry</button>}</div>;
  return <div style={{ display: "grid", gap: ".7rem", maxWidth: 560, margin: "0 auto" }}>
    <header>
      <h1 style={{ margin: 0, fontSize: "1.4rem", overflowWrap: "anywhere" }}>{data.title}</h1>
      <div style={split}>
        <p style={subtle}>Pool manager · {managerName(data.pool)}</p>
        <button type="button" style={button} onClick={() => void load()}>Refresh</button>
      </div>
      <p style={subtle}>{complete(data.pool) ? "All scores are in. The organizer will handle the results." :
        "Call the matchups and save each score here. The organizer sees your results automatically."}</p>
      {message && <p role="alert">{message}</p>}
    </header>
    <PoolPanel pool={data.pool} access={{ apiBase, clubId, sessionKey, shared: true, editToken: data.editToken, reload: load, invalidate }} />
  </div>;
}
