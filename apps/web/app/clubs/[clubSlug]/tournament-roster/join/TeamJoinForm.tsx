"use client";

import { useState, type FormEvent } from "react";
import { requestTeamSpot } from "@/lib/tournamentTeamCompetitionApi";

const input = {
  display: "block", width: "100%", boxSizing: "border-box" as const, marginTop: "0.35rem",
  padding: "0.7rem", borderRadius: "8px", border: "1px solid #94a3b8", font: "inherit"
};

export default function TeamJoinForm({ clubSlug, tournamentId, requestKey }: {
  clubSlug: string; tournamentId: string; requestKey: string;
}) {
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [message, setMessage] = useState("");
  const [website, setWebsite] = useState("");
  const [code, setCode] = useState("");
  const [verify, setVerify] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState("");

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      const response = await requestTeamSpot(clubSlug, {
        tournament_id: tournamentId, team_request_key: requestKey,
        name: name.trim(), email: email.trim(), message: message.trim(), website,
        ...(verify ? { code } : {})
      });
      if (response.error || !response.data?.ok) {
        setError(response.error || "We couldn’t send the request. Please try again.");
      } else if (response.data.status === "verify") {
        setVerify(true);
      } else if (response.data.status === "preview") {
        setResult("Test mode. No email was sent to the player or captain.");
      } else if (response.data.status === "sent" || response.data.status === "already_sent") {
        setResult(response.data.status === "sent"
          ? "Request sent to the captain. Watch your email for a reply or invitation. Your spot isn’t reserved yet."
          : "You’ve already sent this team a request today. Check your email for a reply or invitation.");
      } else {
        setError("We couldn’t confirm delivery. Please contact the organizer.");
      }
    } finally {
      setBusy(false);
    }
  }

  if (result) return <p role="status" style={{ padding: "1rem", background: "#e8f5ef", borderRadius: "10px" }}>{result}</p>;
  return (
    <form onSubmit={submit} method="post" style={{ display: "grid", gap: "1rem", padding: "1.25rem",
      background: "white", border: "1px solid #dbe4eb", borderRadius: "14px", lineHeight: 1.5 }}>
      {verify ? (
        <>
          <p role="status" style={{ margin: 0 }}>We sent a code to <strong>{email}</strong>. It expires in 10 minutes.</p>
          <label>Email verification code
            <input required inputMode="numeric" autoComplete="one-time-code" pattern="[0-9]{8}" maxLength={8}
              placeholder="8 digits" value={code} onChange={e => setCode(e.target.value)} style={input} />
          </label>
          <p style={{ margin: 0 }}>Send your name, email and {message.trim() ? "message" : "request"} privately to the captain.</p>
          <button type="button" disabled={busy} onClick={() => { setCode(""); setVerify(false); setError(""); }}
            style={{ background: "none", border: 0, color: "#174f43", textDecoration: "underline", font: "inherit", cursor: "pointer" }}>
            Edit details or request another code
          </button>
        </>
      ) : (
        <>
          <p style={{ margin: 0 }}>PCS will verify your email first. Only the captain will receive your contact details and message. A request doesn’t register you or reserve the spot.</p>
          <label>Full name<input required maxLength={120} autoComplete="name" value={name} onChange={e => setName(e.target.value)} style={input} /></label>
          <label>Email<input required type="email" maxLength={254} autoComplete="email" value={email} onChange={e => setEmail(e.target.value)} style={input} /></label>
          <label>Message to the captain (optional)
            <textarea rows={3} maxLength={500} value={message} onChange={e => setMessage(e.target.value)} style={input} />
          </label>
          <label hidden>Website<input autoComplete="off" tabIndex={-1} value={website} onChange={e => setWebsite(e.target.value)} /></label>
        </>
      )}
      {error && <p role="alert" style={{ color: "#991b1b", margin: 0 }}>{error}</p>}
      <button type="submit" disabled={busy} style={{ padding: "0.85rem", border: 0, fontSize: "1rem", borderRadius: "10px",
        color: "white", background: "#174f43", fontWeight: 700, cursor: busy ? "wait" : "pointer" }}>
        {busy ? "Sending…" : verify ? "Send request to captain" : "Email me a code"}
      </button>
    </form>
  );
}
