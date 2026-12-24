"use client";

import { useState } from "react";
import styles from "./profile.module.css";

export type CardMetric = { label: string; value: string };
export type PlayerCard = {
  name: string;
  club: string;
  path: string;
  doubles: CardMetric[];
  singles: CardMetric[];
  honors: string;
  form: string[];
};

// Use only the visible, public display values. No profile lookup, image
// service or upload is involved when a visitor saves a copy of the card.
function saveImage(card: PlayerCard) {
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) throw Error();
  const rows = [
    card.doubles.length && { label: "Doubles", text: card.doubles.map(m => `${m.label}  ${m.value}`).join("     ") },
    card.singles.length && { label: "Singles", text: card.singles.map(m => `${m.label}  ${m.value}`).join("     ") },
    card.honors && { label: "Achievements", text: card.honors },
    card.form.length && { label: "Recent games • newest first", text: card.form.join("    ") },
  ].filter((row): row is { label: string; text: string } => !!row);
  canvas.width = 1080;
  canvas.height = 338 + rows.length * 136;
  const text = (value: string, y: number, size: number, weight: number, color: string) => {
    ctx.font = `${weight} ${size}px Arial, sans-serif`;
    ctx.fillStyle = color;
    ctx.fillText(value, 60, y, 960);
  };
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#1d4ed8";
  ctx.fillRect(0, 0, canvas.width, 12);
  text("PICKLEBALL CLUB SANDWICH", 80, 26, 700, "#1d4ed8");
  text(card.name, 164, 62, 700, "#0f172a");
  text(card.club, 214, 31, 400, "#475569");
  rows.forEach(({ label, text: value }, index) => {
    const y = 260 + index * 136;
    ctx.fillStyle = "#cbd5e1";
    ctx.fillRect(60, y, 960, 2);
    text(label, y + 46, 28, 500, "#475569");
    text(value, y + 99, 40, 700, "#0f172a");
  });
  text(`Saved ${new Date().toLocaleDateString("en-US", { dateStyle: "medium" })}`, canvas.height - 40, 24, 400, "#475569");
  const link = document.createElement("a");
  link.download = "PCS-player-card.png";
  link.href = canvas.toDataURL("image/png");
  link.click();
}

export default function PlayerCardActions({ card }: { card: PlayerCard }) {
  const [message, setMessage] = useState("");
  const [fallback, setFallback] = useState("");

  async function share() {
    const url = new URL(card.path, window.location.origin).href;
    setMessage("");
    setFallback("");
    if (navigator.share) {
      try {
        await navigator.share({ title: `${card.name} · ${card.club}`, url });
        return;
      } catch (error) {
        if (error instanceof Error && error.name === "AbortError") return;
      }
    }
    try {
      await navigator.clipboard.writeText(url);
      setMessage("Player card link copied.");
    } catch {
      setFallback(url);
      setMessage("Select and copy the player card link.");
    }
  }

  return (
    <div className={styles.share}>
      <button type="button" onClick={share}>Share player card</button>
      <button type="button" onClick={() => {
        setMessage("");
        setFallback("");
        try { saveImage(card); } catch { setMessage("Image unavailable. You can still share the link."); }
      }}>Save as image</button>
      <span role="status">{message}</span>
      {fallback && <input aria-label="Player card link" value={fallback} readOnly onFocus={e => e.target.select()} />}
    </div>
  );
}
