import { cache } from "react";
import type { DirectoryClub, PublicSite, PublicSiteShell } from "./clubSite";

function siteUrl(path: string): string {
  const base = process.env.JUPR_API_BASE_URL || process.env.NEXT_PUBLIC_JUPR_API_BASE_URL;
  if (!base) throw new Error("Public websites are temporarily unavailable.");
  return `${base.replace(/\/$/, "")}${path}`;
}

// Only publication checks that gate an entire page get a recovery GET.
// Keep both attempts and backoff inside the original ten-second budget.
async function readPublication<T>(path: string): Promise<T | null> {
  const url = siteUrl(path);
  let delay = 100 + Math.floor(Math.random() * 150);
  let response: Response | undefined;
  try {
    response = await fetch(url, { cache: "no-store", signal: AbortSignal.timeout(5_000) });
    if (response.ok) return await response.json();
  } catch (error) {
    if (!(error instanceof TypeError || (error instanceof Error && error.name === "TimeoutError"))) throw error;
  }
  if (response && !response.ok) {
    if (response.status === 404) return null;
    const seconds = Number(response.headers.get("Retry-After"));
    if (![408, 502, 503, 504].includes(response.status) ||
        !Number.isFinite(seconds) || seconds < 0 || seconds > 1) {
      throw new Error("Public websites are temporarily unavailable.");
    }
    delay = Math.max(delay, seconds * 1000);
  }
  await new Promise(resolve => setTimeout(resolve, delay));
  return publicSiteFetch<T>(path, 4_000);
}

export async function publicSiteFetch<T>(path: string, timeout = 10_000): Promise<T | null> {
  const response = await fetch(siteUrl(path), {
    cache: "no-store",
    signal: AbortSignal.timeout(timeout),
  });
  if (response.status === 404) return null;
  if (!response.ok)
    throw new Error("Public websites are temporarily unavailable.");
  return response.json();
}
export const getPublicSite = cache((slug: string) =>
  readPublication<PublicSite>(`/public/clubs/${encodeURIComponent(slug)}/site`),
);
// This is a request-local dedupe, not a stale publication/permission cache.
// Full custom page content and inline image bytes are not layout dependencies.
export const getPublicSiteShell = cache(async (slug: string) => {
  const site = await readPublication<PublicSiteShell>(`/public/clubs/${encodeURIComponent(slug)}/site/shell`);
  if (site?.document.logo_url.startsWith("/public/")) {
    const base = process.env.JUPR_API_BASE_URL || process.env.NEXT_PUBLIC_JUPR_API_BASE_URL || "";
    return { ...site, document: { ...site.document, logo_url: `${base.replace(/\/$/, "")}${site.document.logo_url}` } };
  }
  return site;
});
export type Directory = {
  clubs: DirectoryClub[];
  total: number;
  offset: number;
  limit: number;
};
export const getClubDirectory = (q = "", offset = 0) =>
  publicSiteFetch<Directory>(
    `/public/clubs?q=${encodeURIComponent(q)}&offset=${offset}&limit=100`,
  );
