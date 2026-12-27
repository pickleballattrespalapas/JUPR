import { expect, test } from "@playwright/test";
import { bootstrapStagingContext, clubSlug, expectedApiOrigin } from "./support/staging";

const url = `/clubs/${clubSlug}/leaderboards`;

test.beforeEach(async ({ context }) => {
  await bootstrapStagingContext(context);
});

test("the active default, podium and highlighted standing follow the selected population", async ({ page }) => {
  await page.goto(url, { waitUntil: "domcontentloaded" });
  await expect(page.getByTestId("leaderboard-status-active")).toHaveAttribute("aria-current", "page");
  await expect(page.getByTestId("leaderboard-scope-overall")).toHaveAttribute("aria-current", "page");
  const rows = page.getByTestId("leaderboard-row");
  for (let index = 0; index < await rows.count(); index += 1) {
    await expect(rows.nth(index)).toHaveAttribute("data-status", "active");
  }
  // Long-lived staging fixtures may all have aged out of Active.
  if (!(await rows.count())) await expect(page.getByTestId("leaderboard-filter-empty-state")).toBeVisible();
  await page.getByTestId("leaderboard-status-all").click();
  await expect(rows.first()).toBeVisible();
  const leaderboard = await page.request.get(`${expectedApiOrigin}${url}?status=all`);
  expect(leaderboard.ok()).toBeTruthy();
  const payload = await leaderboard.json();
  const podium = page.getByTestId("leaderboard-podium");
  await expect(podium).toBeVisible();
  for (const leader of payload.podium) await expect(podium).toContainText(leader.player_name);
  await expect(page.getByTestId("leaderboard-highlight-card")).toHaveCount(payload.leaderboard_settings.cards.length);
  await expect(page.getByRole("columnheader", { name: "Badges" })).toHaveCount(0);
  await expect(page.getByRole("columnheader", { name: "Qualification" })).toHaveCount(0);

  const snapshotLink = rows.first().getByRole("link", { name: /^Show standing for / });
  await expect(snapshotLink).toHaveAttribute("href", /player=.*#player-snapshot/);
  await snapshotLink.click();
  await expect(page).toHaveURL(/player=/);
  const snapshot = page.getByTestId("leaderboard-player-snapshot");
  await expect(snapshot).toContainText("Rating rank");
  await expect(snapshot).toContainText(payload.leaderboard[0].player_name);
  await expect(rows.first()).toHaveAttribute("data-selected", "true");
  await expect(snapshot.getByRole("link", { name: /Player profile/ })).toHaveAttribute("href", /\/players\//);
  if (payload.leaderboard[0].rating_trend_jupr?.length && await snapshot.getByText("Gain").count()) {
    await expect(snapshot.getByTestId("leaderboard-trend")).toBeVisible();
  }
});

test("search and pagination preserve rank and the league picker is reachable", async ({ page }) => {
  await page.goto(`${url}?status=all&per_page=1`, { waitUntil: "domcontentloaded" });
  const rows = page.getByTestId("leaderboard-row");
  await expect(rows).toHaveCount(1);
  const leader = (await rows.first().locator("strong").first().innerText()).trim();
  await page.getByTestId("leaderboard-pagination").getByRole("link", { name: "Next" }).click();
  await expect(page).toHaveURL(/page=2(?:&|#|$)/);
  await expect(page.getByTestId("leaderboard-podium")).toContainText(leader);
  await page.getByRole("combobox", { name: "Find player" }).fill(leader);
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page).toHaveURL(/q=.*#leaderboard-results$/);
  await expect(page.locator("#leaderboard-results")).toBeInViewport();
  await expect(page.getByTestId("leaderboard-player-snapshot")).toContainText(leader);
  await expect(page.getByTestId("leaderboard-podium")).toHaveCount(0);
  const active = page.getByTestId("leaderboard-scope-league");
  if (await active.count()) {
    await active.click();
    await expect(page).toHaveURL(/league=/);
    await expect(page.getByRole("combobox", { name: "Choose league" })).toBeVisible();
  }
});

test("category ranks match the podium across pages and player summaries", async ({ page }) => {
  test.slow(); // Each category loads two pages and a player summary from staging.
  await page.goto(`${url}?status=all&per_page=1`, { waitUntil: "domcontentloaded" });
  const controls = page.getByRole("navigation", { name: "Sort leaderboard" });
  await expect(controls.getByRole("link").first()).toHaveText("Rating");
  await expect(controls.getByRole("link", { name: "Rating", exact: true })).toHaveCount(1);
  await expect(controls.getByRole("link", { name: "Standings", exact: true })).toHaveCount(0);
  await expect(controls.locator('[aria-current="page"]')).toHaveText("Rating");
  if (await page.locator("#highlights").count()) {
    await expect(page.locator("#highlights ~ #leaderboard-sort")).toBeVisible();
    await page.getByRole("link", { name: /Jump to rankings/ }).click();
    await expect(controls).toBeInViewport();
  }
  const podium = page.getByTestId("leaderboard-podium");
  const row = page.getByTestId("leaderboard-row").first();
  for (const [label, stat] of [["Games", "matches"], ["Win %", "win_pct"], ["Gain", "gain"], ["Wins", "wins"], ["Rating", "rating"]]) {
    const link = controls.getByRole("link", { name: label, exact: true });
    if (!await link.count()) continue;
    await link.click();
    await expect(link).toHaveAttribute("aria-current", "page");
    await expect(podium).toHaveAttribute("data-stat", stat);
    // Rating ranks also include movement arrows and their accessible descriptions.
    const rankText = (place: string) => stat === "rating" ? new RegExp(`^${place}(?!\\d)`) : place;
    await expect(row.locator("td").first()).toHaveText(rankText("#1"));
    const first = (await row.locator("strong").first().innerText()).trim();
    await expect(podium).toContainText(first);
    await page.getByTestId("leaderboard-pagination").getByRole("link", { name: "Next" }).click();
    await expect(page).toHaveURL(/page=2(?:&|#|$)/);
    await expect(podium).toContainText(first);
    const secondPlace = await podium.locator('[data-place="1"] a').count() > 1 ? "#1" : "#2";
    const expectedRank = rankText(secondPlace);
    await expect(row.locator("td").first()).toHaveText(expectedRank);
    await row.getByRole("link", { name: /^Show standing for / }).click();
    const summary = page.getByTestId("leaderboard-player-snapshot");
    await expect(summary.locator("dt").first()).toHaveText(`${label} rank`);
    await expect(summary.locator("dd").first()).toHaveText(expectedRank);
    await summary.getByRole("link", { name: "Clear", exact: true }).click();
    await expect(summary).toHaveCount(0);
  }
  await controls.getByRole("link", { name: "Name", exact: true }).click();
  await expect(podium).toHaveCount(0);
  await expect(page.getByRole("columnheader", { name: "Rank" })).toHaveCount(0);
});

test("leaderboard has explicit filtered-empty and API-error states", async ({ page }) => {
  await page.goto(`${url}?status=all&q=__jupr_no_player_7a9f31__`, { waitUntil: "domcontentloaded" });
  await expect(page.getByTestId("leaderboard-filter-empty-state")).toContainText("No players match");
  // A missing club stops at the site-wide 404 before the leaderboard can render.
  await page.goto(`${url}?season=__jupr_missing_season_7a9f31__`, { waitUntil: "domcontentloaded" });
  await expect(page.locator('#leaderboard-sort [aria-current="page"]')).toHaveText("Rating");
  await expect(page.getByTestId("leaderboard-error-state")).toContainText("Leaderboards are unavailable right now");
  await expect(page.getByTestId("leaderboard-error-state")).toContainText("Please try again shortly");
});
