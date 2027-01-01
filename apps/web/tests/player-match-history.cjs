const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const ts = require("typescript");

function compile(file, imports) {
  const code = ts.transpileModule(fs.readFileSync(path.resolve(__dirname, "..", file), "utf8"), {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true }
  }).outputText;
  const module = { exports: {} };
  new Function("require", "module", "exports", code)(name => imports[name] ?? (require('./helpers/public-controls-module.cjs')(name) || require(name)), module, module.exports);
  return module.exports;
}

let requested, history, matches, shared;
let settings = {}, memberships = [{ league_name: "Summer League" }];
const leagueReads = [];
let leagueResult = {
  league: { min_games: 6 },
  player_summary: { player_id: "159", rating_jupr: 3.812, rating_delta_jupr: 0.124, games: 5, wins: 3, losses: 2 },
  award_progress: { rain_game_credits: { 159: 1 }, races: [{ eligible_count: 7, entries: [
    { player_id: 159, category_label: "Most wins", category_key: "most_wins", rank: 2, is_co_winner: true },
    { player_id: 200, category_label: "Different award", rank: 1 },
  ] }] },
};
const actions = compile("app/clubs/[clubSlug]/players/[playerId]/PlayerCardActions.tsx", { "./profile.module.css": {} });
let awards = { trophies: [], badge_award_count: 0 };
const clubLink = { __esModule: true, default: ({ prefetch, ...props }) => React.createElement("a", props) };
const medalCard = compile("components/MedalCard.tsx", { "./PublicClubLink": clubLink, "./ClubChampionshipHighlights.module.css": {} });
const leagueNav = compile("components/PublicLeagueNav.tsx", { "@/components/PublicClubLink": clubLink, "./PublicLeagueNav.module.css": {} });
const page = compile("app/clubs/[clubSlug]/players/[playerId]/page.tsx", {
  "./PlayerCardActions": { __esModule: true, default: props => { shared = props.card; return React.createElement(actions.default, props); } },
  "./profile.module.css": {},
  "@/lib/clubSiteServer": { getPublicSiteShell: async () => ({ document: settings }) },
  "@/lib/clubSite": compile("lib/clubSite.ts", {}),
  "@/components/ClubDisplay": { Display: ({ children }) => children },
  "@/components/PublicClubLink": clubLink,
  "@/components/MedalCard": medalCard,
  "@/components/PublicLeagueNav": leagueNav,
  "@/components/ClubChampionshipHighlights.module.css": {},
  "@/lib/badgeApi": { publicBadgeRarityLabel: value => value },
  "@/lib/publicMatchLabels": { publicSocialEventTypeLabel: value => value },
  "@/lib/api": { getClubLeagueResults: async (...args) => {
    leagueReads.push(args);
    return { error: null, data: leagueResult };
  }, getClubPlayerProfile: async (club, player, filters) => {
    requested = filters;
    return { error: null, data: {
      player: { id: 159, name: "Confidential Name", rating_jupr: 3.775, is_active: false, wins: 24, losses: 17 },
      identity: { display_name: "Returning Player" },
      verified_updates: { status: "available", can_request: true },
      league_ratings: memberships, rating_summary: { starting_rating_jupr: 3.0, highest_rating_jupr: 4.0, lowest_rating_jupr: 2.9 }, rating_history: [], rating_breakdowns: [], awards, social: {},
      recent_matches: matches.slice(0, 12), match_history: matches, history
    }};
  }}
}).default;

function fixture(total, offset, count) {
  history = { total_matches: total, filtered_matches: total, recent_limit: 12, history_limit: 50, history_offset: offset, has_more: offset + count < total, leagues: ["Fall 2025", "Summer 2026"] };
  matches = Array.from({ length: count }, (_, i) => ({ id: total - offset - i, league: "Fall 2025", date: "2026-02-04", team_1: [{ id: 159, name: "Returning Player" }], team_2: [], score_t1: 11, score_t2: 8 }));
}
async function render(search = {}) {
  return renderToStaticMarkup(await page({ params: { clubSlug: "tres-palapas", playerId: "159" }, searchParams: { section: "matches", history: "all", ...search } }));
}
function link(html, testId) {
  const tag = html.match(new RegExp(`<a[^>]*data-testid="${testId}"[^>]*>`));
  return tag ? new URL(tag[0].match(/href="([^"]+)"/)[1].replaceAll("&amp;", "&"), "https://test.invalid") : null;
}

(async () => {
  fixture(1, 0, 1);
  matches[0].team_results = { tournament_id: "winter cup", draw_id: "team-5" };
  matches[0].league = "Tournament · Winter Cup · Mixed 5.0";
  for (const view of ["all", "recent"]) {
    const row = await render({ history: view });
    assert.ok(row.includes('href="/clubs/tres-palapas/tournament-team-results/winter%20cup/team-5"'));
    assert.ok(row.includes("Tournament · Winter Cup · Mixed 5.0"));
  }
  settings = {page_visibility: {tournaments: "private"}};
  assert.doesNotMatch(await render(), /tournament-team-results/);
  settings = {};
  fixture(41, 0, 41);
  let html = await render();
  assert.match(html, /Full history \(41\)/);
  assert.equal((html.match(/data-testid="player-match-row"/g) || []).length, 41);
  assert.match(html, /Matches 1–41 of 41/);
  assert.equal(link(html, "player-history-older"), null);

  fixture(105, 0, 50);
  html = await render({ league: "Fall 2025" });
  assert.deepEqual(requested, { recent: 12, history: 50, offset: 0, league: "Fall 2025", trophyDetails: false });
  let older = link(html, "player-history-older");
  assert.equal(older.searchParams.get("page"), "2");
  assert.equal(older.searchParams.get("league"), "Fall 2025");
  assert.equal(older.searchParams.get("history"), "all");
  assert.match(html, /Summer 2026/, "League choices survive when that league is not on this page");

  fixture(105, 50, 50);
  html = await render(Object.fromEntries(older.searchParams));
  assert.equal(requested.offset, 50);
  assert.match(html, /Matches 51–100 of 105/);
  assert.equal(link(html, "player-history-newer").searchParams.get("page"), null);
  older = link(html, "player-history-older");
  assert.equal(older.searchParams.get("page"), "3");

  fixture(105, 100, 5);
  html = await render(Object.fromEntries(older.searchParams));
  assert.equal(requested.offset, 100);
  assert.match(html, /Matches 101–105 of 105/);
  assert.equal(link(html, "player-history-older"), null);
  assert.equal(link(html, "player-history-newer").searchParams.get("page"), "2");
  assert.equal(link(html, "player-history-recent").searchParams.get("page"), null);

  await render({ history: "recent", page: "3" });
  assert.equal(requested.offset, 0);
  for (const invalid of ["-1", "1.5", "garbage", "Infinity", "9007199254740991"]) {
    await render({ page: invalid });
    assert.equal(requested.offset, 0);
  }
  fixture(0, 0, 0);
  html = await render();
  assert.match(html, /No matches match this view/);
  assert.doesNotMatch(html, /player-history-pagination/);

  const trophy = (badge_id, placement, context_type, title, extra = {}) => ({ badge_id, placement, context_type, title, ...extra });
  const qualifying = [
    trophy("tournament_champion", 1, "tournament", "Tournament gold"),
    trophy("tournament_runner_up", 2, "tournament_award", "Tournament silver"),
    trophy("tournament_third_place", 3, "tournament_podium", "Tournament bronze"),
    trophy("league_champion", 1, "league_end", "League champion", { context_label: "Summer League" }),
    trophy("top_performer_most_wins", 2, "league", "League award silver"),
    trophy("award-uuid", 1, "interclub", "Interclub champion", { award_key: "division_champion" }),
  ];
  qualifying.push(trophy("tournament_runner_up", 2, "tournament", "Tournament Runner-Up", {
    context_label: "Baja Classic 2026", recipient: "Returning Player / Partner Alias", division: "Mixed Doubles · Open",
    earned_at: "2026-11-23T02:00:00Z", results_href: "/clubs/tres-palapas/tournament-results?tournament_id=cup&view=past&tab=completed&draw=silver",
  }));
  const excluded = [
    trophy("mountain_climber", 27, "league", "Excluded climb 27"),
    trophy("mountain_climber", 1, "league", "Excluded climb 1"),
    trophy("top_performer_most_wins", 66, "league", "Excluded wins 66"),
    trophy("award-uuid", 1, "interclub", "Excluded participant", { award_key: "participation" }),
    trophy("unknown", 1, "league", "Excluded unknown badge"),
    trophy("tournament_champion", 1, "weekly", "Excluded weekly award"),
    ...[0, -1, 4, null, undefined, "2", true, 2.5, NaN, Infinity].map((rank, index) => trophy("podium", rank, "league", `Excluded malformed ${index}`)),
  ];
  awards = { trophies: [...qualifying, ...excluded], trophy_count: 99, badge_award_count: 40, prestige_total: 900, badges: [{ badge_id: "old", name: "Old participation badge" }] };
  html = await render({ section: "trophies" });
  assert.equal((html.match(/data-testid="player-trophy"/g) || []).length, qualifying.length);
  assert.match(html, /Major honors<\/strong><div[^>]*>7<\/div>/, "Summary counts only visible qualifying honors, even with an old API count");
  assert.equal(requested.trophyDetails, true);
  for (const award of qualifying.filter(row => !row.recipient)) assert.ok(html.includes(award.title));
  const silver = html.match(/<article[^>]*data-placement="2"[^>]*><span[^>]*>🥈<\/span><div[^>]*><span[^>]*>Baja Classic 2026[\s\S]+?<\/article>/)?.[0];
  assert.ok(silver, "The podium recipient gets a silver medal card");
  assert.match(silver, /Returning Player \/ Partner Alias<\/h3>/);
  assert.match(silver, /Mixed Doubles · Open/);
  assert.match(silver, /Silver · <time[^>]*>Nov 23, 2026/);
  assert.match(silver, /tournament_id=cup&amp;view=past&amp;tab=completed&amp;draw=silver/);
  assert.match(silver, /View full results/);
  assert.ok(html.includes("/clubs/tres-palapas/leagues/Summer%20League/standings"));
  assert.match(html, /🥇/);
  assert.match(html, /🥉/);
  assert.equal((html.match(/View full results <span/g) || []).length, 1, "Only a verified tournament destination gets a link");
  assert.doesNotMatch(html, /Excluded|Place #66|Place #27/);
  assert.equal(awards.trophies.length, qualifying.length + excluded.length, "Presentation filtering never changes stored/API awards");
  for (const section of ["overview", "badges", "ratings", "matches"]) {
    html = await render({ section });
    assert.doesNotMatch(html, /Badge cabinet|Badges earned|Old participation badge|player-section-badges|player-badges|prestige/);
    assert.match(html, /player-section-ratings/);
    assert.match(html, /player-section-matches/);
    assert.match(html, /player-section-trophies/);
    if (section === "badges") assert.match(html, /data-testid="player-overview"/, "Old badge links return to profile overview");
  }
fixture(86, 0, 12);
  matches[0] = { ...matches[0], team_1: [], team_2: [{ id: 159 }], player_result: "loss" };
  matches[1].player_result = "win";
  history.leagues.push("OVERALL", "Tournament · Cup", "Popup");
  html = await render({ section: "overview", page: "3", league: "Fall 2025" });
  assert.deepEqual(requested, { recent: 5, history: 12, offset: 0, league: null, trophyDetails: false });
  assert.deepEqual(leagueReads, []);
  assert.match(html, /Share player card/);
  assert.match(html, /Save as image/);
  assert.match(html, /7 major honors/);
  assert.match(html, /aria-label="Loss, 8–11/);
  assert.match(html, /aria-label="Win, 11–8/);
  assert.match(html, /aria-label="Result unavailable/);
  assert.equal((html.match(/href="\/clubs\/tres-palapas\/matches\/\d+"/g) || []).length, 5);
  assert.equal(link(html, "player-all-matches").search, "?section=matches&history=all");
  assert.equal(link(html, "player-standing").hash, "#leaderboard-player-159");
  assert.equal(link(html, "player-standing").searchParams.get("status"), "all");
  assert.doesNotMatch(html, /Confidential Name/);

  html = await render({ section: "positions", league: "Summer 2026" });
  assert.deepEqual(leagueReads, [["tres-palapas", "Summer 2026", null, 159]]);
  assert.equal(requested.league, null);
  assert.doesNotMatch(html, /Tournament · Cup|OVERALL|Popup/);
  assert.match(html, /Qualified/);
  assert.match(html, /1 rain credit/);
  assert.match(html, /#2 \(tie\)/);
  assert.match(html, /of 7 eligible/);
  assert.match(html, /League rating/);
  assert.match(html, /3\.812/);
  assert.doesNotMatch(html, /League gain|Different award/);
  assert.equal(link(html, "player-league-matches").searchParams.get("league"), "Summer 2026");
  assert.equal(link(html, "player-league-matches").searchParams.get("history"), "all");
  assert.match(html, /leagues\/Summer%202026\/standings/);

  leagueResult = { ...leagueResult, league: { min_games: 8 } };
  html = await render({ section: "positions", league: "Other club" });
  assert.equal(leagueReads.length, 2);
  assert.equal(leagueReads[1][1], "Fall 2025");
  assert.match(html, /2 games needed/);
  assert.match(html, /League rating/);
  assert.match(html, /3\.812/);
  leagueResult = { ...leagueResult, selected_league: "Unexpected league" };
  html = await render({ section: "positions", league: "Fall 2025" });
  assert.match(html, /can’t show/);
  assert.doesNotMatch(html, /3\.812|#2 \(tie\)/);
  leagueResult = { ...leagueResult, selected_league: null, player_summary: { player_id: "1", rating_jupr: 4.913 } };
  html = await render({ section: "positions" });
  assert.match(html, /can’t show/);
  assert.doesNotMatch(html, /4\.913|#2 \(tie\)/);

  settings = { display: { singles: false, profile_positions: false, profile_trophies: false, result_scores: false, win_percentage: false },
    page_visibility: { leaderboards: "private" } };
  html = await render({ section: "positions" });
  assert.equal(leagueReads.length, 4);
  assert.doesNotMatch(html, /Singles|player-section-positions|player-standing|Achievements|8–11|Win rate/);
  assert.deepEqual(shared.singles, []);
  assert.equal(shared.honors, "");
  assert.deepEqual(shared.doubles.map(item => item.label), ["Overall rating", "Record"]);
  assert.equal(shared.name, "Returning Player");
  await render({ section: "trophies" });
  assert.equal(requested.trophyDetails, false);
  settings = { display: { profile_matches: false }, page_visibility: { players: "private" } };
  html = await render({ section: "matches" });
  assert.doesNotMatch(html, /Share player card|player-section-matches|Newest first/);
  settings = {};
  fixture(0, 0, 0);
  html = await render({ section: "overview" });
  assert.match(html, /No games yet/);
  history.leagues = ["OVERALL", "Popup", "Tournament · Cup"];
  memberships = [];
  html = await render({ section: "positions" });
  assert.match(html, /No league positions yet/);
  assert.equal(leagueReads.length, 4);

  awards = { ...awards, trophies: excluded };
  html = await render({ section: "trophies" });
  assert.match(html, /No top-three tournament or end-of-league awards yet/);
  assert.match(html, /Major honors<\/strong><div[^>]*>0<\/div>/);

  const api = compile("lib/api.ts", {});
  process.env.JUPR_API_BASE_URL = "https://test.invalid";
  let apiUrl;
  global.fetch = async url => { apiUrl = new URL(url); return { ok: true, json: async () => ({}) }; };
  await api.getClubPlayerProfile("tres-palapas", "159", { recent: 12, history: 50, offset: 100, league: "Fall 2025 & Friends" });
  assert.equal(apiUrl.searchParams.has("trophy_details"), false);
  assert.equal(apiUrl.searchParams.get("history_offset"), "100");
  assert.equal(apiUrl.searchParams.get("history_league"), "Fall 2025 & Friends");
  await api.getClubPlayerProfile("tres-palapas", "159", { trophyDetails: true });
  assert.equal(apiUrl.searchParams.get("trophy_details"), "true");
  console.log("PASS player history, navigation, API queries, and top-three trophy rendering with legacy award payloads.");
})().catch(error => { console.error(error); process.exitCode = 1; });
