const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const ts = require("typescript");

const pagePath = path.resolve(__dirname, "../app/clubs/[clubSlug]/tournament-results/page.tsx");
function loadPage(pagePath) {
  const compiled = ts.transpileModule(fs.readFileSync(pagePath, "utf8"), {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true }
  }).outputText;
  const loaded = { exports: {} };
  new Function("require", "module", "exports", compiled)((name) => {
    if (name.endsWith(".module.css")) return { __esModule: true, default: new Proxy({}, { get: (_, key) => key }) };
    if (name === "@/components/ClubDisplay") return { Display: ({ children }) => children };
    if (name === "@/components/PublicClubLink") return { __esModule: true, default: ({ prefetch, scroll, ...props }) => React.createElement("a", props) };
    if (name === "@/components/PublicTournamentSponsors" || name === "@/components/PublicTournamentNav") return { __esModule: true, default: () => null };
    if (name === "@/lib/clubSiteServer") return { getPublicSiteShell: async () => ({ document: { page_visibility: { matches: matchVisibility } } }) };
    if (name === "@/lib/tournamentTeamCompetitionApi") return { getPublicTeamTournamentResults: async () => ({ data: teamResults }) };
    if (name === "@/lib/tournamentResultsApi") return { getPublicTournamentResults: async () => ({ data: mockData(), error: null }) };
    return require(name);
  }, loaded, loaded.exports);

  return loaded;
}

let draws, team_draws;
const mockData = () => ({
  club: { id: "test", slug: "test-club", name: "Test club" },
  tournament: { id: "test-tournament", name: "Summer Classic", status: "ACTIVE", settings: {} },
  draws, team_draws
});
let teamResults, matchVisibility;
const loaded = loadPage(pagePath);
const detail = loadPage(path.resolve(__dirname, "../app/clubs/[clubSlug]/tournament-team-results/[tournamentId]/[drawId]/page.tsx"));

async function checkTeamMatchups() {
  const pair = (n) => [n, n + 1].map(player_id => ({ player_id, name: "Player " + player_id }));
  const doubles = (game_code, score_a, score_b) => ({ game_code, score_a, score_b, match_format: "DOUBLES" });
  const final = {
    id: "decider", stage: "PLAYOFF", playoff_game_code: "FINAL", status: "FINAL", team_a_id: "a", team_b_id: "b",
    team_a_game_wins: 3, team_b_game_wins: 2, winner_team_id: "a",
    games: [
      { ...doubles("WOMENS", 11, 0), match_id: 55, players_a: pair(1), players_b: pair(3) },
      doubles("MENS", 5, 11), doubles("MIXED_1", 8, 11), doubles("MIXED_2", 11, 4),
      { game_code: "TIEBREAK", match_format: "SINGLES_RELAY", score_a: 23, score_b: 21 }
    ]
  };
  teamResults = {
    tournament: { id: "cup", name: "Team Cup" }, draw: { name: "Open" }, standings: [],
    podium: [{ team_id: "b", team_name: "South", placement: 1 }],
    teams: [{ id: "a", name: "North", members: [] }, { id: "b", name: "South", members: [] }],
    bracket: [{ ...final, id: "qualifier", playoff_game_code: "QUALIFIER", games: [] }, final],
    round_robin: [{ ...final, id: "round", playoff_game_code: null, stage: "ROUND_ROBIN", round_number: 1, slot_number: 1,
      team_a_game_wins: 4, team_b_game_wins: 0, games: [doubles("WOMENS", 11, 4)] }]
  };
  const renderDetail = async () => renderToStaticMarkup(await detail.exports.default({ params: { clubSlug: "test-club" } }));
  const html = await renderDetail();
  assert.equal((html.match(/<details /g) || []).length, 2);
  assert.equal((html.match(/<summary /g) || []).length, 2);
  for (const label of ["Round-robin matches", "Round 1 · Match 1", "Final qualifier", "View 5 games",
    "Women’s doubles", "Men’s doubles", "Mixed doubles 1", "Mixed doubles 2", "Dream Breaker · Singles relay",
    "Pairings unavailable", "Player 4", "North 35 · South 26", "director awarded", "Individual game scores unavailable"]) {
    assert.ok(html.includes(label), label);
  }
  assert.match(html, /class="winningScore">23</);
  assert.match(html, /class="score">0</);
  assert.deepEqual(hrefs(html).filter(h => h.includes("/matches/")), ["/clubs/test-club/matches/55"]);
  assert.ok(hrefs(html).includes("/clubs/test-club/players/4"));
  matchVisibility = "private";
  assert.doesNotMatch(await renderDetail(), /Game details/);
  delete teamResults.round_robin;
  delete final.games;
  assert.doesNotMatch(await renderDetail(), /<details |Round-robin matches/);
}

function draw(key, name, state) {
  return {
    public_draw_key: key, name, state,
    event_family_label: "Doubles", division_name: name,
    scheduled_days: [], teams: [], bracket: [],
    podium: state === "COMPLETE" ? [
      { placement: 3, medal: "Bronze", team_name: `${name} bronze pair` },
      { placement: 1, medal: "Gold", team_name: `${name} gold pair` },
      { placement: 2, medal: "Silver", team_name: `${name} silver pair` },
      { placement: 3, medal: "Bronze", team_name: `${name} tied bronze pair` }
    ] : [],
    standings: [{ public_team_key: `${key}-team`, team_name: `${name} gold pair`, rank: 1, wins: 3, losses: 0 }],
    scores: [{ public_game_key: `${key}-game`, stage: "ROUND_ROBIN", round_number: 1, state: "FINAL", team_a_name: `${name} game team A`, team_b_name: `${name} game team B`, score_a: 11, score_b: 7 }]
  };
}
const finished = [draw("complete-one", "Men's 3.5+", "COMPLETE"), draw("complete-two", "Women's 3.5+", "COMPLETE")];
const active = draw("live-one", "Mixed 3.5+", "LIVE");
const upcoming = draw("upcoming-one", "Open 4.0+", "SCHEDULED");
async function render(search = {}) {
  return renderToStaticMarkup(await loaded.exports.default({
    params: { clubSlug: "test-club" },
    searchParams: { tournament_id: "test-tournament", ...search }
  }));
}
function hrefs(html) {
  return [...html.matchAll(/href="([^"]+)"/g)].map((match) => match[1].replaceAll("&amp;", "&"));
}

(async () => {
  draws = [...finished, active, upcoming];
  const live = await render();
  assert.match(live, /Current draws/);
  assert.match(live, /Mixed 3\.5\+ game team A/);
  assert.doesNotMatch(live, /completedCard|Men&#x27;s 3\.5\+ gold pair/);

  const oldReportLink = await render({ tournament_id: undefined, tournament: "test-tournament" });
  assert.equal(oldReportLink, live);

  const overview = await render({ tab: "completed", view: "past" });
  assert.equal((overview.match(/class="completedCard"/g) || []).length, 2);
  assert.doesNotMatch(overview, /<table|Playoff bracket|Completed scores|Current draws|Upcoming draws/);
  assert.equal((overview.match(/tied bronze pair/g) || []).length, 2);
  assert.ok(overview.indexOf("gold pair") < overview.indexOf("silver pair"));
  assert.ok(overview.indexOf("silver pair") < overview.indexOf("bronze pair"));
  const cardHref = hrefs(overview).find((href) => href.includes("draw=complete-two"));
  assert.ok(cardHref);
  const cardParams = Object.fromEntries(new URL(cardHref, "https://test.invalid").searchParams);
  assert.equal(cardParams.tab, "completed");
  assert.equal(cardParams.view, "past");
  const detail = await render(cardParams);
  assert.match(detail, /Women&#x27;s 3\.5\+ game team A/);
  assert.match(detail, /Standings/);
  assert.doesNotMatch(detail, /Men&#x27;s 3\.5\+ game team A|Mixed 3\.5\+ game team A|completedCard/);
  assert.ok(hrefs(detail).includes("/clubs/test-club/tournament-results?tournament_id=test-tournament&tab=completed&view=past"));

  const legacyDeepLink = await render({ draw: "complete-one" });
  assert.match(legacyDeepLink, /Men&#x27;s 3\.5\+ game team A/);
  assert.doesNotMatch(legacyDeepLink, /Mixed 3\.5\+ game team A/);
  const missingDraw = await render({ tab: "completed", draw: "removed" });
  assert.equal((missingDraw.match(/class="completedCard"/g) || []).length, 2);

  draws = finished;
  const allDone = await render();
  assert.equal((allDone.match(/class="completedCard"/g) || []).length, 2);
  assert.match(await render({ tab: "live" }), /All draws are complete/);
  draws = [active];
  assert.match(await render({ tab: "completed" }), /No completed draws yet/);
  active.bracket = [
    { public_game_key: "draft-score", stage: "PLAYOFF", playoff_round: "Final", state: "READY", team_a_name: "Upcoming A", team_b_name: "Upcoming B", score_a: 7, score_b: 3, game_scores: [{ game_number: 1, score_a: 19, score_b: 17 }] },
    { public_game_key: "draft-outcome", stage: "PLAYOFF", playoff_round: "Bronze", state: "PENDING", team_a_name: "TBD", team_b_name: "Upcoming C", score_a: 5, score_b: 2, outcome_label: "Walkover", winner_name: "Draft winner" },
    { public_game_key: "final-score", stage: "PLAYOFF", playoff_round: "Semifinal", state: "FINAL", team_a_name: "Played A", team_b_name: "Played B", score_a: 15, score_b: 11, game_scores: [{ game_number: 1, score_a: 11, score_b: 9 }] },
    { public_game_key: "final-outcome", stage: "PLAYOFF", playoff_round: "Semifinal", state: "FINAL", team_a_name: "Played C", team_b_name: "Played D", outcome_label: "Forfeit", winner_name: "Final winner" }
  ];
  const bracket = await render();
  assert.match(bracket, /Upcoming A vs\. Upcoming B/);
  assert.match(bracket, />Ready<|>Upcoming</);
  assert.doesNotMatch(bracket, /7–3|5–2|19–17|Walkover|Draft winner/);
  assert.match(bracket, /15–11/);
  assert.match(bracket, /Game 1: 11–9/);
  assert.match(bracket, /Forfeit · Final winner/);
  draws = [];
  assert.match(await render(), /No results yet/);
  team_draws = [3, 4, 5].map(n => ({
    id: `team-${n}`, name: `Mixed ${n}.0`, state: "COMPLETE", event_family_label: "Team Tournament",
    podium: [2, 3, 1].map(placement => ({placement, team_name: `Award ${n}-${placement}`}))
  }));
  const teamPage = await render({ view: "past" });
  assert.match(teamPage, /Completed <span class="count">3<\/span>/);
  assert.doesNotMatch(teamPage, /No results yet|No completed draws/);
  assert.equal((teamPage.match(/class="completedCard"/g) || []).length, 3);
  assert.ok(teamPage.indexOf("Award 3-1") < teamPage.indexOf("Award 3-2"));
  for (const team of team_draws) {
    assert.ok(hrefs(teamPage).includes(`/clubs/test-club/tournament-team-results/test-tournament/${team.id}`));
  }
  assert.match(await render({tab: "live"}), /All draws are complete/);
  draws = [finished[0]];
  assert.match(await render(), /Completed <span class="count">4<\/span>/);
  team_draws[2].state = "LIVE";
  team_draws[2].podium = [];
  const liveTeam = await render();
  assert.match(liveTeam, /View standings and bracket/);
  assert.doesNotMatch(liveTeam, /Award 3-1|No results yet/);
  assert.doesNotMatch(await render({ tab: "completed" }), /team-5/);
  await checkTeamMatchups();
  console.log("Completed draw navigation, podium cards, tied medals, deep links, archive context, and empty states passed.");
})().catch((error) => { console.error(error); process.exitCode = 1; });
