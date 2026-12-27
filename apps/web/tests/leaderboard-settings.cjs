const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), ts = require("typescript");
const React = require("react"), { act, create } = require("react-test-renderer");
const { renderToStaticMarkup } = require("react-dom/server");
const h = React.createElement;
const initial = { schema_version: 1, name: "Tres Palapas", description: "", location: "", visitor_info: "", logo_url: "", accent: "#1d4ed8", visibility: "listed", display: {}, pages: [{ slug: "home", title: "Home", in_navigation: true, blocks: [] }] };
let site = { club_id: "tres_palapas", slug: "tres-palapas", club_active: true, revision: 1, draft: structuredClone(initial), published: structuredClone(initial), published_at: "2026-09-19" };
const Link = ({ children, prefetch, ...props }) => h("a", props, children);
const mocks = {
  "next/link": Link,
  "@/components/PublicClubLink": Link,
  "@/lib/useAdminWorkspace": { useAdminWorkspace: () => ({ clubId: "tres_palapas" }) },
  "@/lib/useAdminSession": { useAdminSession: () => ({ loading: false, accessToken: "fixture", session: { user: { id: "one" }, capabilities: { assignments: [{ club_id: "tres_palapas", role: "administrator" }] } } }) },
  "@/lib/adminAuthClient": { getAdminApiBaseUrl: () => "https://api.test" },
  "@/lib/adminWorkspace": { readBrowserWorkspace: () => ({ clubId: "tres_palapas" }) },
  "@/lib/badgeApi": { publicBadgeRarityLabel: value => value },
};
const cache = new Map();
function load(file) {
  if (cache.has(file)) return cache.get(file);
  const module = { exports: {} };
  const code = ts.transpileModule(fs.readFileSync(path.join(__dirname, "..", file), "utf8"), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true } }).outputText;
  new Function("require", "module", "exports", code)(name => {
    if (name.endsWith(".css")) return {};
    if (Object.hasOwn(mocks, name)) return mocks[name];
    if (name.startsWith("@/") || name.startsWith(".")) {
      const base = name.startsWith("@/") ? name.slice(2) : path.join(path.dirname(file), name);
      return load(fs.existsSync(path.join(__dirname, "..", base + ".tsx")) ? base + ".tsx" : base + ".ts");
    }
    return require(name);
  }, module, module.exports);
  cache.set(file, module.exports);
  return module.exports;
}
const text = node => typeof node === "string" ? node : (node?.children || []).map(text).join("");
global.window = { addEventListener() {}, removeEventListener() {}, location: { origin: "https://staging.test" } };
global.crypto ??= require("node:crypto").webcrypto;
const mutations = [];
global.fetch = async (url, options = {}) => {
  if (options.method) {
    const body = JSON.parse(options.body);
    assert.equal(body.revision, site.revision);
    mutations.push({ url, body });
    if (options.method === "PUT") site.draft = structuredClone(body.document);
    else if (url.endsWith("/publish")) site.published = structuredClone(site.draft);
    site.revision++;
  }
  return { ok: true, status: 200, json: async () => structuredClone(site) };
};

(async () => {
  const { leaderboardSettings, LEADERBOARD_CARD_LABELS, LEADERBOARD_CARD_GROUPS } = load("lib/clubSite.ts");
  assert.deepEqual(leaderboardSettings().seasons, [], "No season is created automatically for existing clubs");
  assert.deepEqual(leaderboardSettings().cards, ["highest_rating", "most_improved", "best_win_pct", "most_wins"], "New choices do not change existing clubs' selected cards");
  assert.deepEqual(leaderboardSettings().card_options, {});
  const Website = load("app/admin/website/page.tsx").default;
  let tree;
  await act(async () => { tree = create(h(Website)); });
  const button = label => tree.root.findAllByType("button").find(item => text(item) === label);
  const field = label => tree.root.findByProps({ "aria-label": label });
  await act(async () => button("Overall leaderboard").props.onClick());
  assert.equal(Object.keys(LEADERBOARD_CARD_LABELS).length, 20);
  for (const group of LEADERBOARD_CARD_GROUPS) assert.ok(tree.root.findAllByType("legend").some(node => text(node) === group));
  for (const label of Object.values(LEADERBOARD_CARD_LABELS)) assert.ok(field(`Show ${label} card`));
  await act(async () => field("Remove Highest rating card").props.onClick());
  await act(async () => field("Show Most games played card").props.onChange({ target: { checked: true } }));
  await act(async () => field("Move Most games played up").props.onClick());
  await act(async () => field("Move Most games played up").props.onClick());
  await act(async () => field("Show summary counts above the cards").props.onChange({ target: { checked: false } }));
  await act(async () => field("Minimum games for performance cards").props.onChange({ target: { value: "10" } }));
  await act(async () => field("Show Best close-game record card").props.onChange({ target: { checked: true } }));
  await act(async () => field("Best close-game record minimum close games").props.onChange({ target: { value: "6" } }));
  await act(async () => field("Best close-game record players to show").props.onChange({ target: { value: "3" } }));
  await act(async () => field("Remove Best close-game record card").props.onClick());
  await act(async () => field("Show Best close-game record card").props.onChange({ target: { checked: true } }));
  assert.equal(field("Best close-game record minimum close games").props.value, 6, "Hiding a card preserves its criteria");
  assert.equal(field("Best close-game record players to show").props.value, 3);
  await act(async () => field("Show Best partnership card").props.onChange({ target: { checked: true } }));
  await act(async () => field("Best partnership minimum games together").props.onChange({ target: { value: "8" } }));
  await act(async () => field("Best partnership teams to show").props.onChange({ target: { value: "11" } }));
  await act(async () => button("Save draft").props.onClick());
  assert.equal(mutations.length, 0, "Invalid card depth cannot be saved");
  assert.match(text(tree.toJSON()), /Best partnership: show between 1 and 10 teams/);
  await act(async () => field("Best partnership teams to show").props.onChange({ target: { value: "2" } }));
  await act(async () => field("Show Biggest upset card").props.onChange({ target: { checked: true } }));
  await act(async () => field("Biggest upset teams to show").props.onChange({ target: { value: "11" } }));
  await act(async () => button("Save draft").props.onClick());
  assert.equal(mutations.length, 0, "Invalid team depth cannot be saved");
  assert.match(text(tree.toJSON()), /Biggest upset: show between 1 and 10 teams/);
  await act(async () => field("Biggest upset teams to show").props.onChange({ target: { value: "3" } }));
  await act(async () => field("Biggest upset minimum upset wins together").props.onChange({ target: { value: "2" } }));
  assert.match(text(tree.toJSON()), /minimum counts games the two teammates played together/);
  await act(async () => field("Timezone for All time statistics").props.onChange({ target: { value: "America/Phoenix" } }));
  await act(async () => button("Add season or date range").props.onClick());
  await act(async () => button("Save draft").props.onClick());
  assert.equal(mutations.length, 0, "An unfinished season cannot be saved");
  assert.match(text(tree.toJSON()), /add a season name/);
  assert.equal(field("Season 1 timezone").props.value, "America/Mazatlan");
  await act(async () => field("Season 1 name").props.onChange({ target: { value: "2026–27" } }));
  await act(async () => field("Season 1 start date").props.onChange({ target: { value: "2026-09-15" } }));
  await act(async () => field("Season 1 end date").props.onChange({ target: { value: "2026-09-01" } }));
  await act(async () => button("Save draft").props.onClick());
  assert.equal(mutations.length, 0, "An inverted range cannot be saved");
  await act(async () => field("Season 1 end date").props.onChange({ target: { value: "" } }));
  let select = tree.root.findByType("select");
  const seasonId = select.findAllByType("option")[1].props.value;
  await act(async () => select.props.onChange({ target: { value: seasonId } }));
  await act(async () => button("Save draft").props.onClick());
  assert.deepEqual(site.draft.leaderboard.cards, ["most_improved", "most_matches", "best_win_pct", "most_wins", "close_game_record", "best_partnership", "biggest_upset"]);
  assert.deepEqual(site.draft.leaderboard.card_options, { close_game_record: { minimum: 6, depth: 3 }, best_partnership: { minimum: 8, depth: 2 }, biggest_upset: { minimum: 2, depth: 3 } });
  assert.equal(site.draft.leaderboard.timezone, "America/Phoenix");
  assert.equal(site.draft.leaderboard.default_season_id, seasonId);
  assert.equal(site.draft.leaderboard.seasons[0].end_date, null);
  assert.equal(site.draft.leaderboard.min_games, 10);
  assert.equal(site.published.leaderboard, undefined, "Saving a draft leaves public settings untouched");
  await act(async () => tree.unmount());
  await act(async () => { tree = create(h(Website)); });
  await act(async () => button("Overall leaderboard").props.onClick());
  assert.equal(field("Best close-game record minimum close games").props.value, 6, "Card criteria survive a fresh load");
  assert.equal(field("Best close-game record players to show").props.value, 3);
  assert.equal(field("Best partnership minimum games together").props.value, 8);
  assert.equal(field("Biggest upset teams to show").props.value, 3, "Team depth survives a fresh load");
  assert.equal(field("Biggest upset minimum upset wins together").props.value, 2);
  await act(async () => button("Publish website").props.onClick());
  assert.deepEqual(site.published.leaderboard, site.draft.leaderboard);
  await act(async () => field("Remove 2026–27 from leaderboard").props.onClick());
  assert.equal(tree.root.findByType("select").props.value, "all", "Removing the default season restores All time");
  await act(async () => tree.unmount());

  const publicSettings = structuredClone(site.published.leaderboard);
  const row = { player_id: 1, player_name: "Stu", rank: 1, rating_jupr: 4.2, rating_gain_jupr: 0.05, matches_played: 12, wins: 8, losses: 4, win_pct: 66.7, is_active: true };
  const data = { club: { id: "tres_palapas", slug: "tres-palapas", name: "Tres Palapas" }, scopes: [{ name: "OVERALL", label: "Overall", min_games: 0 }, { name: "Ladder", label: "Ladder", min_games: 3 }], selected_scope: "OVERALL", scope: { name: "OVERALL", min_games: 0 }, filters: { league_view: "active", status: "active", search: "", sort: "rank" }, summary: { ranked_players: 80, active_players: 80, inactive_players: 0, leaderboard_scopes: 2, filtered_players: 80 }, leaderboard: [row], snapshot: row, leaderboard_settings: publicSettings, period: { ...publicSettings.seasons[0] }, highlights: Object.fromEntries(["highest_rating", "most_improved", "best_win_pct", "most_wins", "most_matches"].map(key => [key, [row]])), pagination: { total: 80, offset: 0, limit: 50, has_more: true } };
  const requests = [];
  mocks["@/lib/api"] = { getClubLeaderboard: async (slug, options) => { requests.push({ slug, options }); return { data: structuredClone(data), error: null }; } };
  const Page = load("app/clubs/[clubSlug]/leaderboards/page.tsx").default;
  const { ClubDisplayProvider } = load("components/ClubDisplay.tsx");
  const render = async (searchParams = {}, display = {}) => {
    const page = await Page({ params: { clubSlug: "tres-palapas" }, searchParams });
    return renderToStaticMarkup(h(ClubDisplayProvider, { display }, page));
  };
  let markup = await render({ season: seasonId });
  assert.equal(requests.at(-1).options.season, seasonId);
  const titles = [...markup.matchAll(/<h2[^>]*>(?:<a[^>]*>)?([^<]+)(?:<\/a>)?<\/h2>/g)].map(match => match[1]);
  assert.deepEqual(titles, ["Highlights", "Most improved", "Most games played", "Best win %", "Most wins", "Best close-game record", "Best partnership", "Biggest upset", "Stu", "Overall rankings"]);
  assert.doesNotMatch(markup, /data-testid="leaderboard-summary"/);
  assert.match(markup, /Sep 15, 2026 onward/);
  assert.match(markup, /Records and gain cover this period. Ratings are current/);
  const sortNav = html => html.match(/<nav[^>]*id="leaderboard-sort"[\s\S]*?<\/nav>/)?.[0] || "";
  const sortLinks = html => [...sortNav(html).matchAll(/<a [^>]*>([^<]+)<\/a>/g)].map(match => match[1]);
  const ratingSorts = ["Rating", "Win %", "Gain", "Games", "Wins", "Name"];
  assert.deepEqual(sortLinks(markup), ratingSorts);
  assert.match(sortNav(markup), /aria-current="page">Rating/);
  assert.match(markup, /aria-sort="descending">Rating/);
  assert.match(markup, /href="#leaderboard-sort">Jump to rankings ↓/);
  assert.doesNotMatch(markup, /Standings ↑|Highlights ↓/);
  assert.match(markup, /at least 10 recorded games/);
  assert.match(markup, /Minimum 6 close games/);
  assert.match(markup, /Minimum 8 games together/);
  assert.match(markup, /Minimum 2 upset wins together/);
  const searchForm = markup.match(/<form[^>]*data-testid="leaderboard-search-form"[\s\S]*?<\/form>/)[0];
  assert.match(searchForm, /#leaderboard-results"/);
  assert.ok(searchForm.includes(`name="season" value="${seasonId}"`), "Searching preserves the selected season");
  for (const match of markup.matchAll(/href="([^"]+)"[^>]*>(Next|Win %|See all|Share this player|view summary)<\/a>/g)) {
    assert.ok(match[1].includes(`season=${seasonId}`), `${match[2]} preserves the selected season`);
  }
  markup = await render({ season: seasonId }, { match_counts: false, records: false });
  assert.match(markup, /<h2[^>]*><a[^>]*>Most games played/);
  assert.match(markup, /<h2[^>]*><a[^>]*>Most wins/);
  assert.match(markup, /<h2[^>]*><a[^>]*>Most improved/);
  assert.doesNotMatch(markup, /<th\b[^>]*>(Games|W-L)<\/th>/, "Stats controls still hide table columns");

  const selected = { ...row, player_id: 2, player_name: "Lina", rank: 52, board_position: 53,
    rank_delta: -2, rating_trend_jupr: [4.15, 4.25, 4.2] };
  data.snapshot = selected;
  data.podium = [row];
  data.movement = { basis: "day", date: "2026-10-21" };
  markup = await render({ season: seasonId, player: "2" });
  assert.match(markup, /id="highlights"[\s\S]*leaderboard-highlight-card[\s\S]*id="leaderboard-sort"[\s\S]*leaderboard-podium[\s\S]*leaderboard-table[\s\S]*Back to top/);
  assert.match(markup, /data-stat="rating"[\s\S]*Rating leaders/);
  assert.match(markup, /Rating rank<\/dt><dd>#52/);
  assert.match(markup, />Gap<\/th>/);
  assert.match(markup, /id="leaderboard-player-2"/);
  assert.match(markup, /Down 2 places/);
  assert.match(markup, /\+0\.050/);
  assert.match(markup, /4\.150 → 4\.250 → 4\.200/);
  assert.match(markup, /Oct 21, 2026/);
  assert.match(markup, /page=2#standing-2/);
  assert.match(markup, /data-testid="leaderboard-trend"/);
  assert.doesNotMatch(await render({}, { rating_changes: false }), /Down 2 places|leaderboard-trend|post-game ratings/);
  assert.doesNotMatch(await render({}, { ratings: false }), /leaderboard-trend|post-game ratings/);
  data.leaderboard = [selected];
  data.filters.search = "Lina";
  markup = await render({ q: "Lina" });
  assert.match(markup, /id="leaderboard-results"/);
  assert.match(markup, /data-selected="true"/);
  assert.doesNotMatch(markup, /leaderboard-podium/);
  data.filters.search = "";
  data.leaderboard = [row];
  data.snapshot = row;
  const coLeaders = [{ ...selected, win_pct: 75, stat_place: 1, board_position: 1, gap_jupr: 0.125 }, { ...row, win_pct: 75, stat_place: 1 },
    { ...row, player_id: 3, player_name: "Zoe", win_pct: 50, rank: 11, stat_place: 3 }];
  data.podium = coLeaders;
  data.leaderboard = coLeaders;
  data.snapshot = coLeaders[0];
  data.filters.sort = "win_pct";
  markup = await render({ sort: "win_pct", player: "2", season: seasonId });
  const podiumPart = html => html.match(/<section[^>]*data-testid="leaderboard-podium"[\s\S]*?<\/section>/)?.[0] || "";
  let featured = podiumPart(markup);
  assert.match(featured, /Best win percentage/);
  assert.match(featured, /Tied #1[\s\S]*Lina[\s\S]*Stu[\s\S]*75\.0%/);
  assert.match(featured, /#3[\s\S]*Zoe[\s\S]*50\.0%/);
  assert.doesNotMatch(featured, /#2|4\.200|Down 2 places/);
  const ranks = html => [...html.matchAll(/data-testid="leaderboard-row"[^>]*><td[^>]*>(#[0-9]+|—)<\/td>/g)].map(match => match[1]);
  assert.deepEqual(ranks(markup), ["#1", "#1", "#3"]);
  assert.match(markup, /Win % rank<\/dt><dd>#1/);
  assert.doesNotMatch(markup, /#52|Rank in the table|Down 2 places|Places gained|Gap to #|>Gap<|Top rated|Win % #1/);
  assert.match(markup, /href="#standing-2">Jump to row/);
  assert.match(markup, /aria-sort="descending">Win %/);
  assert.deepEqual(sortLinks(markup), ratingSorts);
  const ratingLink = sortNav(markup).match(/href="([^"]+)"[^>]*>Rating<\/a>/)[1].replaceAll("&amp;", "&");
  assert.equal(ratingLink, `/clubs/tres-palapas/leaderboards?player=2&season=${seasonId}#leaderboard-sort`);
  for (const [key, field, value] of [
    ["matches", "match_counts", "12 games"], ["wins", "records", "8 wins"], ["gain", "rating_changes", "+0.050"],
    ["rating", "ratings", "4.200"], ["win_pct", "win_percentage", "75.0%"],
  ]) {
    data.filters.sort = key;
    const sorted = await render({ sort: key });
    assert.deepEqual(sortLinks(sorted), ratingSorts);
    if (key === "rating") assert.match(sortNav(sorted), /aria-current="page">Rating/);
    featured = podiumPart(sorted);
    assert.deepEqual(ranks(sorted), ["#1", "#1", "#3"], key);
    assert.ok(featured.includes(value), key);
    assert.ok(featured.includes(`data-stat="${key}"`));
    const hidden = await render({ sort: key }, { [field]: false });
    assert.equal(podiumPart(hidden), "", `${field} hides its podium`);
    assert.deepEqual(ranks(hidden), [], `${field} hides its placements`);
  }
  const wins = [22, 14, 13, 13, 11].map((wins, i) => ({
    ...row, player_id: i + 1, player_name: `Player ${i + 1}`, rank: [3, 9, 1, 2, 6][i], wins,
    stat_place: [1, 2, 3, 3, 5][i], board_position: i + 1, rank_delta: 4,
  }));
  data.filters.sort = "wins";
  data.leaderboard = wins;
  data.snapshot = wins[3];
  data.podium = wins.slice(0, 4);
  markup = await render({ sort: "wins" });
  assert.deepEqual(ranks(markup), ["#1", "#2", "#3", "#3", "#5"]);
  assert.match(markup, /Wins rank<\/dt><dd>#3/);
  assert.doesNotMatch(markup, /Wins #|Up 4 places|>Gap</);
  data.filters.search = "Player 4";
  data.leaderboard = [wins[3]];
  markup = await render({ sort: "wins", q: "Player 4", per_page: "3" });
  assert.deepEqual(ranks(markup), ["#3"]);
  assert.match(markup, /sort=wins[^"]*page=2&amp;per_page=3#standing-4/);
  data.filters.search = "";
  data.filters.sort = "win_pct";
  delete data.movement;
  data.podium = Array.from({ length: 6 }, (_, i) => ({ ...row, player_id: i + 1, player_name: `Player ${i + 1}`, stat_place: 1 }));
  data.podium_count = 7;
  data.podium_ties = [{ player_id: 7, player_name: "Seventh" }];
  featured = podiumPart(await render({ sort: "win_pct" }));
  assert.match(featured, /View 7 tied players/);
  assert.match(featured, /<details[\s\S]*Player 1[\s\S]*Seventh[\s\S]*<\/details>/);
  delete data.podium_count;
  delete data.podium_ties;
  data.filters.sort = "name";
  markup = await render({ sort: "name" });
  assert.equal(podiumPart(markup), "");
  assert.doesNotMatch(markup, />Rank<|>Gap<|Up 4 places/);
  data.filters.sort = "matches";
  data.leaderboard = [row];
  data.snapshot = row;
  data.podium = [row];
  markup = await render({ sort: "matches" });
  assert.equal(podiumPart(markup), "", "An old cached rating podium cannot fill in for Games");
  assert.deepEqual(ranks(markup), ["—"], "An unavailable category place never falls back to rating rank");
  assert.match(markup, /Games rank<\/dt><dd>—/);
  data.filters.sort = "rank";
  data.snapshot = row;
  delete data.podium;

  const savedCards = [...data.leaderboard_settings.cards];
  data.leaderboard_settings.cards = ["most_improved", "most_wins", "average_margin", "biggest_upset"];
  markup = await render({ season: seasonId }, { rating_changes: false });
  assert.deepEqual([...markup.matchAll(/<h2[^>]*>(?:<a[^>]*>)?([^<]+)(?:<\/a>)?<\/h2>/g)].map(match => match[1]),
    ["Highlights", "Most improved", "Most wins", "Best average margin", "Biggest upset", "Stu", "Overall rankings"],
    "All four selected cards appear even when rating gains are hidden elsewhere");
  assert.doesNotMatch(markup, /<th\b[^>]*>(Gain|Gap)<\/th>/, "Showing Most improved does not enable Gain or Gap columns");
  data.leaderboard_settings.cards = savedCards;
  data.period = { id: null, name: "All time", start_date: null, end_date: null, timezone: "UTC" };
  markup = await render({ season: "all" });
  assert.equal(requests.at(-1).options.season, "all");
  assert.match(markup, /Showing all-time statistics/);
  assert.match(markup, /name="season" value="all"/);
  data.leaderboard_settings.cards = Object.keys(LEADERBOARD_CARD_LABELS);
  for (const key of data.leaderboard_settings.cards) {
    data.highlights[key] = [{ ...row, metric_value: 7, metric_display: `Metric ${key}`, metric_sample: 8 }];
  }
  data.highlights.point_differential = [
    { ...row, metric_value: -5, metric_display: "−5 points", metric_sample: 8 },
    { ...row, player_id: 2, player_name: "Pat", metric_value: 0, metric_display: "0 points", metric_sample: 8 },
  ];
  const teamNames = [["Caleb Nguyen", "Camila Flores"], ["Rafael Torres", "Alex Rivera"], ["Sam & Pat", "Jo Chen"]];
  data.highlights.biggest_upset = teamNames.map((names, index) => ({
    player_id: null, player_name: names.join(" & "), rank: index + 1,
    team_key: `${101 + index * 2}:${102 + index * 2}`,
    team_members: names.map((player_name, memberIndex) => ({ player_id: 101 + index * 2 + memberIndex, player_name })),
    metric_value: 0.5 - index / 10, metric_display: `+${(0.5 - index / 10).toFixed(3)} JUPR`, metric_sample: 2,
  }));
  data.highlights.best_partnership = [["Suzanne Johnston", "Esteban Marron"], ["Meno Manriquez", "Marco Ireta"], ["Sam & Pat", "Jo Chen"]].map((names, index) => ({
    player_id: null, player_name: names.join(" & "), rank: index + 1,
    team_key: `${301 + index * 2}:${302 + index * 2}`,
    team_members: names.map((player_name, memberIndex) => ({ player_id: 301 + index * 2 + memberIndex, player_name })),
    metric_value: 6 - index, metric_display: `${6 - index} wins (${6 - index}/${6 - index})`, metric_sample: 6 - index,
  }));
  data.highlights.average_margin = [201, 202, 203].map(player_id => ({ ...row, player_id, player_name: "Clover", metric_value: 4, metric_display: "+4.0 pts/game", metric_sample: 8 }));
  markup = await render();
  for (const key of data.leaderboard_settings.cards) assert.ok(markup.includes(LEADERBOARD_CARD_LABELS[key]), `${key} renders`);
  assert.match(markup, /Metric highest_rating/, "Generic formatting overrides the legacy field");
  assert.match(markup, /width:100%;height:100%;border-radius:999px;background:#dc2626/);
  assert.match(markup, /width:0%;height:100%;border-radius:999px;background:#2563eb/, "A zero metric has an empty bar");
  assert.doesNotMatch(markup, /width:(?:NaN|Infinity|-)/, "Bars use finite, nonnegative widths");
  const cardMarkup = (html, title) => [...html.matchAll(/<article\b[^>]*data-testid="leaderboard-highlight-card"[\s\S]*?<\/article>/g)]
    .map(match => match[0]).find(card => card.includes(`>${title}</a></h2>`));
  const upsetCard = cardMarkup(markup, "Biggest upset");
  assert.equal((upsetCard.match(/data-testid="leaderboard-team-row"/g) || []).length, 3, "Top three upset places represent three teams");
  assert.deepEqual([...upsetCard.matchAll(/data-testid="leaderboard-team-place"[^>]*>#(\d+)<\/span>/g)].map(match => Number(match[1])), [1, 2, 3]);
  assert.deepEqual([...upsetCard.matchAll(/<a href="([^"]*\/players\/[^"]+)"/g)].map(match => match[1]),
    [101, 102, 103, 104, 105, 106].map(id => `/clubs/tres-palapas/players/${id}`), "Each team's two names link to their own profile");
  assert.match(upsetCard, /Sam &amp; Pat/);
  assert.doesNotMatch(upsetCard, /players\/(?:null|undefined)/);
  const partnershipCard = cardMarkup(markup, "Best partnership");
  assert.equal((partnershipCard.match(/data-testid="leaderboard-team-row"/g) || []).length, 3, "Best partnership shows three teams, not three individual players");
  assert.deepEqual([...partnershipCard.matchAll(/data-testid="leaderboard-team-place"[^>]*>#(\d+)<\/span>/g)].map(match => Number(match[1])), [1, 2, 3]);
  assert.deepEqual([...partnershipCard.matchAll(/<a href="([^"]*\/players\/[^"]+)"/g)].map(match => match[1]),
    [301, 302, 303, 304, 305, 306].map(id => `/clubs/tres-palapas/players/${id}`));
  assert.match(partnershipCard, /6 wins \(6\/6\)/);
  assert.match(partnershipCard, /5 wins \(5\/5\)/);
  assert.match(partnershipCard, /Pairs ranked by total wins together/);
  assert.match(partnershipCard, /Win percentage together breaks ties/);
  assert.match(partnershipCard, /Sam &amp; Pat/);
  assert.doesNotMatch(partnershipCard, /players\/(?:null|undefined)|with Suzanne|with Esteban/);
  const marginCard = cardMarkup(markup, "Best average margin");
  assert.deepEqual([...marginCard.matchAll(/<a href="([^"]*\/players\/[^"]+)"/g)].map(match => match[1]),
    [201, 202, 203].map(id => `/clubs/tres-palapas/players/${id}`), "Distinct players remain separate even when their names match");
  assert.doesNotMatch(marginCard, /leaderboard-team-(?:row|place)/, "Player cards keep their existing presentation");
  const displayColumns = { ratings: ["Rating"], records: ["W-L"], win_percentage: ["Win %"], match_counts: ["Games"], rating_changes: ["Gain", "Gap"] };
  for (const [displayField, hiddenColumns] of Object.entries(displayColumns)) {
    const gated = await render({}, { [displayField]: false });
    const renderedTitles = [...gated.matchAll(/<h2[^>]*>(?:<a[^>]*>)?([^<]+)(?:<\/a>)?<\/h2>/g)].map(match => match[1]);
    for (const key of data.leaderboard_settings.cards) {
      assert.ok(renderedTitles.includes(LEADERBOARD_CARD_LABELS[key]), `Selected ${key} remains visible when ${displayField} is hidden elsewhere`);
    }
    const renderedColumns = [...gated.matchAll(/<th\b[^>]*>([^<]+)<\/th>/g)].map(match => match[1]);
    for (const column of hiddenColumns) {
      assert.ok(!renderedColumns.includes(column), `${column} table column still honors ${displayField}`);
    }
  }
  data.leaderboard_settings.cards = [];
  assert.doesNotMatch(await render(), /leaderboard-highlight-card|Jump to rankings|id="highlights"/, "An empty card selection is respected");
  data.selected_scope = "Ladder";
  markup = await render({ league: "Ladder", season: seasonId });
  assert.match(markup, /leaderboard-summary/);
  assert.deepEqual(sortLinks(markup), ratingSorts);
  assert.match(markup, /id="highlights"[\s\S]*id="leaderboard-sort"/);
  assert.match(markup, /Highest rating/);
  assert.doesNotMatch(markup, /leaderboard-period-controls/);
  const defaultLeagueCards = ["Highest rating", "Most improved", "Best win %", "Most wins"];
  for (const [displayField, hiddenCard] of Object.entries({ ratings: "Highest rating", rating_changes: "Most improved", win_percentage: "Best win %", records: "Most wins" })) {
    const gated = await render({ league: "Ladder" }, { [displayField]: false });
    const renderedTitles = [...gated.matchAll(/<h2[^>]*>(?:<a[^>]*>)?([^<]+)(?:<\/a>)?<\/h2>/g)].map(match => match[1]);
    for (const title of defaultLeagueCards) {
      assert.equal(renderedTitles.includes(title), title !== hiddenCard, `League card ${title} still honors ${displayField}`);
    }
  }

  const originalScope = data.scope;
  data.scope = { name: "Ladder", rating_mode: "overall_stats", standings_order: "wins_then_total_points" };
  data.podium = [row];
  markup = await render({ league: "Ladder" });
  assert.deepEqual(sortLinks(markup), ["Standings", ...ratingSorts]);
  assert.match(sortNav(markup), /aria-current="page">Standings/);
  assert.match(sortNav(markup), /sort=rating[^"]*#leaderboard-sort">Rating/);
  assert.match(podiumPart(markup), /Standings leaders/);
  assert.match(markup, /Ranked by wins, then total points/);
  data.scope = originalScope;
  delete data.podium;

  data.first_active_league = "Winter";
  data.filters.league_view = "past";
  data.filters.status = "all";
  for (const status of [undefined, "active", "inactive", "all"]) {
    markup = await render({ league_view: "past", league: "Ladder", ...(status ? { status } : {}) });
    assert.equal(requests.at(-1).options.status, "all", "Historical standings always request all participants, even from an old filtered link");
    assert.match(markup, /All participants are included, regardless of current activity/);
    assert.doesNotMatch(markup, /data-testid="leaderboard-status-(?:active|inactive|all)"/, "Current activity cannot hide past participants");
    assert.match(markup, /name="status" value="all"/, "Historical searches retain all participants");
    const activeLink = markup.match(/href="([^"]+)"[^>]*>Active leagues<\/a>/)[1];
    assert.match(activeLink, /league=Winter/);
    assert.doesNotMatch(activeLink, /(?:status|league_view)=/, "Returning to active leagues restores its active-player default");
  }
  data.filters.league_view = "active";
  data.filters.status = "active";
  markup = await render();
  assert.equal(requests.at(-1).options.status, "active");
  assert.match(markup, /data-testid="leaderboard-status-active"/);

  for (const available of [true, false]) {
    data.badges_available = available;
    data.leaderboard[0].badges = [{ badge_id: "retired", name: "Old participation badge" }];
    markup = await render({}, { badges: true });
    assert.doesNotMatch(markup, /Badges|Old participation badge|leaderboard-badges|badge-codex/, "Retired badges stay hidden even with legacy payloads and display flags");
    assert.match(markup, /data-testid="leaderboard-table"|<table/);
    assert.match(markup, />Stu</, "Retiring badges preserves ranked players");
    assert.doesNotMatch(markup, /Leaderboards are unavailable right now/);
  }

  data.selected_scope = "OVERALL";
  data.period = { id: "2026", name: "2026–27", start_date: "2026-09-15", timezone: "America/Mazatlan" };
  data.leaderboard_settings.cards = ["round_robin_wins", "moneyball_wins", "ladder_court_wins"];
  for (const key of data.leaderboard_settings.cards) {
    data.highlights[key] = [{ player_id: 1, player_name: "Stu", metric_value: 4, metric_sample: 4,
      metric_display: key === "ladder_court_wins" ? "4 court wins" : "4 titles" }];
  }
  markup = await render({ season: "2026" });
  assert.equal((markup.match(/data-testid="leaderboard-highlight-card"/g) || []).length, 3);
  for (const key of data.leaderboard_settings.cards) {
    assert.ok(markup.includes(LEADERBOARD_CARD_LABELS[key]));
    const link = markup.match(new RegExp(`/leaderboards/${key}\\?[^\"]+`))[0];
    assert.ok(link.includes("season=2026"));
  }
  assert.ok(markup.includes("4 titles"));
  assert.ok(markup.includes("4 court wins"));

  process.env.JUPR_API_BASE_URL = "https://api.test";
  let requestedUrl;
  global.fetch = async url => { requestedUrl = new URL(url); return { ok: true, json: async () => ({}) }; };
  const api = load("lib/api.ts");
  await api.getClubLeaderboard("tres-palapas", { season: "all", status: "all", offset: 50 });
  assert.equal(requestedUrl.searchParams.get("season"), "all");
  assert.equal(requestedUrl.searchParams.get("offset"), "50");
  await api.getClubLeaderboard("tres-palapas");
  assert.equal(requestedUrl.searchParams.has("season"), false, "Omitted season lets the API choose the published default");

  // Exercise the actual server reader and page together. The previous API
  // accepted "wins" but returned standings, and sent no places for Win %.
  mocks["@/lib/api"].getClubLeaderboard = api.getClubLeaderboard;
  const board = (sort, rows) => ({
    ...data, filters: { ...data.filters, sort }, leaderboard: rows, podium: rows.slice(0, 3),
    snapshot: null, pagination: { total: rows.length, offset: 0, limit: 50, has_more: false },
  });
  const reads = [];
  function responses(...results) {
    reads.length = 0;
    global.fetch = async (url, init) => {
      reads.push({ url, init });
      const result = results.shift();
      if (result instanceof Error) throw result;
      return typeof result === "number" ? new Response("private error", { status: result }) : Response.json(result);
    };
  }
  for (const [sort, first] of [
    ["wins", board("rank", [row])], ["win_pct", board("win_pct", [row])],
    ["rating", 503], ["gain", new TypeError("connection lost")], ["matches", 502],
  ]) {
    responses(first, board(sort, [{ ...row, rank: 7, stat_place: 1 }]));
    markup = await render({ sort, season: "2026" });
    assert.equal(reads.length, 2, sort);
    assert.equal(reads[0].url, reads[1].url);
    assert.equal(new URL(reads[1].url).searchParams.get("sort"), sort);
    assert.equal(reads[1].init.cache, "no-store");
    assert.ok(reads[1].init.signal, "A separate fetch signal bypasses request memoization");
    assert.deepEqual(ranks(markup), ["#1"]);
    assert.ok(podiumPart(markup).includes(`data-stat="${sort}"`));
  }
  responses(board("wins", [{ ...row, matches_played: 0, wins: 0, losses: 0 }]));
  assert.deepEqual(ranks(await render({ sort: "wins" })), ["—"]);
  assert.equal(reads.length, 1, "Missing games are not a stale ranking");
  responses(board("rating", [{ ...row, stat_place: 1 }]));
  assert.deepEqual(ranks(await render({ sort: "rating" })), ["#1"]);
  assert.equal(reads.length, 1);
  responses(board("rank", [row]), board("rank", [row]));
  markup = await render({ sort: "wins", league: "Mixed doubles", status: "all", season: "2026",
    player: "15", q: "A & B", page: "2", per_page: "10" });
  assert.equal(reads.length, 2, "Stop after one fresh read");
  assert.doesNotMatch(markup, /data-testid="leaderboard-table"|aria-current="page">Standings/);
  const retry = new URL(markup.match(/href="([^"]+)">Retry leaderboards<\/a>/)[1].replaceAll("&amp;", "&"), "https://fixture.test");
  assert.deepEqual(Object.fromEntries(retry.searchParams), {
    league: "Mixed doubles", status: "all", sort: "wins", q: "A & B", player: "15",
    season: "2026", page: "2", per_page: "10",
  });
  assert.match(sortNav(markup), /aria-current="page">Wins/);
  for (const status of [403, 404, 422, 429, 503]) {
    responses(status, status);
    markup = await render({ sort: "rating" });
    assert.equal(reads.length, status === 503 ? 2 : 1);
    assert.match(markup, /data-testid="leaderboard-error-state"/);
    assert.deepEqual(sortLinks(markup), ratingSorts);
    assert.match(sortNav(markup), /aria-current="page">Rating/);
    assert.doesNotMatch(markup, /private error/);
  }
  console.log("Overall leaderboard: 20 grouped choices, season winner cards and links, persisted card depth/minimums, generic metrics, independent Overall card visibility, preserved table/league display controls, card order, season validation and draft/publish isolation passed.");
})().catch(error => { console.error(error); process.exitCode = 1; });
