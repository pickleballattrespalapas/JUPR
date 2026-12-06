const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const ts = require("typescript");
const React = require("react");
const { create, act } = require("react-test-renderer");
global.IS_REACT_ACT_ENVIRONMENT = true;

function load(file, imports = {}) {
  const code = ts.transpileModule(fs.readFileSync(path.join(__dirname, "../app/admin/league-manager/live", file), "utf8"), {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true }
  }).outputText;
  const mod = { exports: {} };
  new Function("require", "module", "exports", code)(name => imports[name] || require(name), mod, mod.exports);
  return mod.exports;
}
const helpers = load("leagueRoundScores.ts");
const review = load("LeagueRoundScoreReview.tsx", { "./leagueRoundScores": helpers });
const corrections = load("leagueScoreCorrection.ts", { "./leagueRoundScores": helpers });
const editor = load("LeagueScoreCorrectionDialog.tsx", {
  "./leagueScoreCorrection": corrections,
  "@/components/interaction/InteractionDialog": { InteractionDialog: ({ title, children, actions }) => React.createElement("dialog", { open: true }, title, children, actions) },
});
const history = load("LeagueSavedRoundScores.tsx", { "./leagueRoundScores": helpers, "./LeagueRoundScoreReview": review, "./LeagueScoreCorrectionDialog": editor });
const players = ["Shannon", "Dana", "Jane", "Suzi", "Shannon"].map((name, index) => ({ id: index + 1, name }));
const game = (key, ids, score, extra = {}) => ({ key, court: 7, gameLabel: key, team1: ids.slice(0, 2).map(id => players[id - 1]), team2: ids.slice(2).map(id => players[id - 1]), scoreT1: score[0], scoreT2: score[1], ...extra });
const games = [game("G1", [1, 2, 3, 4], [11, 4]), game("G2", [1, 3, 2, 4], [11, 8]), game("G3", [1, 4, 2, 3], [9, 11])];
assert.deepEqual(helpers.roundCourtStandings(games).find(row => row.id === 1), { id: 1, name: "Shannon", wins: 2, losses: 1, differential: 8 });
const corrected = games.map(row => row.key === "G3" ? { ...row, scoreT1: 11, scoreT2: 9 } : row);
assert.equal(helpers.roundCourtStandings(corrected).find(row => row.id === 1).wins, 3);
assert.equal(helpers.roundCourtStandings([...corrected, game("unplayed", [1, 5, 2, 3], [null, null], { notPlayed: true })]).find(row => row.id === 5).wins, 0, "Distinct player IDs remain separate even with the same display name");

const savedRound = { round_number: 1, status: "submitted", score_readback_status: "current", matches_json: [{ court: 7, t1_p1: 1, t1_p2: 4, t2_p1: 2, t2_p2: 3, score_t1: 11, score_t2: 9, official_match_id: 103, official_row_version: 4, context_id: "ctx", score_corrected: true }] };
const mapped = helpers.savedRoundScoreGames(savedRound, new Map(players.map(player => [player.id, player.name])));
assert.equal(helpers.isOfficialScoreGame(mapped[0]), true);
assert.equal(mapped[0].corrected, true);
assert.equal(mapped[0].officialMatchId, 103);
for (const status of ["snapshot", "unavailable", undefined]) {
  assert.equal(helpers.isOfficialScoreGame(helpers.savedRoundScoreGames({ ...savedRound, score_readback_status: status }, new Map())[0]), false);
}
assert.equal(helpers.isOfficialScoreGame({ ...mapped[0], notPlayed: true }), false);
assert.equal(helpers.isOfficialScoreGame({ ...mapped[0], officialRowVersion: undefined }), false);
const courtGames = games.map((row, index) => ({ ...row, officialMatchId: 101 + index, officialRowVersion: 1 }));
const text = node => node.children.map(child => typeof child === "string" ? child : text(child)).join("");

(async () => {
  let tree, edited;
  await act(async () => { tree = create(React.createElement(review.LeagueRoundScoreReview, { games: [...games, game("other", [5, 2, 3, 4], [11, 3], { court: 8 })], onEdit: row => { edited = row; } })); });
  await act(async () => tree.root.findByProps({ type: "search" }).props.onChange({ target: { value: "Jane" } }));
  await act(async () => tree.root.findByProps({ "aria-label": "Filter scores by court" }).props.onChange({ target: { value: "7" } }));
  const table = tree.root.findByType("table");
  assert.match(text(table), /Shannon2–1\+8/, "Filtering games must not truncate the full-round records");
  const edit = tree.root.findAllByType("button").find(node => text(node) === "Edit this game");
  await act(async () => edit.props.onClick());
  assert.equal(edited.key, "G1");
  await act(async () => tree.unmount());

  const findButton = label => tree.root.findAllByType("button").find(node => text(node) === label);
  await act(async () => { tree = create(React.createElement(review.LeagueRoundScoreReview, {
    games: [...courtGames, { ...courtGames[0], key: "other", court: 8, officialMatchId: 104 }], onCorrect: rows => { edited = rows; }
  })); });
  await act(async () => tree.root.findByProps({ type: "search" }).props.onChange({ target: { value: "Shannon" } }));
  await act(async () => findButton("Correct this court’s scores").props.onClick());
  assert.deepEqual(edited.map(row => row.officialMatchId), [101, 102, 103]);
  assert.equal(tree.root.findAllByType("a").length, 0);
  await act(async () => tree.unmount());

  let refreshed = 0, saved;
  await act(async () => { tree = create(React.createElement(history.LeagueSavedRoundScores, {
    rounds: [savedRound, { ...savedRound, round_number: 2, operation_key: "applied" }],
    playerNames: new Map(players.map(player => [player.id, player.name])), busy: false, onBoard: true, recoveryKey: "test-round", onPendingRound() {},
    onRefresh: () => { refreshed++; }, onSave: async (round, changes) => { saved = { round, changes }; return "Board updated."; },
  })); });
  await act(async () => findButton("Correct a published score").props.onClick());
  assert.equal(refreshed, 1, "Opening the board's correction control requests fresh official scores");
  await act(async () => tree.root.findAllByType("select")[0].props.onChange({ target: { value: "1" } }));
  await act(async () => findButton("Correct this score").props.onClick());
  const fields = tree.root.findByType("dialog").findAllByType("input");
  assert.deepEqual(fields.map(field => field.props.value), ["11", "9"]);
  assert.equal(findButton("Save correction").props.disabled, true, "Do not submit an unchanged score");
  for (const invalid of ["9", "", "-1", "2.5"]) {
    await act(async () => fields[0].props.onChange({ target: { value: invalid } }));
    assert.equal(findButton("Save correction").props.disabled, true);
  }
  await act(async () => fields[0].props.onChange({ target: { value: "11" } }));
  await act(async () => findButton("Swap scores").props.onClick());
  await act(async () => findButton("Save correction").props.onClick());
  assert.equal(saved.round, 1);
  assert.deepEqual(saved.changes.map(({ game, scoreT1, scoreT2 }) => [game.officialMatchId, scoreT1, scoreT2]), [[103, 9, 11]]);
  assert.equal(tree.root.findAllByType("dialog").length, 0);
  assert.equal(findButton("Correct a published score").props["aria-expanded"], false);
  assert.match(text(tree.root), /Board updated/);
  await act(async () => tree.unmount());

  // The editor can be dismissed or reloaded after a lost save response.
  const tab = new Map();
  global.sessionStorage = { getItem: key => tab.get(key) ?? null, setItem: (key, value) => tab.set(key, value), removeItem: key => tab.delete(key) };
  let busyRound, attempts = [];
  const recoverableProps = { rounds: [savedRound], playerNames: new Map(), busy: false, onBoard: true, recoveryKey: "fixture",
    onRefresh() {}, onPendingRound: value => { busyRound = value; },
    onSave: async (round, changes, attempt, retain) => {
      attempts.push(attempt.source);
      if (attempt.sent) return "Correction verified.";
      attempt.sent = true; retain(); throw new TypeError("Connection interrupted");
    },
  };
  await act(async () => { tree = create(React.createElement(history.LeagueSavedRoundScores, recoverableProps)); });
  await act(async () => findButton("Correct a published score").props.onClick());
  await act(async () => findButton("Correct this score").props.onClick());
  await act(async () => findButton("Swap scores").props.onClick());
  await act(async () => findButton("Save correction").props.onClick());
  assert.equal(busyRound, 1);
  assert.ok(tab.has("fixture"));
  await act(async () => findButton("Return to session").props.onClick());
  await act(async () => tree.unmount());
  await act(async () => { tree = create(React.createElement(history.LeagueSavedRoundScores, recoverableProps)); });
  await act(async () => findButton("Check saved correction for Round 1, Court 7").props.onClick());
  assert.deepEqual(tree.root.findByType("dialog").findAllByType("input").map(field => field.props.value), ["9", "11"]);
  await act(async () => findButton("Check saved correction").props.onClick());
  assert.equal(attempts.length, 2);
  assert.equal(attempts[0], attempts[1]);
  assert.equal(busyRound, null);
  assert.equal(tab.size, 0);
  await act(async () => tree.unmount());

  const changes = [{ game: courtGames[0], scoreT1: 4, scoreT2: 11 }];
  const revised = [{ ...courtGames[0], scoreT1: 4, scoreT2: 11, officialRowVersion: 2 }, ...courtGames.slice(1)];
  let current = courtGames;
  let attempt = { source: "next_league_live_score:fixture" };
  let writes = 0, recoveries = 0, checks = 0;
  const transaction = request => corrections.saveLeagueScoreCorrection({
    clubId: "club", changes, attempt, readGames: async () => current, request, checkSession() {}, onWriting() {},
  });
  const uncertainRequest = async (url, options = {}) => {
    if (options.method === "PATCH") {
      writes++; current = revised;
      assert.deepEqual(JSON.parse(options.body).patches, [{ id: 101, score_t1: 4, score_t2: 11 }]);
      throw new TypeError("Connection lost after commit");
    }
    if (url.includes("limit=1")) return { recent_edit_operations: [
      { source: "other", id: "unrelated", status: "pending_replay" },
      { source: attempt.source, id: "our-edit", status: "recovery_required" },
    ] };
    assert.match(url, /edits\/our-edit\/recover$/);
    recoveries++;
    return { ok: true, operation_id: "our-edit", operation_status: "succeeded" };
  };
  await assert.rejects(transaction(uncertainRequest), /Connection lost/);
  await transaction(uncertainRequest);
  assert.equal(writes, 1);
  assert.equal(recoveries, 1);
  await transaction(async () => { checks++; });
  assert.equal(checks, 0, "Readback retry after a confirmed receipt sends no more writes");
  attempt = { source: "new" };
  await assert.rejects(transaction(() => { throw Error("Unexpected write"); }), /official game changed/);
  console.log("League round score review, inline corrections, scoped court edits and exact-operation recovery passed.");
})().catch(error => { console.error(error); process.exitCode = 1; });
