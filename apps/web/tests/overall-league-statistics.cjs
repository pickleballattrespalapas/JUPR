const assert = require("node:assert/strict");
const fs = require("node:fs");
const ts = require("typescript");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");

const { outputText } = ts.transpileModule(fs.readFileSync("components/LeaguePlayerRoster.tsx", "utf8"), {
  compilerOptions: {
    module: ts.ModuleKind.CommonJS,
    jsx: ts.JsxEmit.ReactJSX,
    esModuleInterop: true,
    target: ts.ScriptTarget.ES2022,
  },
});
const roster = { exports: {} };
const deps = (name) => {
  if (name === "@/components/PublicControls") return ({ children }) => children;
  if (name === "@/components/PublicClubLink") return (props) => React.createElement("a", props);
  return require(name);
};
new Function("require", "module", "exports", outputText)(deps, roster, roster.exports);
const standings = [
  { player_id: 1, player_name: "Anna", rank: 2, rating_jupr: 4.7, rating_delta_jupr: null },
  { player_id: 2, player_name: "Zoe", rank: 1, rating_jupr: 3.9, rating_delta_jupr: 0.075 },
];
const render = (league) => renderToStaticMarkup(
  React.createElement(roster.exports.default, { standings, clubSlug: "test", league })
);
const season = { rating_mode: "overall_stats", standings_order: "wins_then_total_points" };
const current = render(season);
assert.ok(current.indexOf("Zoe") < current.indexOf("Anna"));
assert.match(current, /wins, then total points/);
assert.match(current, /Overall rating/);
assert.match(current, /League gain/);
assert.match(current, /Upset wins/);
assert.match(current, /\+0\.075/);
assert.doesNotMatch(current, /League rating|\+0\.000/);
assert.match(render({ ...season, rating_as_of: "last_game" }), /Overall at last game/);
const legacy = render({});
assert.ok(legacy.indexOf("Anna") < legacy.indexOf("Zoe"));
assert.match(legacy, /League rating/);
assert.doesNotMatch(legacy, /League gain|Overall rating/);
console.log("Passed season standings, rating labels and historical view.");
