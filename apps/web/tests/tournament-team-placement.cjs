const assert = require("node:assert/strict");
const fs = require("node:fs");
const Module = require("node:module");
const path = require("node:path");
const React = require("react");
const { act, create } = require("react-test-renderer");
const ts = require("typescript");
function load(relative, overrides = {}) {
  const filename = path.resolve(__dirname, "..", relative);
  const compiled = new Module(filename, module);
  compiled.filename = filename;
  compiled.paths = Module._nodeModulePaths(path.dirname(filename));
  const original = compiled.require.bind(compiled);
  compiled.require = name => {
    if (name.endsWith(".css")) return {};
    if (overrides[name]) return { __esModule: true, ...overrides[name] };
    if (name.startsWith("@/")) return load(name.slice(2) + ".ts");
    return original(name);
  };
  compiled._compile(ts.transpileModule(fs.readFileSync(filename, "utf8"), {
    compilerOptions: { esModuleInterop: true, jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 }
  }).outputText, filename);
  return compiled.exports;
}
const { playersNeedingTeam, teamOpeningsLabel } = load("lib/tournamentTeamPlacement.ts");
assert.equal(teamOpeningsLabel(["WOMAN_2"]), "1 woman");
assert.equal(teamOpeningsLabel(["MAN_1", "WOMAN_1", "WOMAN_2"]), "1 man and 2 women");
const ids = snapshot => playersNeedingTeam(snapshot, "e1").map(row => row.id);
const registration = (id, extra = {}) => ({ id, email: `${id}@example.invalid`, status: "CONFIRMED", ...extra });
const playerIds = ["solo", "assigned", "invited", "captain", "declined", "removed", "other-division", "cancelled", "cancelled-selection", "inactive-selection"];
const snapshot = {
  registrations: playerIds.map(id => registration(id)),
  selections: playerIds.map(id => ({ registration_id: id, event_option_id: id === "other-division" ? "e2" : "e1" })),
  teams: [{ id: "t1", event_option_id: "e1", status: "CONFIRMED", captain_registration_id: "captain" }],
  members: [
    { team_id: "t1", registration_id: "assigned", status: "ACCEPTED" },
    { team_id: "t1", invited_email: " INVITED@example.invalid ", status: "INVITED" },
    { team_id: "t1", registration_id: "declined", status: "DECLINED" },
    { team_id: "t1", registration_id: "removed", status: "REMOVED" },
  ],
};
snapshot.registrations.find(row => row.id === "cancelled").status = "CANCELLED";
snapshot.selections.find(row => row.registration_id === "cancelled-selection").status = "CANCELLED";
snapshot.selections.find(row => row.registration_id === "inactive-selection").is_active = false;
assert.deepEqual(ids(snapshot), ["solo", "declined", "removed"]);
assert.deepEqual(playersNeedingTeam(snapshot, "e2").map(row => row.id), ["other-division"]);
snapshot.members.push({ team_id: "t1", registration_id: "solo", status: "ACCEPTED" });
assert.deepEqual(ids(snapshot), ["declined", "removed"], "Assignment removes the individual from the pool");
snapshot.members.pop();
snapshot.members.push({ team_id: "t1", registration_id: "different-id", invited_email: "solo@example.invalid", status: "INVITED" });
assert.ok(ids(snapshot).includes("solo"), "Email must not override a different registration link");
snapshot.teams[0].status = "WITHDRAWN";
assert.deepEqual(ids(snapshot), ["solo", "assigned", "invited", "captain", "declined", "removed"]);
assert.deepEqual(playersNeedingTeam(null, "e1"), []);
assert.deepEqual(playersNeedingTeam(snapshot, ""), []);

const eligibility = load("lib/tournamentRegistrationEligibility.ts");
const card = load("components/tournaments/FourPlayerTeamRegistrationCard.tsx", { "@/lib/tournamentRegistrationEligibility": eligibility });
const Recovery = load("app/clubs/[clubSlug]/tournament-registration/confirmation/FourPlayerTeamSetupRecovery.tsx", {
  "@/components/tournaments/FourPlayerTeamRegistrationCard": card,
  "@/lib/tournamentRegistrationEligibility": eligibility,
  "@/lib/tournamentTeamCompetitionApi": { createPublicFourPlayerTeam: () => assert.fail("rendering cannot write"), recoverPublicFourPlayerTeamSetup: () => assert.fail("rendering cannot fetch") },
}).default;
const recovery = { tournament: { id: "t1" }, captain: { registration_id: "solo", display_name: "Solo Player", email: "solo@example.invalid", gender: "Men", registration_status: "CONFIRMED" }, events: [{ id: "e1", event_family_label: "Team Tournament", division_name: "Mixed 5.0", setup_state: "SETUP_REQUIRED" }] };
const props = { clubSlug: "fixture", confirmationToken: "fixture-only", initialRecovery: recovery };
let renderer;
act(() => { renderer = create(React.createElement(Recovery, props)); });
assert.equal(renderer.root.findByType("details").props.open, undefined);
assert.equal(renderer.root.findAllByProps({ "data-testid": "team-placement-pending" }).length, 1);
act(() => renderer.unmount());
act(() => { renderer = create(React.createElement(Recovery, { ...props, needsAttention: true })); });
assert.equal(renderer.root.findByType("details").props.open, true, "Failed captain setup remains recoverable");
act(() => renderer.unmount());
recovery.events[0] = { ...recovery.events[0], setup_state: "COMPLETE", team: { id: "t1", name: "Assigned Team", status: "CONFIRMED", members: [{ member_id: "m1", slot: "MAN_2", display_name: "Solo Player", status: "ACCEPTED" }] } };
act(() => { renderer = create(React.createElement(Recovery, props)); });
assert.equal(renderer.root.findAllByType("details").length, 0);
assert.match(JSON.stringify(renderer.toJSON()), /Assigned Team/);
assert.doesNotMatch(JSON.stringify(renderer.toJSON()), /Open the original team invitation/);
assert.equal(renderer.root.findAllByProps({ "data-testid": "team-placement-pending" }).length, 0);
act(() => renderer.unmount());
recovery.events[0].setup_state = "INVITATION_PENDING";
recovery.events[0].team.members[0].status = "INVITED";
act(() => { renderer = create(React.createElement(Recovery, props)); });
assert.match(JSON.stringify(renderer.toJSON()), /Open the original team invitation email/);
assert.equal(renderer.root.findAllByType("details").length, 0);
act(() => renderer.unmount());
console.log("Tournament solo placement and confirmation passed");

async function testPublicTeamRoster() {
  const person = display_name => ({ display_name, skill: 4.1, age_bracket: "60+" });
  const entries = [
    { public_entry_key: "solo", status: "Needs Team", entry_type: "Registration", members: [person("Solo Entrant")] },
    { public_entry_key: "solo2", status: "Needs Team", entry_type: "Registration", members: [person("Another Entrant")] },
    { public_entry_key: "partial", status: "Needs Players", entry_type: "Team", team_name: "Kitchen Crew", open_team_slots: ["WOMAN_2"],
      members: [person("Partial Captain")], invited_team_members: [person("First Guest"), person("Second Guest")] },
    { public_entry_key: "complete", status: "Registered", entry_type: "Team", team_name: "Full House",
      members: ["Jan", "Jerry", "Jo", "Chris"].map(person), invited_team_members: [], combined_rating: 16.4 },
  ].map(row => ({ ...row, event_day_label: "Day 1", event_family: "Team Tournament", division: row.entry_type === "Team" ? "Mixed 4.0" : "Mixed 3.5" }));
  const RosterPage = load("app/clubs/[clubSlug]/tournament-roster/page.tsx", {
    "@/components/PublicClubLink": { default: ({ children, ...props }) => React.createElement("a", props, children) },
    "next/navigation": { redirect: () => assert.fail("Unexpected redirect") },
    "@/components/PublicTournamentSponsors": { default: () => null },
    "@/components/PublicTournamentModuleHeader": { default: () => null },
    "@/lib/tournamentRegistrationApi": { getClubTournamentRoster: async () => ({ data: {
      tournament: { id: "t1", name: "Tournament" }, settings: { registration_slug: "fixture" },
      roster: { registrations_by_event: entries }, summary: { total_registrations: 3, total_players: 3 },
    } }) },
  }).default;
  const render = async filters => {
    const page = await RosterPage({ params: { clubSlug: "fixture" }, searchParams: { tournament: "fixture", ...filters } });
    return require("react-dom/server").renderToStaticMarkup(page);
  };
  const html = await render({});
  const asText = markup => markup.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ");
  const roster = asText(html);
  assert.match(roster, /Mixed 3.5 Individual players Solo Entrant Another Entrant/);
  assert.match(roster, /Mixed 4.0 Kitchen Crew Partial Captain First Guest Second Guest Full House Jan Jerry Jo Chris/);
  assert.equal((html.match(/Individual players/g) || []).length, 1);
  assert.doesNotMatch(html, /name="status"|accepted|invitation|pending|awaiting|registered|needs players|needs a team|spots named|looking for|rating|60\+|registration deadline|player entries|under review/i);
  assert.equal(await render({ status: "Needs a team" }), html, "An old filter cannot reveal private statuses or hide teams");
  const teamOnly = asText(await render({ division: "Mixed 4.0" }));
  assert.match(teamOnly, /Kitchen Crew/);
  assert.doesNotMatch(teamOnly, /Solo Entrant|Individual players/);
  const solos = asText(await render({ division: "Mixed 3.5" }));
  assert.match(solos, /Individual players Solo Entrant Another Entrant/);
  assert.doesNotMatch(solos, /Kitchen Crew|Partial Captain/);
  entries.splice(2);
  const soloDivision = await render({});
  assert.match(soloDivision, /Individual players/);
  assert.doesNotMatch(soloDivision, /Apply filters|Needs a team|Rating|60\+/i);
  console.log("Public team rosters show team and player names, grouped by division.");
}
testPublicTeamRoster().catch(error => { console.error(error); process.exitCode = 1; });
