const assert = require("node:assert/strict");
const fs = require("node:fs");
const ts = require("typescript");
const React = require("react");
const { act, create } = require("react-test-renderer");
global.IS_REACT_ACT_ENVIRONMENT = true;
function load(path, deps = {}) {
  const compiled = ts.transpileModule(fs.readFileSync(path, "utf8"), {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX },
  });
  const mod = { exports: {} };
  new Function("require", "module", "exports", compiled.outputText)(name => deps[name] || require(name), mod, mod.exports);
  return mod.exports;
}
const helpers = load("lib/courtReserveLevels.ts", { "./courtReserveRosterImport": load("lib/courtReserveRosterImport.ts") });
const player = {id:1,name:"Ana Díaz",current:3.93,peak:4.03,peak_date:"2026-09-17",games:7,level:"4.0-4.24",protected:true,flags:[]};
const report = {period:{start_date:"2026-09-15",end_date:"2026-12-23"},season_start:"2026-09-15",
  levels:["3.75-3.99","4.0-4.24","4.25-4.49"],rows:[player,
    {...player,id:2,name:"Casey",peak:3.9998,current:3.9998,level:"3.75-3.99",protected:false},
    {...player,id:3,name:"Jordan",games:0,peak:null,level:null,protected:false,flags:["No rated doubles in period"]}]};
const compare = cells => helpers.compareLevels(report,"Full Name\tJUPR\n"+cells);
const c = compare("Ana Diaz (P)\t3.75–3.99\nCasey\t4.25-4.49\nUnlisted\t");
assert.equal(c.checks.get(1).update,true);
assert.equal(c.checks.get(2).verify,true);
assert.equal(c.checks.get(2).update,false);
assert.deepEqual(c.unmatched,["Unlisted"]);
assert.equal(helpers.suggestedCheck(report.rows[2],c).verify,true);
assert.equal(compare("Ana Díaz\t\nAna Diaz\t3.75-3.99").checks.get(1).verify,true);
assert.equal(compare("Ana Diaz\t3.5").checks.get(1).verify,true);
assert.equal(compare("Ana Diaz\t4.0-4.24").checks.get(1).update,false);
assert.equal(helpers.compareLevels(report,"First Name\tLast Name\tJUPR\nAna\tDiaz\t").checks.get(1).note,"Set level");
assert.throws(()=>compare("Ana Diaz"),/missing/);
assert.throws(()=>helpers.compareLevels(report,"Full Name\tDUPR\nCasey\t4.0"),/column headings/);
assert.match(helpers.levelCsv(report,[{...player,name:'=TEST("A")'}],c), /"'=TEST\(""A""\)"/);

let session = { accessToken:"token" };
let calls = [];
global.fetch = async (url, opts) => {
  calls.push(url);
  assert.equal(opts.headers.Authorization,"Bearer token");
  assert.equal(opts.method || "GET","GET");
  return { ok:true,json:async()=>report };
};
const Page = load("app/admin/players/courtreserve-levels/LevelReview.tsx", {
  "next/link":{default:"a"}, "@/lib/useAdminSession":{useAdminSession:()=>session},
  "@/lib/useAuthenticatedAutoLoad":load("lib/useAuthenticatedAutoLoad.ts"),"@/lib/playerSearch":load("lib/playerSearch.ts"),
  "@/lib/courtReserveLevels":helpers, "./levels.module.css":{default:{}}
}).default;
const props={ apiBase:"https://api.invalid",clubId:"tres_palapas" };
const text = n=>typeof n==="string" ? n : (n.children||[]).map(text).join("");
(async()=>{
  let tree;
  await act(async()=>{ tree=create(React.createElement(Page,props)); });
  assert.deepEqual(calls,["https://api.invalid/admin/clubs/tres_palapas/players/editor/courtreserve-levels"]);
  const rendered=()=>text(tree.root);
  const button=label=>tree.root.findAllByType("button").find(node=>text(node).includes(label));
  assert.match(rendered(),/Ana Díaz/);assert.match(rendered(),/< 4.000/);assert.doesNotMatch(rendered(),/Jordan/);
  await act(async()=>button("Higher level retained").props.onClick());
  assert.doesNotMatch(rendered(),/Casey/);
  await act(async()=>button("No rated games").props.onClick());
  assert.match(rendered(),/Jordan/);
  await act(async()=>tree.root.findByType("textarea").props.onChange({target:{value:"Name\tJUPR\nAna Diaz\t"}}));
  await act(async()=>button("Compare levels").props.onClick());
  assert.match(rendered(),/Set level/);assert.doesNotMatch(rendered(),/Casey/);
  assert.equal(calls.length,1,"no network request for pasted data");
  session={accessToken:""};
  await act(async()=>tree.update(React.createElement(Page,props)));
  assert.doesNotMatch(rendered(),/Ana/);
  await act(async()=>tree.unmount());
  console.log("CourtReserve level review passed");
})().catch(e=>{ console.error(e);process.exitCode=1; });
