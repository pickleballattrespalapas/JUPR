/* Real Next UI -> FastAPI -> persisted test session -> World Cup qualifiers and final scores.
 * Uses the existing loopback-only API fixture, with no pre-created sessions.
 * GENERATOR_BROWSER_PYTHON must include the Python test dependencies + uvicorn.
 * Real authentication, remote databases, and external side effects are excluded.
 */
const { spawn } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

const webRoot = path.resolve(__dirname, "..");
const root = path.resolve(webRoot, "../..");
const webPort = process.env.GENERATOR_BROWSER_WEB_PORT || "3067";
const apiPort = process.env.GENERATOR_BROWSER_API_PORT || "8067";
const webOrigin = `http://127.0.0.1:${webPort}`;
const apiOrigin = `http://127.0.0.1:${apiPort}`;
const output = process.env.GENERATOR_BROWSER_ARTIFACTS || fs.mkdtempSync(path.join(os.tmpdir(), "world-cup-browser-"));
fs.mkdirSync(output, { recursive: true });
const logs = [];
const env = { ...process.env, VERCEL_ENV: "development", JUPR_API_BASE_URL: apiOrigin,
  NEXT_PUBLIC_JUPR_API_BASE_URL: apiOrigin, NEXT_PUBLIC_JUPR_ENV: "staging", GENERATOR_BROWSER_WEB_PORT: webPort };
function start(cmd, args, cwd) {
  const child = spawn(cmd, args, { cwd, env, stdio: ["ignore", "pipe", "pipe"] });
  child.stdout.on("data", data => logs.push(String(data)));
  child.stderr.on("data", data => logs.push(String(data)));
  child.on("error", error => { child.startupError = error; });
  return child;
}
async function ready(url, children) {
  for (let i = 0; i < 120; i++) {
    for (const child of children) if (child.startupError || child.exitCode !== null) throw child.startupError || Error(`Server exited: ${child.exitCode}`);
    try { if ((await fetch(url)).ok) return; } catch {}
    await new Promise(resolve => setTimeout(resolve, 500));
  }
  throw Error(`Test server did not start: ${url}`);
}
async function clickRequest(page, label, suffix, method = "POST") {
  const response = page.waitForResponse(r => r.url().startsWith(apiOrigin) && r.url().endsWith(suffix) && r.request().method() === method);
  await page.getByRole("button", { name: label, exact: true }).click();
  const result = await response;
  const body = await result.json();
  assert(result.ok(), `${suffix}: ${result.status()} ${JSON.stringify(body)}`);
  return body;
}
async function scoreGame(page, pool, game, points) {
  const panel = page.getByRole("region", {name:pool.label, exact:true});
  const name = "Round " + game.round + " Court " + game.court;
  const a = panel.getByLabel(name + " side A score", {exact:true});
  const b = panel.getByLabel(name + " side B score", {exact:true});
  await a.fill("11");
  await b.fill(String(points));
  const response = page.waitForResponse(r => r.url().endsWith("/pools/" + pool.key + "/scores") && r.request().method() === "PATCH");
  await panel.locator("form").filter({has:page.getByLabel(name + " side A score", {exact:true})}).getByRole("button", {name:"Save score", exact:true}).click();
  const result = await response;
  assert(result.ok(), "Save failed for " + name + " · " + result.status());
  await a.waitFor({state:"detached"});
  return (await result.json()).pool;
}

async function delegate(page, pool, context, output) {
  const panel = page.getByRole("region", {name: pool.label, exact:true});
  await panel.getByText("Assign pool manager").click();
  const player = panel.getByRole("combobox", {name:pool.label + " manager"});
  assert.equal(await player.locator("option").count(), pool.players.length + 1);
  await player.selectOption(pool.players[0].id);
  await panel.getByRole("button", {name:"Create private link"}).click();
  const input = panel.getByLabel("Private link for " + pool.label);
  await input.waitFor();
  const url = await input.inputValue();
  assert(url.includes("#manage="));
  await panel.getByText("Show private QR code").click();
  await panel.getByRole("img", {name:pool.label + " private manager QR code"}).waitFor();
  await panel.getByText("Manager · " + pool.players[0].name, {exact:true}).click();
  const manager = await (await context()).newPage();
  manager.setDefaultTimeout(25000);
  await manager.setViewportSize({width:390,height:844});
  await manager.goto(url);
  await manager.getByText("Pool manager · " + pool.players[0].name, {exact:true}).waitFor();
  assert(!manager.url().includes("#manage="));
  await manager.reload();
  await manager.getByRole("button", {name:"Announce matchups"}).click();
  await manager.getByText(/Court 1\..*versus/).waitFor();
  if (pool.games[0].byes?.length) await manager.getByText(/versus.*sits out\./).waitFor();
  assert.equal(await manager.getByText("Pool B", {exact:true}).count(),0);
  assert.equal(await manager.getByRole("button", {name:"Assign pool manager"}).count(),0);
  assert.equal(await manager.getByRole("link", {name:"Standings",exact:true}).count(),0);
  assert(await manager.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1), "Manager fits phone");
  await manager.getByRole("region", {name:pool.label,exact:true}).screenshot({path:path.join(output,"pool-manager.png")});
  return manager;
}

(async () => {
  const api = start(process.env.GENERATOR_BROWSER_PYTHON || "python3",
    ["-m", "uvicorn", "round_robin_hub_api:app", "--app-dir", path.join(root, "tests/e2e"), "--host", "127.0.0.1", "--port", apiPort], root);
  const next = start(process.execPath, [require.resolve("next/dist/bin/next"), "dev", "--webpack", "--hostname", "127.0.0.1", "--port", webPort], webRoot);
  let browser;
  try {
    await ready(`${apiOrigin}/fixture-result`, [api, next]);
    assert.equal((await (await fetch(`${apiOrigin}/fixture-result`)).json()).sessions.length, 0);
    await ready(`${webOrigin}/clubs/test/round-robin-generator`, [api, next]);
    browser = await chromium.launch({ headless: true, args: ["--no-sandbox", "--disable-dev-shm-usage", ...JSON.parse(process.env.GENERATOR_BROWSER_ARGS || "[]")],
      ...(process.env.GENERATOR_BROWSER_EXECUTABLE ? { executablePath: process.env.GENERATOR_BROWSER_EXECUTABLE } : {}) });
    const errors = [];
    async function context() {
      const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 } });
      await ctx.route("**/*", route => ["127.0.0.1", "localhost"].includes(new URL(route.request().url()).hostname) ? route.continue() : route.abort());
      ctx.on("page", page => page.on("pageerror", error => errors.push(error.message)));
      return ctx;
    }
    for (const [count, size, staff, manual] of [[10, 5, true, false], [10, 5, true, true], [12, 4, false, false], [16, 8, true, true], [16, 4, true, false]]) {
      const ctx = await context();
      if (staff) {
        await ctx.addCookies([{ name: "jupr_admin_workspace_v1", value: encodeURIComponent(JSON.stringify({ clubId: "club", clubSlug: "test" })), url: webOrigin }]);
        await ctx.addInitScript(origin => {
          if (window.location.origin !== origin) return;
          localStorage.setItem("jupr_admin_session_v1", JSON.stringify({
            access_token: "local-reviewer", expires_at: Date.now() + 3600000,
            user: { id: "local-reviewer", email: "reviewer@example.invalid" },
            capabilities: { authorized: true, user: { email: "reviewer@example.invalid" }, assignments: [{ club_id: "club", role: "administrator", permissions: ["enter_scores", "manage_players"] }] }
          }));
        }, webOrigin);
      }
      const page = await ctx.newPage();
      page.setDefaultTimeout(30000);
      const title = "World Cup " + count + " in pools of " + size;
      const hydrated = page.waitForResponse(r => r.url().includes("/play-generators/sessions?") && r.request().method() === "GET");
      await page.goto(webOrigin + (staff ? "/admin" : "/clubs/test") + "/round-robin-generator");
      await hydrated;
      await page.getByLabel("Event format", { exact: true }).selectOption("world_cup");
      await page.getByText("World Cup format", {exact:true}).waitFor();
      await page.getByLabel("Session title", { exact: true }).fill(title);
      await page.getByRole("combobox", { name: /^Number of players/ }).selectOption(String(count));
      if (staff) await page.getByRole("combobox", { name: /^Opening pools/ }).selectOption(String(size));
      if (count === 10) {
        const championship = page.getByRole("combobox", { name: /^Championship pool/ });
        assert.equal(await championship.inputValue(), "5");
        await championship.selectOption("4");
        await page.getByText(/7 games for finalists, 10 for everyone else/).waitFor();
        if (!manual) await championship.selectOption("5");
      }
      await page.getByRole("textbox", { name: /^Players \(/ }).fill(Array.from({length:count}, (_,i) => "Player " + (i+1)).join("\n"));
      const preview = (await clickRequest(page, "Preview matchups", "/preview")).preview;
      assert.equal(preview.worldCup.openingPools.length, count / size);
      await page.reload();
      await page.getByText("Pool A", { exact: true }).first().waitFor();
      await page.screenshot({ path: path.join(output, count + "-" + size + "-draw.png"), fullPage: true });
      let session = (await clickRequest(page, "Start unrated session", "/sessions")).session;
      await page.waitForURL(/\/rounds\/1(?:#.*)?$/);
      let finalStarted = false;
      let manager;
      for (const phase of ["pool","final"]) {
        const number = preview.rounds.length;
        const pools = session.world_cup.pools;
        const board = page.getByRole("region", {name: "World Cup standings", exact: true});
        const cards = page.getByRole("region", {name:"World Cup pools", exact:true});
        await cards.waitFor();
        assert.equal(await page.getByRole("heading", {name:"Round schedule"}).count(), 0);
        assert.equal(await page.getByRole("button", {name:"Next scheduled round"}).count(), 0);
        assert.equal(await cards.getByRole("link", {name:"Review final pools",exact:true}).count(),0);
        assert.equal(await cards.getByRole("button",{name:"Announce matchups"}).count(),pools.length);
        if (phase === "pool") {
          await cards.screenshot({path:path.join(output, count+"-"+size+"-pools.png")});
          if (staff && (size === 4 || (size === 5 && !manual))) manager = await delegate(page, pools[0], context, output);
        } else if (manager) {
          await manager.reload(); // Auto-refresh may already have retired the link.
          await manager.getByText(/link is no longer active/).waitFor();
          await manager.context().close();
          manager = null;
        }
        for (const pool of pools) {
          const active = manager && pool.key === "pool-1" ? manager : page;
          for (const game of pool.games) {
            const n = (phase === "pool" ? 0 : number) + game.round;
            if (game.byes?.length) {
              await active.getByRole("region", {name:pool.label, exact:true}).locator("form").getByText("Sitting out · " + game.byes.join(" and ")).waitFor();
            }
            const i = game.court-1;
            await scoreGame(active, pool, game, staff ? (n+i)%10 : n < 4 && i < 2 ? n : n+i);
          }
          if (active !== page) {
            // Other courts can type while the organizer's board picks up reported scores.
            const draft = cards.getByLabel("Round 1 Court 2 side A score", {exact:true});
            await draft.fill("11");
            await cards.getByRole("region",{name:pool.label, exact:true}).getByText("Pool complete").waitFor();
            await cards.getByRole("region",{name:"Pool B",exact:true}).getByText("0 of " + pools[1].games.length + " scored").waitFor();
            assert.equal(await draft.inputValue(), "11");
            await cards.screenshot({path:path.join(output,"one-pool-complete.png")});
          }
        }
        const load = page.waitForResponse(r => r.url().startsWith(apiOrigin) && r.url().endsWith("/sessions/" + session.session_key) && r.request().method() === "GET");
        await cards.getByRole("link", {name: phase === "pool" ? "Review final pools" : "Review World Cup results", exact:true}).click();
        await board.waitFor();
        session = (await (await load).json()).session;
        assert(session.world_cup.stageScored);
        assert.equal(await page.getByRole("button", {name:"Finish session", exact:true}).count(),0);
        if (!staff) await page.setViewportSize({ width: 390, height: 844 });
        while (session.world_cup.ties.length) {
          for (const tie of session.world_cup.ties) {
            const panel = board.getByRole("region", { name: tie.label + " tie", exact: true });
            for (const player of tie.players.toReversed()) await panel.getByRole("button", { name: player.name, exact: true }).click();
          }
          session = (await clickRequest(page,"Confirm tie order","/advance")).session;
        }
        if (!finalStarted) {
          if (count === 10) {
            const field = board.getByRole("combobox", { name: /^Championship pool/ });
            assert.equal(await field.inputValue(), manual ? "4" : "5");
            await field.selectOption(manual ? "5" : "4");
            session = (await clickRequest(page, "Update proposed pools", "/advance")).session;
            assert.deepEqual(session.world_cup.finalSizes, manual ? [5,5] : [4,6]);
            assert.deepEqual(session.world_cup.projected[0].rows.map(r => r.place), manual ? [1,1,2,2,3] : [1,1,2,2]);
          }
          if (!staff) {
            assert.equal(await board.getByRole("button", {name: "Advance manually"}).count(), 0);
            for (const size of [8,4]) {
              await board.getByText("Change final pool sizes").click();
              await board.getByRole("combobox", { name: /^Championship pool/ }).selectOption(String(size));
              session = (await clickRequest(page, "Update proposed pools", "/advance")).session;
              assert.equal(session.world_cup.projected[0].rows.length, size);
              await board.getByRole("button", { name: "Confirm pools and start finals" }).waitFor();
            }
            await board.getByText("Wild card").waitFor();
          }
          const expected = session.world_cup.projected.map(pool => pool.rows.map(row => row.participantId));
          if (staff) {
            await board.getByRole("button", {name:"Advance manually"}).waitFor();
            assert.equal(await board.getByRole("button", {name:"Confirm pools and start finals"}).count(), 0);
            if (manual) {
              await page.setViewportSize({ width: 390, height: 844 });
              await board.getByRole("button", {name:"Advance manually"}).click();
              const [first, second] = [expected[0][0], expected[1][0]];
              async function swap() {
                await board.getByRole("combobox", {name:"First player"}).selectOption(first);
                assert(await board.getByRole("button", {name:"Confirm manual pools and start finals"}).isDisabled());
                await board.getByRole("combobox", {name:"Swap with"}).selectOption(second);
                await board.getByRole("button", {name:"Swap players"}).click();
                await board.getByText("PCS recommended Championship", {exact:true}).waitFor();
              }
              await swap();
              await board.getByRole("button", {name:"Restore recommendations"}).click();
              assert.equal(await board.getByText("PCS recommended Championship", {exact:true}).count(), 0);
              await swap();
              expected[0][0] = second;
              expected[1][0] = first;
            } else {
              await board.getByRole("button", {name:"Advance automatically"}).click();
            }
          }
          await board.screenshot({path:path.join(output, count+"-"+size+"-review.png")});
          assert(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1), "Review fits display");
          session = (await clickRequest(page, manual ? "Confirm manual pools and start finals" : "Confirm pools and start finals", "/advance")).session;
          assert.equal(session.world_cup.phase, "final");
          assert.equal(session.world_cup.advancement, manual ? "manual" : "automatic");
          assert.deepEqual(session.world_cup.finals.map(pool => pool.rows.map(row => row.participantId)), expected);
          assert(session.standings.every(row => row.matches === 0));
          finalStarted = true;
          await page.waitForURL(new RegExp("/rounds/" + (number+1) + "$"));
          await page.reload();
        } else {
          session = (await clickRequest(page, "Finish World Cup", "/advance")).session;
          assert.equal(session.status,"completed");
          if (count === 10) {
            assert.equal(session.total_rounds, manual ? 10 : 14);
            assert.deepEqual(session.standings.map(r => r.matches), manual ? Array(10).fill(4) : [3,3,3,3,6,6,6,6,6,6]);
          }
          assert.equal(session.world_cup.champion, session.standings[0].name);
          await board.getByText("World Cup champion · " + session.standings[0].name).waitFor();
          assert.equal(await page.getByRole("button", {name:"Keep playing", exact:true}).count(),0);
          await board.screenshot({path:path.join(output,count+"-"+size+"-complete.png")});
          if (!staff) {
            const watcher = await (await context()).newPage();
            await watcher.goto(page.url());
            await watcher.getByText("World Cup champion · " + session.standings[0].name).waitFor();
            assert.equal(await watcher.getByRole("button", {name:"Finish World Cup"}).count(),0);
          }
        }
      }
      assert.equal(session.status,"completed");
      console.log("PASS World Cup", count, "players", session.total_rounds, "rounds", staff ? "admin" : "public and spectator");
      await ctx.close();
    }
    assert.deepEqual(errors, []);
  } catch (error) {
    console.error(error.stack || error);
    if (browser) for (const ctx of browser.contexts()) for (const page of ctx.pages()) {
      console.error((await page.locator("body").innerText()).slice(0, 4000));
      await page.screenshot({ path: path.join(output, `failure-${Date.now()}.png`), fullPage: true }).catch(() => {});
    }
    console.error(logs.slice(-30).join("").slice(-8000));
    process.exitCode = 1;
  } finally {
    fs.writeFileSync(path.join(output, "servers.log"), logs.join(""));
    if (browser) await browser.close();
    next.kill("SIGTERM"); api.kill("SIGTERM");
  }
})();
