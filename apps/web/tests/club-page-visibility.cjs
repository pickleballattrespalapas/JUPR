const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), ts = require("typescript");
const React = require("react");
const { act, create } = require("react-test-renderer");
const { renderToStaticMarkup } = require("react-dom/server");
let pathname = "/clubs/alpha";
const initial = {
  schema_version: 1, name: "Alpha", description: "Welcome", location: "Baja",
  visitor_info: "", logo_url: "", accent: "#1d4ed8", visibility: "listed", display: {},
  pages: [
    { slug: "home", title: "Home", in_navigation: true, blocks: [] },
    { slug: "visiting", title: "Visiting", in_navigation: true, blocks: [] },
    { slug: "members", title: "Members", in_navigation: false, blocks: [] },
  ],
};
let site = { club_id: "alpha", slug: "alpha", club_active: true, revision: 1,
  draft: structuredClone(initial), published: structuredClone(initial), published_at: "2026-09-16" };
let publicTrophies = [], trophyRequests = [], trophiesUnavailable = false;
let publicGold = [], goldRequests = [], goldUnavailable = false;
const renderedLinks = [];
const mocks = {
  "next/link": Object.assign(({ children, prefetch, ...props }) => {
    renderedLinks.push({ ...props, prefetch });
    return React.createElement("a", props, children);
  }, { useLinkStatus: () => ({ pending: false }) }),
  "next/navigation": { usePathname: () => pathname, notFound: () => { throw Error("NOT_FOUND"); } },
  "next/headers": { headers: () => new Headers({ "x-pcs-club-path": pathname }) },
  "@/lib/clubSiteServer": {
    getPublicSite: async slug => slug === "alpha" ? { slug, document: structuredClone(site.published) } : null,
    getPublicSiteShell: async slug => slug === "alpha" ? { slug, document: structuredClone(site.published) } : null,
    getClubDirectory: async () => ({ clubs: [{ slug: "alpha" }], total: 1, limit: 100 }),
    publicSiteFetch: async path => {
      if (path.endsWith("/tournament-highlights")) {
        goldRequests.push(path);
        if (goldUnavailable) throw new Error("Tournament highlights unavailable");
        return { highlights: publicGold };
      }
      trophyRequests.push(path);
      if (trophiesUnavailable) throw new Error("Trophy service unavailable");
      return { trophies: publicTrophies };
    },
  },
  "@/lib/useAdminWorkspace": { useAdminWorkspace: () => ({ clubId: "alpha" }) },
  "@/lib/useAdminSession": { useAdminSession: () => ({ loading: false, accessToken: "fixture-token",
    session: { user: { id: "one" }, capabilities: { assignments: [{ club_id: "alpha", role: "administrator" }] } } }) },
  "@/lib/adminAuthClient": { getAdminApiBaseUrl: () => "https://api.test" },
  "@/lib/adminWorkspace": { readBrowserWorkspace: () => ({ clubId: "alpha" }) },
};
const cache = new Map();
function load(file) {
  if (cache.has(file)) return cache.get(file);
  const m = { exports: {} };
  const code = ts.transpileModule(fs.readFileSync(path.join(__dirname, "..", file), "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true },
  }).outputText;
  new Function("require", "module", "exports", code)(name => {
    if (name.endsWith(".css")) return {};
    if (Object.hasOwn(mocks, name)) return mocks[name];
    if (name.startsWith("@/") || name.startsWith(".")) {
      const f = name.startsWith("@/") ? name.slice(2) : path.join(path.dirname(file), name);
      return load(fs.existsSync(path.join(__dirname, "..", f + ".tsx")) ? f + ".tsx" : f + ".ts");
    }
    return require(name);
  }, m, m.exports);
  cache.set(file, m.exports);
  return m.exports;
}
const text = node => typeof node === "string" ? node : (node?.children || []).map(text).join("");
const h = React.createElement;
const html = (Component, props) => renderToStaticMarkup(h(Component, props));
const mutations = [];
global.window = { location: { origin: "https://staging.test" }, addEventListener() {}, removeEventListener() {} };
global.fetch = async (url, options = {}) => {
  assert.ok(url.startsWith("https://api.test/admin/clubs/alpha/site"));
  if (options.method) {
    const body = JSON.parse(options.body);
    assert.equal(body.revision, site.revision);
    assert.equal(options.headers.Authorization, "Bearer fixture-token");
    mutations.push({ url, body });
    if (options.method === "PUT") site.draft = structuredClone(body.document);
    else if (url.endsWith("/publish")) site.published = structuredClone(site.draft);
    site.revision++;
  }
  return { ok: true, status: 200, json: async () => structuredClone(site) };
};

(async () => {
  const { CLUB_LINKS, clubPageSection, publicClubPage, publicClubLinks } = load("lib/clubSite.ts");
  assert.equal(publicClubLinks(initial).length, 11, "Existing documents include Round Robins and hide retired badges");
  assert.ok(publicClubLinks(initial).some(([label, path]) => label === "Round Robins" && path === "round-robins"));
  assert.equal(publicClubPage({ ...initial, page_visibility: { "round-robins": "private" } }, "alpha", "/clubs/alpha/round-robins/session"), false);
  assert.equal(publicClubPage(initial, "alpha", "/clubs/alpha/badge-codex"), false);
  assert.equal(publicClubPage({ ...initial, page_visibility: { "badge-codex": "public" } }, "alpha", "/clubs/alpha/badge-codex?badge=old"), false);
  assert.equal(load("lib/clubSite.ts").visible({ badges: true }, "badges"), false);
  assert.equal(load("lib/clubSite.ts").canLinkClubPage(initial, "alpha", "/clubs/alpha/badge-codex", "/clubs/alpha/badge-codex"), false);
  const doc = { ...initial, page_visibility: { players: "private", tournaments: "private", matches: "private", leagues: "private", play: "private" } };
  for (const [route, section] of [
    ["players/12?source=results", "players"], ["matches/20", "matches"],
    ["tournament-registration/confirmation?id=3", "tournaments"], ["tournaments/past", "tournaments"],
    ["team-leagues/fall", "leagues"], ["league-results", "leagues"], ["challenge-ladder", "leagues"],
    ["round-robin-generator/sessions/abc/rounds/2", "play"], ["live/session", "play"],
    ["pages/members", "pages/members"],
  ]) {
    assert.equal(clubPageSection(`/clubs/alpha/${route}`, "alpha"), section);
    assert.equal(publicClubPage(doc, "alpha", `/clubs/alpha/${route}`), false, route);
  }
  assert.equal(publicClubPage(doc, "alpha", "/clubs/beta/players"), true, "Other clubs keep their own settings");
  assert.equal(publicClubPage(doc, "alpha", "/clubs/alpha/%70layers/12"), false);
  const Header = load("components/ClubSiteHeader.tsx").default;
  const Content = load("components/ClubSiteContent.tsx").default;
  for (const Component of [Header, Content]) {
    const markup = html(Component, { document: doc, slug: "alpha" });
    assert.doesNotMatch(markup, /href="\/clubs\/alpha\/(players|tournaments|matches|leagues|play)"/);
    assert.match(markup, /href="\/clubs\/alpha\/leaderboards"/);
    assert.doesNotMatch(markup, /href="\/clubs\/alpha\/pages\/members"/);
  }
  const Footer = load("components/PublicFooterNav.tsx").default;
  const footer = html(Footer, {});
  assert.doesNotMatch(footer, /href="\/clubs\/alpha\//, "Global footer outside the provider must not advertise private club pages");
  assert.match(footer, /href="\/clubs"/);
  const block = { id: "links", kind: "links", heading: "", text: "", url: "", alt: "", span: 12, align: "left", tone: "plain", padding: "small" };
  const withBlocks = { ...doc, pages: [{ ...doc.pages[0], blocks: [block, { ...block, id: "button", kind: "button", text: "Hidden target", url: "/clubs/alpha/players" }] }] };
  assert.doesNotMatch(html(Content, { document: withBlocks, slug: "alpha" }), /Hidden target|href="\/clubs\/alpha\/players"/);
  assert.doesNotMatch(html(Content, { document: { ...initial, page_visibility: Object.fromEntries(CLUB_LINKS.map(([, key]) => [key, "private"])) }, slug: "alpha" }), /Around the club/);

  const Home = load("app/clubs/[clubSlug]/page.tsx").default;
  const homeHtml = async () => renderToStaticMarkup(await Home({ params: { clubSlug: "alpha" } }));
  const trophy = (id, kind, extra = {}) => ({ id, award_key: kind, recipient_type: "club", division: "3.5",
    title: `Coastal ${kind}`, season_name: "Coastal 2026", earned_at: "2026-09-30T18:00:00Z",
    results_href: "/interclub/coastal/final-results", ...extra });
  publicTrophies = [
    trophy("old", "division_champion", { season_name: "Older season", earned_at: "2025-09-30T18:00:00Z" }),
    trophy("division", "division_champion"), trophy("cup", "club_cup_champion"),
    trophy("division2", "division_champion", { division: "4.0" }),
    trophy("player", "club_cup_champion", { recipient_type: "player", season_name: "Player-only honor" }),
    trophy("participation", "participation", { season_name: "Participation only" }),
    trophy("retired", "club_cup_champion", { season_name: "Replaced champions", earned_at: "2026-10-01T18:00:00Z", is_current_champion: false }),
  ];
  const home = await homeHtml();
  assert.deepEqual(trophyRequests, ["/public/clubs/alpha/trophies"]);
  assert.equal((home.match(/data-home-championship=/g) || []).length, 3);
  assert.match(home, /League Champion.*3\.5 Division Champion.*4\.0 Division Champion/);
  assert.match(home, /href="\/interclub\/coastal\/final-results"/);
  assert.match(home, /View trophy case \(4\)/);
  assert.doesNotMatch(home, /Older season|Player-only honor|Participation only|Replaced champions/);
  site.published.page_visibility = { trophies: "private" };
  assert.doesNotMatch(await homeHtml(), /Club championships|data-home-championship=|View trophy case/);
  assert.equal(trophyRequests.length, 1, "Hidden club trophies are not fetched for the homepage");
  assert.doesNotMatch(html(Content, { document: site.published, slug: "alpha", trophies: publicTrophies }), /Club championships/);
  site.published = structuredClone(initial);
  trophiesUnavailable = true;
  const unavailable = await homeHtml();
  assert.match(unavailable, /Welcome/);
  assert.doesNotMatch(unavailable, /Club championships/);
  trophiesUnavailable = false;
  publicTrophies = [];
  assert.doesNotMatch(await homeHtml(), /Club championships/);

  publicGold = Array.from({ length: 5 }, (_, index) => ({
    id: `gold-${index}`, tournament_name: "Summer Classic", division: `Division ${index + 1}`,
    recipient: index === 0 ? "Alex Ace / Blair Backhand" : `Winner ${index + 1}`,
    players: index === 4 ? ["Casey Counter", "Drew Dink", "Elliot", "Fran"] : [],
    completed_at: "2026-10-02T12:00:00Z", expires_at: "2026-11-02T12:00:00Z",
    results_href: `/clubs/alpha/tournament-results?tournament_id=summer&view=past&tab=completed&draw=${index}`,
  }));
  const goldHome = await homeHtml();
  assert.equal((goldHome.match(/data-home-tournament-gold=/g) || []).length, 5, "Every winning division is shown");
  assert.match(goldHome, /Tournament gold medalists.*Alex Ace \/ Blair Backhand/);
  assert.match(goldHome, /Casey Counter · Drew Dink · Elliot · Fran/);
  assert.match(goldHome, /view=past&amp;tab=completed&amp;draw=4/);
  assert.doesNotMatch(html(Content, { document: initial, slug: "alpha", pageSlug: "visiting", tournamentHighlights: publicGold }), /Tournament gold medalists/);
  site.published.page_visibility = { tournaments: "private" };
  const requestedGold = goldRequests.length;
  assert.doesNotMatch(await homeHtml(), /Tournament gold medalists/);
  assert.equal(goldRequests.length, requestedGold, "Hidden tournament highlights are not fetched");
  assert.doesNotMatch(html(Content, { document: site.published, slug: "alpha", tournamentHighlights: publicGold }), /data-home-tournament-gold/);
  site.published = structuredClone(initial);
  publicTrophies = [trophy("cup", "club_cup_champion")];
  goldUnavailable = true;
  assert.match(await homeHtml(), /Club championships/);
  assert.doesNotMatch(await homeHtml(), /Tournament gold medalists/);
  goldUnavailable = false;
  trophiesUnavailable = true;
  assert.match(await homeHtml(), /Tournament gold medalists/);
  trophiesUnavailable = false;
  publicTrophies = []; publicGold = [];
  assert.doesNotMatch(await homeHtml(), /Tournament gold medalists|data-home-tournament-gold/);

  const { default: Link, ClubPageNavigationProvider: Provider } = load("components/PublicClubLink.tsx");
  const profileHrefs = [
    "/clubs/alpha/players/12", "/clubs/alpha/players/12?source=rankings#record",
    "/clubs/alpha/players/12/matches", "/clubs/beta/players/player-id",
    { pathname: "/clubs/alpha/players/12", query: { source: "rankings" }, hash: "record" },
  ];
  for (const withProvider of [false, true]) {
    for (const href of profileHrefs) {
      const clicked = () => {};
      renderedLinks.length = 0;
      const link = h(Link, { href, prefetch: true, onClick: clicked }, "Player profile");
      renderToStaticMarkup(withProvider ? h(Provider, { slug: "alpha", settings: initial }, link) : link);
      assert.equal(renderedLinks.length, 1);
      assert.equal(renderedLinks[0].prefetch, false, "Player records never start viewport/hover prefetch, even when a caller enables it");
      assert.equal(renderedLinks[0].href, href, "Profile destinations, filters and anchors remain unchanged");
      assert.equal(renderedLinks[0].onClick, clicked, "Explicit navigation handlers remain intact");
    }
  }
  renderedLinks.length = 0;
  renderToStaticMarkup(h(Provider, { slug: "alpha", settings: initial },
    Array.from({ length: 50 }, (_, index) => h("span", { key: index },
      h(Link, { href: `/clubs/alpha/players/${2 * index + 1}` }, "First partner"), " & ",
      h(Link, { href: `/clubs/alpha/players/${2 * index + 2}` }, "Second partner")))));
  assert.equal(renderedLinks.length, 100);
  assert.ok(renderedLinks.every(link => link.prefetch === false), "Fifty partnership rows do not trigger 100 speculative profile metadata requests");
  const resultHrefs = [
    "/clubs/alpha/leaderboards", "/clubs/alpha/leaderboards?player=12#player-snapshot",
    "/clubs/alpha/leaderboards/stats/wins", "/clubs/alpha/league-results?league=Open&week=4",
    "/clubs/alpha/leagues/Open/standings", "/clubs/alpha/leagues/Open/weekly-history",
    "/clubs/alpha/tournament-results?tournament_id=live",
    { pathname: "/clubs/beta/league-results", query: { player: 12 } },
  ];
  for (const withProvider of [false, true]) {
    for (const href of resultHrefs) {
      renderedLinks.length = 0;
      const clicked = () => {};
      const link = h(Link, { href, prefetch: true, onClick: clicked }, "Open results");
      renderToStaticMarkup(withProvider ? h(Provider, { slug: "alpha", settings: initial }, link) : link);
      assert.equal(renderedLinks.length, 1);
      assert.equal(renderedLinks[0].prefetch, false, "Result filters load on navigation, not viewport or hover");
      assert.equal(renderedLinks[0].href, href);
      assert.equal(renderedLinks[0].onClick, clicked);
    }
  }
  for (const href of ["/clubs/alpha", "/clubs/alpha/players", "/clubs/alpha/players?sort=rank", "/clubs/alpha/pages/players/12"]) {
    for (const prefetch of [undefined, false, true]) {
      renderedLinks.length = 0;
      renderToStaticMarkup(h(Link, { href, prefetch }, "Navigation"));
      assert.equal(renderedLinks[0].prefetch, prefetch, "Other navigation keeps its existing prefetch policy");
      assert.equal(renderedLinks[0].href, href);
    }
  }
  const links = () => h(Provider, { slug: "alpha", settings: doc },
    h(Link, { href: "/clubs/alpha/players/12" }, "Avery"),
    h(Link, { href: "/clubs/alpha/players" }, "All players"),
    h(Link, { href: "/clubs/alpha/matches/20" }, "11–8"),
    h(Link, { href: "/clubs/alpha/tournament-registration?id=3" }, "Register"));
  pathname = "/clubs/alpha/leaderboards";
  renderedLinks.length = 0;
  let markup = renderToStaticMarkup(links());
  assert.match(markup, /<span>Avery<\/span>.*<span>11–8<\/span>/);
  assert.doesNotMatch(markup, /href=|All players|Register/);
  assert.equal(renderedLinks.length, 0, "Private record names remain plain text without a mounted prefetching Link");
  pathname = "/clubs/alpha/players/12";
  markup = renderToStaticMarkup(links());
  assert.match(markup, /href="\/clubs\/alpha\/players\/12"/);
  assert.match(markup, /All players/);
  assert.doesNotMatch(markup, /href="\/clubs\/alpha\/matches\/20"|Register/);
  pathname = "/clubs/alpha/tournaments";
  assert.match(renderToStaticMarkup(links()), /href="\/clubs\/alpha\/tournament-registration\?id=3"/);

  site.published = structuredClone(doc);
  const { generateMetadata } = load("app/clubs/[clubSlug]/layout.tsx");
  for (const route of ["players/12", "tournament-registration", "pages/members", "live/session"]) {
    pathname = `/clubs/alpha/${route}`;
    assert.deepEqual((await generateMetadata({ params: { clubSlug: "alpha" } })).robots, { index: false, follow: false });
  }
  pathname = "/clubs/alpha/leaderboards";
  assert.equal((await generateMetadata({ params: { clubSlug: "alpha" } })).robots.index, true);
  site.published.visibility = "unlisted";
  assert.equal((await generateMetadata({ params: { clubSlug: "alpha" } })).robots.index, false);
  site.published.visibility = "listed";
  const sitemap = await load("app/sitemap.ts").default();
  assert.ok(sitemap.some(r => r.url.endsWith("/clubs/alpha/leaderboards")));
  assert.ok(sitemap.some(r => r.url.endsWith("/clubs/alpha/pages/visiting")));
  assert.ok(!sitemap.some(r => /\/alpha\/(players|matches|tournaments|pages\/members)$/.test(r.url)));
  const Custom = load("app/clubs/[clubSlug]/pages/[pageSlug]/page.tsx").default;
  assert.match(renderToStaticMarkup(await Custom({ params: { clubSlug: "alpha", pageSlug: "members" } })), /Members/);
  const { NextRequest } = require("next/server");
  const forwarded = load("middleware.ts").middleware(new NextRequest("https://staging.test/clubs/alpha/players/12", { headers: { "x-pcs-club-path": "/clubs/alpha/leaderboards" } }));
  assert.equal(forwarded.headers.get("x-middleware-request-x-pcs-club-path"), "/clubs/alpha/players/12");

  site.published = structuredClone(initial);
  const Website = load("app/admin/website/page.tsx").default;
  let tree;
  await act(async () => { tree = create(h(Website)); });
  const button = label => tree.root.findAllByType("button").find(b => text(b) === label);
  const field = label => tree.root.findByProps({ "aria-label": label });
  await act(async () => button("Page visibility").props.onClick());
  assert.equal(field("Visibility for Players").props.value, "public");
  await act(async () => field("Visibility for Players").props.onChange({ target: { value: "private" } }));
  await act(async () => field("Visibility for Visiting").props.onChange({ target: { value: "private" } }));
  assert.equal(mutations.length, 0, "Editing does not publish or save automatically");
  assert.equal(button("Publish website").props.disabled, true);
  await act(async () => button("Save draft").props.onClick());
  assert.equal(mutations[0].body.document.page_visibility.players, "private");
  assert.equal(mutations[0].body.document.pages[1].in_navigation, false);
  assert.equal(site.published.page_visibility, undefined, "Saving leaves published visibility unchanged");
  await act(async () => button("Preview draft").props.onClick());
  assert.ok(!tree.root.findAllByType("a").some(a => a.props.href === "/clubs/alpha/players"));
  await act(async () => button("Edit page visibility").props.onClick());
  assert.equal(field("Link to Players").props.value, "https://staging.test/clubs/alpha/players");
  let copied;
  Object.defineProperty(global, "navigator", { configurable: true, value: { clipboard: { writeText: async value => { copied = value; } } } });
  await act(async () => field("Copy link to Players").props.onClick());
  assert.equal(copied, "https://staging.test/clubs/alpha/players");
  assert.match(text(tree.toJSON()), /Link copied for Players/);
  global.navigator.clipboard.writeText = async () => { throw Error("Unavailable"); };
  await act(async () => field("Copy link to Players").props.onClick());
  assert.match(text(tree.toJSON()), /Select and copy the link shown for Players/);
  await act(async () => button("Publish website").props.onClick());
  assert.equal(site.published.page_visibility.players, "private");
  assert.match(text(tree.toJSON()), /Live: Private · link only/);
  assert.deepEqual(mutations[1].body, { revision: 2 });
  await act(async () => tree.unmount());
  // Event listings use the same saved site document for admin drafts and public rendering.
  const { blankEvent, clubMinute, eventsError, expiresAt, upcoming } = load("lib/homepageEvents.ts");
  const { reviewImport, applyImport } = load("app/admin/website/eventImport.ts");
  const minute = clubMinute(new Date("2026-12-27T01:00:00Z"), "America/Mazatlan");
  assert.equal(minute, "2026-12-26T18:00");
  const eventUrl = "https://app.courtreserve.com/Online/Events/Public/8043/2308082";
  const event = { ...blankEvent, title: "Moneyball", id: "fixture", url: eventUrl, start_date: "2026-12-26", start_time: "18:00" };
  assert.equal(expiresAt(event), minute);
  assert.equal(upcoming([event], minute).length, 0, "Timed listings expire at the start");
  assert.equal(upcoming([{ ...event, start_time: "" }], minute).length, 1, "Date-only events stay through the local day");
  assert.equal(upcoming([{ ...event, start_time: "" }], "2026-12-27T00:00").length, 0);
  assert.equal(upcoming([{ ...event, hide_after: "2026-12-26T18:01" }], minute).length, 1);
  const list = Array.from({ length: 6 }, (_, i) => ({ ...event, url: "", id: String(i), title: "Session " + i,
    start_date: "2027-01-0" + (i + 1), featured: i === 5 }));
  assert.deepEqual(upcoming(list, minute).map(e => e.id), ["5", "0", "1", "2", "3"]);
  assert.equal(upcoming(list, "2027-01-01T18:00").at(-1).id, "4");
  const pcs = { ...list[0], id: "cup", title: "Club Cup", url: "/clubs/alpha/tournament-registration?tournament_id=one" };
  const eventHtml = document => html(Content, { document, slug: "alpha", initialMinute: minute });
  const visibleHome = eventHtml({ ...initial, homepage_events: [pcs, { ...event, start_time: "19:00" }] });
  assert.match(visibleHome, /Register on CourtReserve/);
  assert.match(visibleHome, /Register on PCS/);
  assert.match(visibleHome, /action="\/clubs\/alpha\/players"/);
  assert.doesNotMatch(eventHtml({ ...doc, homepage_events: [pcs] }), /Club Cup|Register on PCS|Find a player/);
  assert.doesNotMatch(eventHtml({ ...initial, homepage_events: list }), /Session 4/);
  assert.match(eventsError([pcs], "wrong-club"), /registration link/);
  assert.match(eventsError([{ ...event, start_date: "2027-02-29" }], "alpha"), /valid date/);
  assert.match(eventsError([event, { ...event, id: "2" }], "alpha"), /repeats/);
  const line = "2099-12-26 | 18:00 | Moneyball | " + eventUrl + " | 4.0+ | $10 | Check in early";
  const mobile = "https://mobileapp.courtreserve.com/Online/Events/Details/8043/ABC1234";
  const reservation = mobile.replace("mobileapp.", "app.") + "?resId=12345678";
  const onMobile = reviewImport(line.replace(eventUrl, mobile), [], "alpha");
  assert.deepEqual(onMobile.errors, []);
  const withReservation = reviewImport(line.replace(eventUrl, reservation), applyImport(onMobile, []), "alpha");
  assert.deepEqual(withReservation.errors, []);
  assert.equal(withReservation.rows[0].action, "Update");
  assert.equal(withReservation.rows[0].event.url, reservation);
  for (const bad of [reservation + "&token=secret", reservation + "x", mobile + "#staff", mobile.replace("mobileapp.", "staff.")]) {
    assert.ok(reviewImport(line.replace(eventUrl, bad), [], "alpha").errors.length);
  }
  const reviewed = reviewImport(line, [], "alpha");
  assert.deepEqual(reviewed.errors, []);
  const imported = applyImport(reviewed, []);
  assert.equal(imported[0].level, "4.0+");
  assert.equal(reviewImport(line, imported, "alpha").rows[0].action, "Unchanged");
  const existing = [{ ...imported[0], featured: true, hide_after: "2099-12-26T17:00" }];
  const edit = reviewImport("2099-12-26 | 19:00 | New time | " + eventUrl.replace("/Public/", "/Details/"), existing, "alpha");
  assert.equal(edit.rows[0].action, "Update");
  const [updated] = applyImport(edit, existing);
  assert.deepEqual(updated, { ...existing[0], start_time: "19:00", title: "New time", url: eventUrl.replace("/Public/", "/Details/") });
  assert.equal(reviewImport(line.replace("12-26", "12-27"), existing, "alpha").rows[0].action, "Add");
  for (const bad of [line, line.replace("18:00", "25:00"), line + " | extra", line.replace(".com", ".com.evil"), line.replace(eventUrl, "https://app.courtreserve.com/staff/8043")]) {
    const invalid = reviewImport(line + "\n" + bad, [], "alpha");
    assert.ok(invalid.errors.length);
    assert.deepEqual(applyImport(invalid, []), [], "One bad row blocks the whole batch");
  }
  let pcsReads = 0;
  const originalFetch = global.fetch;
  global.fetch = async (url, options) => {
    if (url !== "https://api.test/clubs/alpha/tournaments?view=current") return originalFetch(url, options);
    pcsReads++;
    assert.equal(options.headers, undefined);
    return { ok: true, json: async () => ({ club: { slug: "alpha" }, tournaments: [
      { id: "one", name: "Club Cup", start_date: "2099-12-31", status: "ACTIVE", settings: { registration_status: "open" } },
      { id: "two", name: "Closed", start_date: "2099-12-31", status: "ACTIVE", settings: { registration_status: "closed" } },
    ] }) };
  };
  window.location.search = "?tab=events";
  await act(async () => { tree = create(h(Website)); });
  await act(async () => button("Paste from ChatGPT").props.onClick());
  await act(async () => field("CourtReserve events").props.onChange({ target: { value: line } }));
  assert.equal(pcsReads, 0);
  await act(async () => button("Apply to draft (1)").props.onClick());
  assert.equal(mutations.length, 2);
  await act(async () => button("Add from PCS").props.onClick());
  assert.equal(pcsReads, 1);
  assert.doesNotMatch(text(tree.toJSON()), /Closed/);
  await act(async () => button("Use tournament").props.onClick());
  await act(async () => button("Save draft").props.onClick());
  assert.equal(site.draft.homepage_events.length, 2);
  assert.equal(site.published.homepage_events, undefined);
  await act(async () => button("Preview draft").props.onClick());
  assert.match(text(tree.toJSON()), /Register on CourtReserve/);
  assert.match(text(tree.toJSON()), /Register on PCS/);
  await act(async () => button("Publish website").props.onClick());
  assert.equal(site.published.homepage_events.length, 2);
  assert.equal(pcsReads, 1, "No reads during preview, save or publish");
  await act(async () => tree.unmount());
  console.log("Homepage events: local expiry, visibility, imports, deduplication, admin draft and publishing passed.");
  window.location.search = "";
  site.published = null;
  await act(async () => { tree = create(h(Website)); });
  await act(async () => button("Page visibility").props.onClick());
  assert.equal(field("Copy link to Players").props.disabled, true, "Unpublished websites cannot share a live link");
  await act(async () => tree.unmount());
  console.log("Club page visibility: private discovery, shared routes, scoped navigation, noindex, sitemap, draft/preview/publish and copy links passed.");
})().catch(error => { console.error(error); process.exitCode = 1; });
