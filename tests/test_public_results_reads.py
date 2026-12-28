import asyncio
from threading import Event
from types import SimpleNamespace

import anyio.to_thread
import httpx
import pytest
from fastapi import FastAPI, Header, HTTPException

from services.api.club_site_routes import install_club_site_routes
from services.api.public_alias_middleware import install_public_alias_middleware
from services.api.public_league_results_routes import install_public_league_results_routes
from services.api.public_results_reads import PublicResultsReads
from services.api.public_tournament_results_routes import install_public_tournament_results_routes


async def wait_for(predicate):
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0.001)


def test_club_publication_remains_fresh_when_ordinary_workers_are_busy(monkeypatch):
    app = FastAPI()
    blocked, release = Event(), Event()
    clients, reads = [], []
    publication = {"status": "published", "fail": False}

    class Database:
        def table(self, name):
            assert name == "clubs"
            return self

        def select(self, fields):
            self.fields = fields
            return self

        def eq(self, field, slug):
            assert field == "slug"
            self.slug = slug
            return self

        def limit(self, value):
            return self

        def execute(self):
            reads.append((self.slug, self.fields))
            if publication["fail"]:
                raise httpx.ReadTimeout("private connection information")
            doc = {"name": self.slug, "description": "Original Player", "visibility": "unlisted",
                   "pages": [{"slug": "home", "title": "Home"}]}
            return SimpleNamespace(data=[dict(id=self.slug, slug=self.slug, is_active=True,
                public_site_status=publication["status"], site={**doc, "published": doc})])

    def factory():
        clients.append(Database())
        return clients[-1]

    install_club_site_routes(app, get_supabase_client=lambda: pytest.fail("wrong client"),
                             get_publication_client=factory)
    monkeypatch.setenv("JUPR_ENABLE_PUBLIC_PLAYER_ALIASES", "true")
    monkeypatch.setattr("services.api.public_alias_middleware.load_player_aliases",
                        lambda db, club_id: {"Original Player": f"Alias for {club_id}"})
    install_public_alias_middleware(app, get_club=lambda slug: {"id": slug}, get_supabase_client=object)

    async def scenario():
        def occupy():
            blocked.set()
            assert release.wait(5)

        default = anyio.to_thread.current_default_thread_limiter()
        original = default.total_tokens
        default.total_tokens = 1
        other = asyncio.create_task(anyio.to_thread.run_sync(occupy))
        try:
            await wait_for(blocked.is_set)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
                async with asyncio.timeout(2):
                    for slug in ("alpha", "beta"):
                        for endpoint in ("site/shell", "site"):
                            r = await client.get(f"/public/clubs/{slug}/{endpoint}")
                            assert r.status_code == 200
                            assert r.json()["document"]["name"] == slug
                            assert r.json()["document"]["description"] == f"Alias for {slug}"
                            assert "Original Player" not in r.text
                            assert r.headers["cache-control"] == "no-store"
                            assert "noindex" in r.headers["x-robots-tag"]
                    assert len(clients) == 2 and len(reads) == 4
                    publication["status"] = "draft"
                    path = "/public/clubs/alpha/site/shell"
                    assert (await client.get(path)).status_code == 404
                    publication.update(status="published", fail=True)
                    outage = await client.get(path)
                    assert outage.status_code == 503 and outage.headers["retry-after"] == "1"
                    assert "private connection" not in outage.text
                    publication["fail"] = False
                    assert (await client.get(path)).status_code == 200
                    assert len(clients) == 3 and len(reads) == 7
        finally:
            release.set()
            default.total_tokens = original
            await other

    asyncio.run(scenario())


def test_publication_burst_bounds_worker_count_and_drops_expired_waiters():
    from services.api.club_site_routes import _publication_reader
    release = Event()
    calls = []

    def slow(db, slug):
        calls.append(slug)
        assert release.wait(5)
        return slug

    async def scenario():
        read = _publication_reader(object, slow, capacity=2)
        busy = [asyncio.create_task(read(slug)) for slug in ("alpha", "beta")]
        try:
            await wait_for(lambda: len(calls) == 2)
            with pytest.raises(HTTPException) as error:
                await read("expired")
            assert error.value.status_code == 503
            assert error.value.headers["Cache-Control"] == "no-store"
        finally:
            release.set()
            assert await asyncio.gather(*busy) == ["alpha", "beta"]
        assert await read("next") == "next"
        assert "expired" not in calls

    asyncio.run(scenario())


def test_overlapping_visitors_share_work_but_next_read_gets_fresh_scores():
    async def scenario():
        reads = PublicResultsReads(max_active=2)
        release = Event()
        calls = []

        def load():
            calls.append(1)
            assert release.wait(3)
            return {"scores": [len(calls)]}

        visitors = [asyncio.create_task(reads.run("same", load)) for _ in range(48)]
        try:
            await wait_for(lambda: reads._waiters == 48 and calls)
            assert len(calls) == 1
            visitors[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await visitors[0]
            assert len(reads._pending) == 1
        finally:
            release.set()
        results = await asyncio.gather(*visitors[1:])
        results[0]["scores"].append("changed by caller")
        assert all(result == {"scores": [1]} for result in results[1:])
        assert await reads.run("same", load) == {"scores": [2]}
        assert not reads._pending
        assert reads._waiters == 0

    asyncio.run(scenario())


def test_active_work_and_waiting_visitors_are_bounded_before_thread_admission():
    async def scenario():
        reads = PublicResultsReads(max_active=2, max_waiters=3)
        release = Event()
        calls = []

        def load():
            calls.append(1)
            assert release.wait(3)
            return "done"

        visitors = [asyncio.create_task(reads.run(key, load)) for key in ("a", "a", "b")]
        try:
            await wait_for(lambda: reads._waiters == 3 and len(calls) == 2)
            with pytest.raises(HTTPException) as full:
                await reads.run("a", load)
            assert full.value.status_code == 503
            assert full.value.headers == {"Retry-After": "5", "Cache-Control": "no-store"}
            visitors[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await visitors[0]
            with pytest.raises(HTTPException):
                await reads.run("different club or filters", load)
            assert len(calls) == 2
        finally:
            release.set()
        assert await asyncio.gather(*visitors[1:]) == ["done", "done"]
        assert await reads.run("different club or filters", lambda: "fresh") == "fresh"

    asyncio.run(scenario())


def test_failure_is_shared_only_while_running_and_retry_can_recover():
    async def scenario():
        reads = PublicResultsReads(max_active=1)
        release = Event()
        calls = []

        def fail():
            calls.append(1)
            assert release.wait(3)
            raise RuntimeError("upstream unavailable")

        visitors = [asyncio.create_task(reads.run("same", fail)) for _ in range(8)]
        try:
            await wait_for(lambda: reads._waiters == 8 and calls)
        finally:
            release.set()
        errors = await asyncio.gather(*visitors, return_exceptions=True)
        assert len(calls) == 1
        assert all(isinstance(error, RuntimeError) for error in errors)
        assert await reads.run("same", lambda: "recovered") == "recovered"

    asyncio.run(scenario())


def test_disconnected_only_visitor_does_not_release_running_worker():
    async def scenario():
        reads = PublicResultsReads(max_active=1)
        started, release = Event(), Event()

        def load():
            started.set()
            assert release.wait(3)
            raise RuntimeError("failed after disconnect")

        visitor = asyncio.create_task(reads.run("same", load))
        try:
            await wait_for(started.is_set)
            visitor.cancel()
            with pytest.raises(asyncio.CancelledError):
                await visitor
            with pytest.raises(HTTPException):
                await reads.run("other", lambda: "must wait")
        finally:
            release.set()
        await wait_for(lambda: not reads._pending)
        assert await reads.run("other", lambda: "recovered") == "recovered"

    asyncio.run(scenario())


def test_public_pressure_leaves_staff_and_tournament_reads_available(monkeypatch):
    """Exercise real public route registration and privacy with a tiny worker pool."""
    monkeypatch.setenv("JUPR_ENABLE_PUBLIC_PLAYER_ALIASES", "true")
    release = Event()
    loads, aliases, writes = [], [], []

    def results(_db, *, club_id, league_name, **kwargs):
        loads.append((club_id, league_name))
        assert release.wait(3)
        return {"name": "Canonical Player", "score": 11, "league": league_name}

    monkeypatch.setattr("services.api.public_league_results_routes.build_public_league_results", results)
    monkeypatch.setattr("services.api.public_tournament_results_routes.build_public_tournament_results",
                        lambda _db, **kwargs: {"score": 11, "tournament_id": kwargs["tournament_id"]})

    def load_aliases(_db, club_id):
        aliases.append(club_id)
        return {"Canonical Player": "Public Alias"}

    monkeypatch.setattr("services.api.public_alias_middleware.load_player_aliases", load_aliases)
    app = FastAPI()
    dependencies = dict(get_club=lambda slug: {"id": slug}, get_supabase_client=lambda: object(),
                        public_club_payload=lambda club, slug: club)
    install_public_league_results_routes(app, **dependencies)
    install_public_tournament_results_routes(app, **dependencies)
    install_public_alias_middleware(app, get_club=dependencies["get_club"],
                                    get_supabase_client=dependencies["get_supabase_client"])

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/admin/score")
    def score(authorization: str | None = Header(default=None)):
        if authorization != "Bearer fixture-staff":
            raise HTTPException(401)
        writes.append(11)
        return {"saved": 11}

    async def scenario():
        limiter = anyio.to_thread.current_default_thread_limiter()
        original_tokens = limiter.total_tokens
        limiter.total_tokens = 5
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://fixture") as client:
            visitors = [asyncio.create_task(client.get(
                f"/clubs/alpha/league-results?league_name=league-{index % 4}")) for index in range(48)]
            try:
                await wait_for(lambda: len(loads) == 4 and app.state.public_results_reads["statistics"]._waiters == 48)
                async with asyncio.timeout(2):
                    assert (await client.get("/health")).json() == {"ok": True}
                    assert (await client.post("/admin/score")).status_code == 401
                    saved = await client.post("/admin/score", headers={"Authorization": "Bearer fixture-staff"})
                    assert saved.json() == {"saved": 11}
                    tournament = await client.get("/clubs/alpha/tournament-results?tournament_id=live")
                    assert tournament.json()["score"] == 11
                    for path in ("/clubs/beta/league-results?league_name=league-0",
                                 "/clubs/alpha/league-results?league_name=different"):
                        busy = await client.get(path)
                        assert busy.status_code == 503
                        assert busy.headers["retry-after"] == "5"
                    assert (await client.get("/clubs/alpha/league-results?week=0")).status_code == 422
                assert writes == [11]
            finally:
                release.set()
                responses = await asyncio.gather(*visitors)
                limiter.total_tokens = original_tokens
            assert len(loads) == 4
            assert len(aliases) == 1
            assert all(response.status_code == 200 and response.json()["name"] == "Public Alias"
                       for response in responses)
            assert {response.json()["league"] for response in responses} == {f"league-{i}" for i in range(4)}
            fresh = await client.get("/clubs/alpha/league-results?league_name=league-0")
            assert fresh.status_code == 200
            assert len(loads) == 5

    asyncio.run(scenario())


def test_profile_surge_keeps_health_and_tournament_signup_available(monkeypatch):
    from services.api import main
    from services.api import public_tournament_registration_routes as registration

    release = Event()
    started = []
    registration_loads = []

    def compute(_db, *, player_id, **kwargs):
        started.append(player_id)
        assert release.wait(8)
        return {"player": {"id": player_id}}

    def signup(_db, *, registration_slug, **kwargs):
        registration_loads.append(registration_slug)
        return {"registration_open": True, "slug": registration_slug}

    def club(slug):
        return {"id": slug, "slug": slug, "name": "Test"}

    monkeypatch.setattr(main, "get_club", club)
    monkeypatch.setattr(main, "get_supabase_client", lambda: object())
    monkeypatch.setattr(main, "get_public_player_profile", compute)
    monkeypatch.setattr(registration, "build_public_tournament_registration_page", signup)
    app = FastAPI()
    app.get("/health")(main.health)
    app.get("/clubs/{club_slug}/players/{player_id}")(main.get_club_player_profile)
    registration.install_public_tournament_registration_routes(
        app, get_club=club, get_supabase_client=lambda: object(), public_club_payload=lambda c, slug: c,
    )

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
            profiles = [asyncio.create_task(client.get(f"/clubs/a/players/{i}")) for i in range(60)]
            try:
                await wait_for(lambda: len(started) >= 4 and sum(t.done() for t in profiles) >= 44)
                assert len(started) == 4
                async with asyncio.timeout(1):
                    assert (await client.get("/health")).status_code == 200
                    result = await client.get("/clubs/a/tournament-registration?registration_slug=nye")
                    assert result.json()["registration_open"] and registration_loads == ["nye"]
                assert len(started) == 4
            finally:
                release.set()
                responses = await asyncio.gather(*profiles)
            assert sum(r.status_code == 200 for r in responses) == len(started) == 16
            for i, response in enumerate(responses):
                if response.status_code == 200:
                    assert response.json()["player"]["id"] == str(i)
                else:
                    assert response.status_code == 503 and response.headers["Retry-After"] == "5"
            assert (await client.get("/clubs/a/players/59")).status_code == 200

    asyncio.run(scenario())


def test_expired_profile_queue_never_starts_abandoned_calculations():
    async def scenario():
        reads = PublicResultsReads(max_active=1, queue_size=1)
        release, started = Event(), Event()
        work = []

        def blocking():
            started.set()
            assert release.wait(6)
            return 42

        first = asyncio.create_task(reads.run("first", blocking))
        try:
            await wait_for(started.is_set)
            with pytest.raises(HTTPException) as busy:
                await reads.run("expired", lambda: work.append("expired"))
            assert busy.value.status_code == 503
            assert not first.done()
        finally:
            release.set()
            assert await first == 42
        assert not work and not reads._pending

    asyncio.run(scenario())
