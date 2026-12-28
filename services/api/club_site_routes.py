from __future__ import annotations

import base64
import hashlib
from collections import deque
from urllib.parse import quote

import anyio
import httpx
from fastapi import HTTPException, Query, Request, Response
from fastapi.responses import RedirectResponse

from services.api.admin_auth_routes import require_admin_assignments
from services.api.auth import authenticate_bearer, auth_header
from services.api.club_site_models import ClubCreate, SiteAction, SiteDocument, SiteSave, default_site


SITE_FIELDS = "club_id,revision,draft,published,published_at,updated_at"
PUBLIC_SITE_FIELDS = "id,slug,is_active,public_site_status,site:pcs_club_sites(published,published_at)"
PUBLIC_SHELL_FIELDS = "id,slug,is_active,public_site_status,site:pcs_club_sites(published_at,name:published->>name,description:published->>description,location:published->>location,accent:published->>accent,visibility:published->>visibility,display:published->display,page_visibility:published->page_visibility,pages:published->pages)"
PUBLIC_LOGO_FIELDS = "id,slug,is_active,public_site_status,site:pcs_club_sites(name:published->>name,logo_url:published->>logo_url)"


def site_administrator(db_factory, authorization, club_id):
    user, assignments = require_admin_assignments(get_supabase_client=db_factory,
        authorization=authorization, requested_club_id=club_id)
    if not any(a["role"] in {"super_admin", "administrator", "club_owner"} for a in assignments):
        raise HTTPException(403, "Club administrator access required.")
    return user


def site_rpc(db, function, params):
    try:
        return db.rpc(function, params).execute().data
    except Exception as exc:
        code = str(getattr(exc, "code", ""))
        if code in {"40001", "PT409"}: raise HTTPException(409, "This draft changed. Reload before saving or publishing.") from exc
        if code == "42501": raise HTTPException(403, "Verified club administrator access required.") from exc
        if code == "23505": raise HTTPException(409, "That club address is already in use. Choose another address.") from exc
        if code in {"22023", "23514"}: raise HTTPException(422, "Check the website details and try again.") from exc
        if code == "P0002": raise HTTPException(404, "Club or season unavailable.") from exc
        if code == "54000": raise HTTPException(429, "Club creation limit reached. Contact PCS for help.") from exc
        raise HTTPException(503, "Could not confirm the save. Reload before trying again.") from exc


def _published_record(db, slug, fields):
    # The PK/FK is one-to-one. Read publication and visibility in one fresh
    # database snapshot; never cache a previously public document after unpublish.
    clubs = db.table("clubs").select(fields).eq("slug", slug).limit(1).execute().data or []
    if not clubs or not clubs[0].get("is_active") or clubs[0].get("public_site_status") != "published":
        raise HTTPException(404, "Club website is not published.", headers={"Cache-Control": "no-store"})
    club = clubs[0]
    site = club.get("site")
    if not isinstance(site, dict) or not (site.get("published") if fields == PUBLIC_SITE_FIELDS else site.get("name")):
        raise HTTPException(404, "Club website is not published.", headers={"Cache-Control": "no-store"})
    return club, site


def published_site(db, slug):
    club, site = _published_record(db, slug, PUBLIC_SITE_FIELDS)
    return {"club_id": club["id"], "slug": club["slug"], "document": SiteDocument.model_validate(site["published"]).model_dump(), "published_at": site.get("published_at")}


def published_shell(db, slug):
    """Fresh publication/display settings without loading the inline club logo.

    Page bodies are removed before validation, so optional custom content cannot
    prevent a generator or tournament page from rendering its required shell.
    """
    club, site = _published_record(db, slug, PUBLIC_SHELL_FIELDS)
    values = {key: site[key] for key in ("name", "description", "location", "accent", "visibility", "display", "page_visibility") if site.get(key) is not None}
    values["pages"] = [{key: page[key] for key in ("slug", "title", "in_navigation") if key in page}
                       for page in (site.get("pages") or [])]
    document = SiteDocument.model_validate(values).model_dump()
    document = {key: document[key] for key in ("name", "description", "location", "accent", "visibility", "display", "page_visibility", "pages")}
    document["pages"] = [{key: page[key] for key in ("slug", "title", "in_navigation")} for page in document["pages"]]
    document["logo_url"] = f"/public/clubs/{quote(club['slug'], safe='')}/site/logo"
    return {"club_id": club["id"], "slug": club["slug"], "document": document, "published_at": site.get("published_at")}


def _publication_reader(factory, read, *, capacity):
    """Keep publication checks independent of ordinary sync route congestion."""
    workers = anyio.CapacityLimiter(capacity)
    idle = deque(maxlen=capacity)

    def load(slug):
        # Only the dedicated, sessionless clients for this projection are reused.
        # A client is leased exclusively. Every visitor gets a new database read,
        # including visitors arriving during an unpublish or visibility change.
        try:
            db = idle.pop()
        except IndexError:
            db = factory()
        try:
            result = read(db, slug)
        except HTTPException:
            idle.append(db)  # A missing publication is a successful DB lookup.
            raise
        idle.append(db)
        return result

    async def fetch(slug):
        try:
            # Bound the wait for a worker. AnyIO shields work already running
            # in a thread, where the publication client's HTTP timeout applies.
            with anyio.fail_after(1.5):
                return await anyio.to_thread.run_sync(load, slug, limiter=workers)
        except (TimeoutError, httpx.TransportError) as exc:
            raise HTTPException(503, "Club settings are temporarily unavailable.",
                                headers={"Cache-Control": "no-store", "Retry-After": "1"}) from exc

    return fetch


def install_club_site_routes(app, *, get_supabase_client, get_publication_client=None):
    # The compact settings check must also stay available during large homepage reads.
    factory = get_publication_client or get_supabase_client
    read_shell = _publication_reader(factory, published_shell, capacity=4)
    read_site = _publication_reader(factory, published_site, capacity=2)

    @app.get("/public/club-signup-options")
    def signup_options():
        from jupr_app.config import get_email_mode, get_jupr_env, EMAIL_MODE_LIVE
        # Staging continues to use existing verified accounts; this feature
        # never enables SMTP or relaxes verification for a new identity.
        return {"email_enabled": get_jupr_env() != "staging" and get_email_mode() == EMAIL_MODE_LIVE}

    @app.get("/public/clubs")
    def directory(response: Response, q: str = Query(default="", max_length=120), offset: int = Query(default=0, ge=0), limit: int = Query(default=100, ge=1, le=200)):
        response.headers["Cache-Control"] = "no-store"
        db = get_supabase_client()
        # Database view includes ONLY published, listed, active clubs. Filtering
        # after pagination could disclose unlisted clubs or omit valid matches.
        query = db.table("pcs_public_club_directory").select("slug,name,description,location,logo_url,published_at", count="exact")
        if q.strip():
            escaped = q.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            query = query.ilike("name", f"%{escaped}%")
        result = query.order("sort_name").order("slug").range(offset, offset + limit - 1).execute()
        return {"clubs": result.data or [], "total": result.count or 0, "offset": offset, "limit": limit}

    @app.get("/public/clubs/{slug}/site")
    async def public_site(slug: str, response: Response):
        response.headers["Cache-Control"] = "no-store"
        site = await read_site(slug)
        if site["document"]["visibility"] == "unlisted": response.headers["X-Robots-Tag"] = "noindex, nofollow"
        return site

    @app.get("/public/clubs/{slug}/site/shell")
    async def public_site_shell(slug: str, response: Response):
        response.headers["Cache-Control"] = "no-store"
        site = await read_shell(slug)
        if site["document"]["visibility"] == "unlisted": response.headers["X-Robots-Tag"] = "noindex, nofollow"
        return site

    @app.get("/public/clubs/{slug}/site/logo")
    def public_site_logo(slug: str, request: Request):
        # Revalidate publication even on conditional image reads. A cached logo
        # must never bypass unpublish or cross from one club into another.
        _, site = _published_record(get_supabase_client(), slug, PUBLIC_LOGO_FIELDS)
        logo = site.get("logo_url") or ""
        from services.api.club_site_models import safe_link
        try:
            safe_link(logo, image=True)
            if not logo: return Response(status_code=204, headers={"Cache-Control": "no-store"})
            if not logo.startswith("data:"):
                return RedirectResponse(logo, status_code=307, headers={"Cache-Control": "no-store"})
            media, encoded = logo.split(";base64,", 1)
            content = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError):
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        etag = '"' + hashlib.sha256(content).hexdigest() + '"'
        headers = {"Cache-Control": "private, no-cache", "ETag": etag, "X-Content-Type-Options": "nosniff"}
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=headers)
        return Response(content=content, media_type=media.removeprefix("data:"), headers=headers)

    @app.post("/clubs/create", status_code=201)
    def create_club(body: ClubCreate, authorization: str | None = auth_header()):
        user = authenticate_bearer(authorization)
        document = SiteDocument(name=body.name).model_dump()
        return site_rpc(get_supabase_client(), "pcs_create_own_club", {
            "p_actor_id": user.user_id, "p_actor_email": user.email,
            "p_slug": body.slug, "p_name": body.name, "p_document": document})

    @app.get("/admin/clubs/{club_id}/site")
    def admin_site(club_id: str, response: Response, authorization: str | None = auth_header()):
        response.headers["Cache-Control"] = "no-store"
        site_administrator(get_supabase_client, authorization, club_id)
        db = get_supabase_client()
        clubs = db.table("clubs").select("id,slug,name,tagline,logo_url,is_active").eq("id", club_id).limit(1).execute().data or []
        if not clubs: raise HTTPException(404, "Club unavailable.")
        club = clubs[0]
        rows = db.table("pcs_club_sites").select(SITE_FIELDS).eq("club_id", club_id).limit(1).execute().data or []
        site = rows[0] if rows else {"club_id": club_id, "revision": 0, "draft": default_site(club), "published": None, "published_at": None}
        return {**site, "slug": club["slug"], "club_active": club["is_active"]}

    @app.put("/admin/clubs/{club_id}/site")
    def save_site(club_id: str, body: SiteSave, authorization: str | None = auth_header()):
        user = site_administrator(get_supabase_client, authorization, club_id)
        return site_rpc(get_supabase_client(), "pcs_write_club_site", {"p_actor_id": user.user_id,
            "p_actor_email": user.email, "p_club_id": club_id, "p_revision": body.revision,
            "p_action": "save", "p_document": body.document.model_dump(mode="json")})

    @app.post("/admin/clubs/{club_id}/site/{action}")
    def publish_site(club_id: str, action: str, body: SiteAction, authorization: str | None = auth_header()):
        if action not in {"publish", "unpublish", "discard"}: raise HTTPException(404, "Unknown action.")
        user = site_administrator(get_supabase_client, authorization, club_id)
        return site_rpc(get_supabase_client(), "pcs_write_club_site", {"p_actor_id": user.user_id,
            "p_actor_email": user.email, "p_club_id": club_id, "p_revision": body.revision,
            "p_action": action, "p_document": None})
