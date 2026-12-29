from __future__ import annotations

from typing import Any
from fastapi import HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from jupr_app.services.world_cup_pool_service import get_managed_pool, manage_pool_link, score_world_cup_game
from jupr_app.services.generator_sharing_service import (
    get_shared_generator, manage_generator_sharing, mutate_shared_generator, sharing_row,
)
from services.api.public_play_generator_routes import (
    PublicGeneratorAdvanceRequest, PublicGeneratorMutationRequest, PublicGeneratorScoresRequest, PublicGeneratorSkipRequest,
    PublicGeneratorRosterRequest, PublicGeneratorPlayoffRequest,
)


class GeneratorSharingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: str = Field(pattern=r"^(view|handoff|revoke)$")
    expected_version: str | int
    edit_token: str | None = Field(default=None, max_length=128)


class PoolLinkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: str = Field(pattern=r"^(pool_assign|pool_revoke)$")
    pool_key: str = Field(pattern=r"^(pool|final)-[1-9][0-9]?$")
    player_id: str | None = Field(default=None, max_length=10)
    expected_version: str | int
    edit_token: str | None = Field(default=None, max_length=128)


class PoolGameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    match_id: str = Field(min_length=1, max_length=80)
    version: int = Field(strict=True, ge=0, le=2147483646)
    score_a: int = Field(strict=True, ge=0, le=99)
    score_b: int = Field(strict=True, ge=0, le=99)
    idempotency_key: str = Field(min_length=8, max_length=160)


class SharedPoolGameRequest(PoolGameRequest):
    edit_token: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")


class SharedMutation(PublicGeneratorMutationRequest):
    expected_version: str = Field(min_length=1, max_length=64)


class SharedAdvance(PublicGeneratorAdvanceRequest):
    expected_version: str = Field(min_length=1, max_length=64)


class SharedScores(PublicGeneratorScoresRequest):
    expected_version: str = Field(min_length=1, max_length=64)


class SharedSkip(PublicGeneratorSkipRequest):
    expected_version: str = Field(min_length=1, max_length=64)


class SharedRoster(PublicGeneratorRosterRequest):
    expected_version: str = Field(min_length=1, max_length=64)


class SharedPlayoff(PublicGeneratorPlayoffRequest):
    expected_version: str = Field(min_length=1, max_length=64)


def install_shared_play_generator_routes(app, *, get_club, get_supabase_client,
        require_public_writes, require_service_role, require_admin_writes,
        requester_hash, raise_public_error) -> None:
    def context(slug: str):
        club = get_club(slug)
        return str(club.get("id") or club.get("club_id") or slug), get_supabase_client()

    def handle(exc: Exception):
        if isinstance(exc, LookupError):
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        raise_public_error(exc)
        raise exc

    @app.post("/clubs/{club_slug}/play-generators/sessions/{session_key}/sharing")
    def manage_public_sharing(club_slug: str, session_key: str, payload: GeneratorSharingRequest | PoolLinkRequest):
        require_public_writes()
        require_service_role()
        club_id, supabase = context(club_slug)
        try:
            if isinstance(payload, PoolLinkRequest):
                return manage_pool_link(supabase, club_id=club_id, session_key=session_key, **payload.model_dump())
            return manage_generator_sharing(supabase, club_id=club_id, session_key=session_key,
                action=payload.action, expected_version=payload.expected_version, owner_token=payload.edit_token)
        except Exception as exc:
            handle(exc)

    @app.get("/clubs/{club_slug}/shared-play-generators/sessions/{session_key}/pools/{pool_key}")
    def view_pool(club_slug: str, session_key: str, pool_key: str, request: Request, response: Response):
        require_service_role()
        club_id, supabase = context(club_slug)
        response.headers["Cache-Control"] = "private, no-store"
        try:
            return get_managed_pool(supabase, club_id=club_id, session_key=session_key, pool_key=pool_key,
                                    token=request.headers.get("authorization", "").removeprefix("Bearer "))
        except Exception as exc:
            handle(exc)

    @app.patch("/clubs/{club_slug}/shared-play-generators/sessions/{session_key}/pools/{pool_key}/scores")
    def save_pool_score(club_slug: str, session_key: str, pool_key: str, payload: SharedPoolGameRequest, request: Request):
        require_public_writes()
        require_service_role()
        club_id, supabase = context(club_slug)
        try:
            row = sharing_row(supabase, club_id=club_id, session_key=session_key)
            if row["state"]["mode"] == "admin_play_generator":
                require_admin_writes(club_id)
            return score_world_cup_game(
                supabase, club_id=club_id, session_key=session_key, pool_key=pool_key, token=payload.edit_token,
                game=payload.model_dump(exclude={"edit_token", "idempotency_key"}),
                idempotency_key=payload.idempotency_key, requester_hash=requester_hash(request),
            )
        except HTTPException:
            raise
        except Exception as exc:
            handle(exc)

    @app.get("/clubs/{club_slug}/shared-play-generators/sessions/{session_key}")
    def get_session(club_slug: str, session_key: str):
        require_service_role()
        club_id, supabase = context(club_slug)
        try:
            return get_shared_generator(supabase, club_id=club_id, session_key=session_key)
        except Exception as exc:
            handle(exc)

    def mutate(slug: str, key: str, payload, request: Request, action: str, number: int | None = None):
        require_public_writes()
        require_service_role()
        club_id, supabase = context(slug)
        try:
            row = sharing_row(supabase, club_id=club_id, session_key=key)
            if row["state"]["mode"] == "admin_play_generator":
                require_admin_writes(club_id)
            body = payload.model_dump(exclude={"edit_token", "expected_version", "idempotency_key"})
            if body.get("world_cup") is None:
                body.pop("world_cup", None)
            if number is not None:
                body["round_number"] = number
            return mutate_shared_generator(supabase, club_id=club_id, session_key=key,
                edit_token=payload.edit_token, expected_version=payload.expected_version,
                idempotency_key=payload.idempotency_key, requester_hash=requester_hash(request),
                action=action, body=body)
        except HTTPException:
            raise
        except Exception as exc:
            handle(exc)

    @app.patch("/clubs/{club_slug}/shared-play-generators/sessions/{session_key}/rounds/{round_number}/scores")
    def scores(club_slug: str, session_key: str, round_number: int, payload: SharedScores, request: Request):
        return mutate(club_slug, session_key, payload, request, "scores", round_number)

    @app.post("/clubs/{club_slug}/shared-play-generators/sessions/{session_key}/rounds/{round_number}/skip")
    def skip(club_slug: str, session_key: str, round_number: int, payload: SharedSkip, request: Request):
        return mutate(club_slug, session_key, payload, request, "skip", round_number)

    @app.post("/clubs/{club_slug}/shared-play-generators/sessions/{session_key}/rounds/{round_number}/played")
    def played(club_slug: str, session_key: str, round_number: int, payload: SharedMutation, request: Request):
        return mutate(club_slug, session_key, payload, request, "played", round_number)

    @app.post("/clubs/{club_slug}/shared-play-generators/sessions/{session_key}/rounds/{round_number}/reopen")
    def reopen(club_slug: str, session_key: str, round_number: int, payload: SharedMutation, request: Request):
        return mutate(club_slug, session_key, payload, request, "reopen", round_number)

    @app.post("/clubs/{club_slug}/shared-play-generators/sessions/{session_key}/rounds/{round_number}/select")
    def select(club_slug: str, session_key: str, round_number: int, payload: SharedMutation, request: Request):
        return mutate(club_slug, session_key, payload, request, "select", round_number)

    @app.post("/clubs/{club_slug}/shared-play-generators/sessions/{session_key}/advance")
    def advance(club_slug: str, session_key: str, payload: SharedAdvance, request: Request):
        return mutate(club_slug, session_key, payload, request, "advance")

    @app.post("/clubs/{club_slug}/shared-play-generators/sessions/{session_key}/complete")
    def complete(club_slug: str, session_key: str, payload: SharedMutation, request: Request):
        return mutate(club_slug, session_key, payload, request, "complete")

    @app.post("/clubs/{club_slug}/shared-play-generators/sessions/{session_key}/roster")
    def roster(club_slug: str, session_key: str, payload: SharedRoster, request: Request):
        return mutate(club_slug, session_key, payload, request, "roster")

    @app.post("/clubs/{club_slug}/shared-play-generators/sessions/{session_key}/playoff")
    def playoff(club_slug: str, session_key: str, payload: SharedPlayoff, request: Request):
        return mutate(club_slug, session_key, payload, request, "playoff")
