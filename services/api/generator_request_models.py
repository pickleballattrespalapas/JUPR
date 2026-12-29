"""Shared strict score input for admin, public and shared generators."""
from __future__ import annotations
from typing import Annotated, Literal, TypeVar
from pydantic import BaseModel, ConfigDict, Field, model_validator


def require_complete_score_pair(score_a: int | None, score_b: int | None, match_id: str) -> None:
    if (score_a is None) != (score_b is None):
        raise ValueError(f"Enter both scores for game {match_id}, or leave both blank for not played.")


class GeneratorScoreInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    match_id: str = Field(strict=True, min_length=1, max_length=160, pattern=r"\S")
    score_a: int | None = Field(strict=True, ge=0, le=99)
    score_b: int | None = Field(strict=True, ge=0, le=99)

    @model_validator(mode="after")
    def complete_pair(self) -> "GeneratorScoreInput":
        require_complete_score_pair(self.score_a, self.score_b, self.match_id)
        return self


ScoreInput = TypeVar("ScoreInput", bound=GeneratorScoreInput)


def require_unique_match_ids(scores: list[ScoreInput]) -> list[ScoreInput]:
    seen: set[str] = set()
    for score in scores:
        if score.match_id in seen:
            raise ValueError(f"Duplicate game {score.match_id}: submit each game's scores only once.")
        seen.add(score.match_id)
    return scores


class WorldCupSetup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pool_size: Literal[4, 5, 8]
    championship_size: Literal[4, 5, 8]
    placement_size: Literal[4, 5, 6, 8] | None = None
    draw: Literal["snake", "manual"] = "snake"


class ReviewPools(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["review"]
    championship_size: Literal[4, 5, 8]
    placement_size: Literal[4, 5, 6, 8]


class ResolveTies(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["resolve"]
    orders: dict[Annotated[str, Field(max_length=160)], Annotated[
        list[Annotated[str, Field(max_length=10)]], Field(min_length=2, max_length=8)
    ]] = Field(min_length=1, max_length=20)


class StartFinals(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["start_finals"]


class ManualFinals(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["manual_finals"]
    pools: list[Annotated[list[Annotated[str, Field(min_length=1, max_length=10)]],
                          Field(min_length=4, max_length=8)]] = Field(min_length=2, max_length=10)


WorldCupAction = Annotated[ReviewPools | ResolveTies | StartFinals, Field(discriminator="action")]
AdminWorldCupAction = Annotated[ReviewPools | ResolveTies | StartFinals | ManualFinals, Field(discriminator="action")]
