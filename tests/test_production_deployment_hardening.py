from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from scripts import deployment_verifier as verifier
from scripts.staging_write_waves import ALL_STAGING_WRITE_FLAGS


ROOT = Path(__file__).resolve().parent.parent
PRODUCTION_REF = "abcdefghijklmnopqrst"
CANDIDATE_SHA = "a" * 40
IMAGE_REF = "registry.fly.io/juprleagues-api:deployment-01ABCDEF"
IMAGE_DIGEST = "sha256:" + ("1" * 64)
IMMUTABLE_IMAGE_REF = (
    f"registry.fly.io/{verifier.PRODUCTION_FLY_APP}@{IMAGE_DIGEST}"
)
FLY_CONFIG_SHA = "4" * 64
MIGRATION_PROFILE = "next-fastapi-tournament-acceptance-2026-08-25"
MIGRATION_CONTRACT = verifier.load_migration_contract(
    ROOT / "config/production_migration_contract.json",
    ROOT / "supabase/migrations",
)
MIGRATION_CONTRACT_FINGERPRINT = verifier.migration_contract_fingerprint(
    profile=MIGRATION_CONTRACT["profile"],
    required_ledger_names=MIGRATION_CONTRACT["required_ledger_names"],
    repository_migration_content_sha256=MIGRATION_CONTRACT[
        "repository_migration_content_sha256"
    ],
)
REMOTE_MIGRATION_HEAD = "20260720123402"


def _production_env(**overrides: str) -> dict[str, str]:
    env = {
        "EXPECTED_SUPABASE_PROJECT_REF": PRODUCTION_REF,
        "EXPECTED_MIGRATION_HEAD": REMOTE_MIGRATION_HEAD,
        "FLY_API_TOKEN": "fly-token-present",
        "FLY_SSH_TOKEN": "fly-ssh-token-present",
        "FLY_APP_NAME": verifier.PRODUCTION_FLY_APP,
        "GITHUB_SHA": CANDIDATE_SHA,
        "JUPR_ENV": "production",
        "SUPABASE_ANON_KEY": "anon-present",
        "SUPABASE_DATABASE_URL": (
            f"postgresql://postgres:secret@db.{PRODUCTION_REF}.supabase.co:5432/postgres"
        ),
        "SUPABASE_SERVICE_ROLE_KEY": "service-role-present",
        "SUPABASE_URL": f"https://{PRODUCTION_REF}.supabase.co",
    }
    env.update(overrides)
    return env


def _health_payload() -> dict:
    controlled = {name: False for name in ALL_STAGING_WRITE_FLAGS}
    features = verifier.expected_production_feature_flags()
    return {
        "ok": True,
        "service": "jupr-api",
        "environment": "production",
        "git_commit_sha": CANDIDATE_SHA,
        "image_build_git_sha": CANDIDATE_SHA,
        "fly_app_name": verifier.PRODUCTION_FLY_APP,
        "fly_image_ref": IMAGE_REF,
        "fly_machine_version": "42",
        "web_origin": verifier.PRODUCTION_WEB_ORIGIN,
        "supabase_project_ref": PRODUCTION_REF,
        "jwt_verification_configured": True,
        "jwt_verification_mode": "jwks",
        "jwt_verification_project_ref": PRODUCTION_REF,
        "write_wave": "none",
        "staging_write_wave": "none",
        "business_data_write_wave_active": False,
        "production_business_write_policy": "read_only",
        "security_denial_audit_logging_required": True,
        "public_live_writes_enabled": False,
        "public_live_production_override_enabled": False,
        "expected_migration_contract": MIGRATION_CONTRACT_FINGERPRINT,
        "expected_migration_head": REMOTE_MIGRATION_HEAD,
        "expected_migration_profile": MIGRATION_PROFILE,
        "cors_allowed_origins": list(verifier.PRODUCTION_ALLOWED_ORIGINS),
        "cors_allowed_origin_regex": None,
        "feature_flags": features,
        "feature_flag_fingerprint": verifier.feature_flag_fingerprint(features),
        "controlled_write_flags": controlled,
        "controlled_write_flag_fingerprint": verifier.feature_flag_fingerprint(
            controlled
        ),
        "write_prerequisites": {
            "service_role_configured": True,
            "api_audit_required": True,
            "worker_run_log_required": True,
            "email_mode": "dry_run",
            "live_player_update_email_enabled": False,
        },
    }


def _fly_secrets() -> list[dict[str, str]]:
    return [
        {
            "Name": name,
            "Digest": f"digest-{index}",
            "DeploymentStatus": "Deployed",
        }
        for index, name in enumerate(verifier.PRODUCTION_RUNTIME_SECRET_NAMES)
    ]


def _machine(
    *,
    machine_id: str = "one",
    state: str = "started",
    image: str = IMAGE_REF,
    digest: str = IMAGE_DIGEST,
) -> dict:
    return {
        "id": machine_id,
        "state": state,
        "config": {"image": image},
        "image_ref": {
            "registry": "registry.fly.io",
            "repository": verifier.PRODUCTION_FLY_APP,
            "digest": digest,
        },
    }


def test_production_fly_config_is_exact_read_only_policy() -> None:
    assert verifier.production_fly_config_errors(ROOT / "fly.toml") == []

    config = tomllib.loads((ROOT / "fly.toml").read_text(encoding="utf-8"))
    assert config["app"] == verifier.PRODUCTION_FLY_APP
    assert config["primary_region"] == verifier.PRODUCTION_FLY_REGION
    assert config["env"]["JUPR_PRODUCTION_WRITE_POLICY"] == "read_only"
    assert config["env"]["JUPR_STAGING_WRITE_WAVE"] == "none"
    assert all(
        config["env"][name] == "0" for name in verifier.PRODUCTION_FEATURE_FLAGS
    )


def test_predeploy_fly_config_fingerprint_binds_exact_production_config(
    tmp_path: Path,
) -> None:
    fingerprint = verifier.predeploy_fly_config_fingerprint(ROOT / "fly.toml")
    assert re.fullmatch(r"[0-9a-f]{64}", fingerprint)

    foreign = tmp_path / "fly.toml"
    foreign.write_text('app = "another-app"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="exact production app"):
        verifier.predeploy_fly_config_fingerprint(foreign)


def test_production_feature_projection_covers_every_runtime_flag() -> None:
    discovered: set[str] = set()
    for source_root in ("services", "jupr_app"):
        for path in (ROOT / source_root).rglob("*.py"):
            discovered.update(
                re.findall(
                    r"JUPR_ENABLE_[A-Z0-9_]+",
                    path.read_text(encoding="utf-8"),
                )
            )

    assert discovered == set(verifier.PRODUCTION_FEATURE_FLAGS)


def test_direct_singles_uploader_gate_is_projected_off_in_production() -> None:
    flag = "JUPR_ENABLE_NEXT_ADMIN_MATCH_UPLOADER_SINGLES"

    assert flag in verifier.PRODUCTION_FEATURE_FLAGS
    assert verifier.expected_production_feature_flags()[flag] is False
    config = tomllib.loads((ROOT / "fly.toml").read_text(encoding="utf-8"))
    assert config["env"][flag] == "0"


def test_match_log_destructive_gate_is_projected_off_in_production() -> None:
    flag = "JUPR_ENABLE_NEXT_ADMIN_MATCH_LOG_DESTRUCTIVE"

    assert flag in verifier.PRODUCTION_FEATURE_FLAGS
    assert verifier.expected_production_feature_flags()[flag] is False
    config = tomllib.loads((ROOT / "fly.toml").read_text(encoding="utf-8"))
    assert config["env"][flag] == "0"


def test_production_fly_config_rejects_enabled_or_missing_feature_flag(
    tmp_path: Path,
) -> None:
    text = (ROOT / "fly.toml").read_text(encoding="utf-8")
    changed = text.replace(
        'JUPR_ENABLE_NEXT_ADMIN_SCORE_ENTRY = "0"',
        'JUPR_ENABLE_NEXT_ADMIN_SCORE_ENTRY = "1"',
    )
    path = tmp_path / "fly.toml"
    path.write_text(changed, encoding="utf-8")

    assert any(
        "JUPR_ENABLE_NEXT_ADMIN_SCORE_ENTRY" in error
        for error in verifier.production_fly_config_errors(path)
    )


def test_repository_migration_inventory_and_reviewed_profile_are_deterministic() -> None:
    versions = verifier.expected_migration_versions(ROOT / "supabase/migrations")
    names = verifier.expected_migration_names(ROOT / "supabase/migrations")
    contract = verifier.load_migration_contract(
        ROOT / "config/production_migration_contract.json",
        ROOT / "supabase/migrations",
    )

    assert len(versions) == 181
    assert "reviewed_team_closeout" in contract["required_ledger_names"]
    assert "preserve_director_team_podium" in contract["required_ledger_names"]
    assert "tournament_scoped_player_resolution" in contract["required_ledger_names"]
    assert "admin_manage_public_round_robins" in contract["required_ledger_names"]
    assert "20261114223140" in versions
    assert "interclub_organizer_managed" in contract["required_ledger_names"]
    assert "20261111223919" in versions
    assert "complete_matching_partner_reservations" in contract["required_ledger_names"]
    assert "20261108234006" in versions
    assert "badge_queue_worker_leases" in contract["required_ledger_names"]
    assert {"20261109011000", "20261109011100"}.issubset(versions)
    assert {"tournament_combined_division_draws", "combined_division_live_guards"}.issubset(contract["required_ledger_names"])
    assert "20261030224214" in versions
    assert "public_registration_withdrawal" in contract["required_ledger_names"]
    assert "20261030183226" in versions
    assert "starting_rating_review" in contract["required_ledger_names"]
    assert {"20261109004103", "20261109004104", "20261109004105"}.issubset(versions)
    assert {
        "badge_conflicts_are_not_serialization_failures",
        "unrated_match_activity",
        "restrict_team_match_admin_rpc_execution",
    }.issubset(contract["required_ledger_names"])
    assert "play_generator_operation_surface" in contract["required_ledger_names"]
    assert "round_robin_hub_atomic_operations" in contract["required_ledger_names"]
    assert "round_robin_hub_participant_identities" in contract["required_ledger_names"]
    assert "round_robin_hub_public_checkin" in contract["required_ledger_names"]
    assert "round_robin_hub_shared_courts" in contract["required_ledger_names"]
    assert "20261028230610" in versions
    assert "round_robin_operation_recovery" in contract["required_ledger_names"]
    assert "league_weekly_highlights" in contract["required_ledger_names"]
    assert "20261026043617" in versions
    assert "20261023052802" in versions
    assert "20261021144253" in versions
    assert "20261020033713" in versions
    assert {"weekly_recap_builder", "weekly_recap_engagement"}.issubset(contract["required_ledger_names"])
    assert "20261019053313" in versions
    assert "tournament_team_division_transfer" in contract["required_ledger_names"]
    assert "20261109004102" in versions
    assert "club_sponsor_directory" in contract["required_ledger_names"]
    assert "20261016152836" in versions
    assert "reconcile_player_game_activity" in contract["required_ledger_names"]
    assert "20261012215450" in versions
    assert "registration_attempt_history" in contract["required_ledger_names"]
    assert "20261109004101" in versions
    assert "player_activity_leaderboard_visibility" in contract["required_ledger_names"]
    assert "restore_daily_player_inactivity" in contract["required_ledger_names"]
    assert "player_game_activity_only" in contract["required_ledger_names"]
    assert "20260930170956" in versions
    assert "event_season_history" in contract["required_ledger_names"]
    assert "event_season_deleted_draft_cleanup" in contract["required_ledger_names"]
    assert "20260930072606" in versions
    assert "interclub_season_trophies" in contract["required_ledger_names"]
    assert "20260923215248" in versions
    assert "interclub_meet_signup_gender" in names
    assert {"20260923201534", "20260923203433"}.issubset(versions)
    assert {"interclub_meet_signup_queues", "interclub_meet_signup_lookup_index"}.issubset(contract["required_ledger_names"])
    assert "20260923003009" in versions
    assert "tournament_gender_eligibility_reviews" in contract["required_ledger_names"]
    assert "20260922174500" in versions
    assert "interclub_inline_player_registration" in contract["required_ledger_names"]
    assert {"20260922161246", "20260922161655"}.issubset(versions)
    assert {"interclub_late_player_requests", "interclub_meet_schedule_adjustments"}.issubset(contract["required_ledger_names"])
    assert "20260921195223" in versions
    assert "interclub_allow_play_up" in contract["required_ledger_names"]
    assert "20260921184507" in versions
    assert "admin_personal_notifications" in contract["required_ledger_names"]
    assert {"complete_registration_cancellation", "registration_cancellation_audit_policies"}.issubset(contract["required_ledger_names"])
    assert {"20260916052824", "20260916060108"}.issubset(versions)
    assert "20260909203736" in versions
    assert "20260919035344" in versions
    assert "interclub_player_interest_and_availability" in contract["required_ledger_names"]
    assert "20260921170349" in versions
    assert "20260921180113" in versions
    assert "interclub_commissioner_registration_window" in contract["required_ledger_names"]
    assert "interclub_pool_profile_matching_bulk_add" in contract["required_ledger_names"]
    assert {"20260906004056", "20260906005541", "20260906052216", "20260908052027", "20260908060747", "20260908060948", "20260908151701", "20260908173710"}.issubset(versions)
    assert versions[-62:] == (
        "20261030010000",
        "20261030183226",
        "20261030224214",
        "20261101000000",
        "20261102000000",
        "20261103000000",
        "20261104000000",
        "20261105000000",
        "20261106000000",
        "20261107000000",
        "20261108000000",
        "20261108003000",
        "20261108010000",
        "20261108013000",
        "20261108014000",
        "20261108015000",
        "20261108016000",
        "20261108017000",
        "20261108018000",
        "20261108019000",
        "20261108020000",
        "20261108021000",
        "20261108022000",
        "20261108022500",
        "20261108023000",
        "20261108024000",
        "20261108025000",
        "20261108026000",
        "20261108027000",
        "20261108028000",
        "20261108234006",
        "20261109000000",
        "20261109001000",
        "20261109001100",
        "20261109001200",
        "20261109001300",
        "20261109001400",
        "20261109004000",
        "20261109004100",
        "20261109004101",
        "20261109004102",
        "20261109004103",
        "20261109004104",
        "20261109004105",
        "20261109010000",
        "20261109010100",
        "20261109010200",
        "20261109010300",
        "20261109011000",
        "20261109011100",
        "20261109011200",
        "20261111200814",
        "20261111223919",
        "20261114223140",
        "20261116224208",
        "20261126030000",
        "20261126031000",
        "20261126120000",
        "20261204152459",
        "20261222215856",
        "20270101040506",
        "20270101045105",
    )
    assert {"20260908155131", "20260908164204"}.issubset(versions)
    assert "player_public_aliases" in contract["required_ledger_names"]
    assert {"tournament_team_open_roster_spots", "reopen_four_player_team_after_withdrawal"}.issubset(contract["required_ledger_names"])
    assert len(names) == 181
    assert "admin_tournament_registration_player_link" in contract["required_ledger_names"]
    assert all("XX" not in version for version in versions)
    assert len(contract["required_ledger_names"]) == 181
    assert "managed_interclub_club_entries" in contract["required_ledger_names"]
    assert "immediate_player_game_reactivation" in contract["required_ledger_names"]
    assert "interclub_conflicts_are_not_serialization_failures" in contract["required_ledger_names"]
    assert {"interclub_competition_operations", "southern_bcs_eligibility", "interclub_rating_ledger", "interclub_publication_review_guard", "interclub_meet_overlap_guard", "southern_bcs_missing_pairing_rosters", "interclub_lineup_refresh_deadline_guard"}.issubset(contract["required_ledger_names"])
    assert {"public_club_sites", "public_club_directory_sort"}.issubset(contract["required_ledger_names"])
    assert "partner_email_invitations" in contract["required_ledger_names"]
    assert {"club_staff_scopes", "pcs_platform_onboarding", "club_admin_settings", "staff_invitations", "staff_invitation_verified_identity", "interclub_participation_rosters", "interclub_meet_rosters", "interclub_setup_wizard", "interclub_club_invitations"}.issubset(contract["required_ledger_names"])
    assert {"fix_combined_rating_registration_save", "fix_team_tournament_touch_row_fields"}.issubset(contract["required_ledger_names"])
    assert "tournament_sponsor_logo_storage" in contract["required_ledger_names"]
    assert "rating_calculation_versioning" in contract["required_ledger_names"]
    assert "badge_plain_requirements" in contract["required_ledger_names"]
    assert "tournament_complete_registration_editor" in contract[
        "required_ledger_names"
    ]
    assert "tournament_day_roster_authority" in contract[
        "required_ledger_names"
    ]
    assert "manual_tournament_day_court_assignment" in contract[
        "required_ledger_names"
    ]
    assert "tournament_day_court_reservations" in contract[
        "required_ledger_names"
    ]
    assert "tournament_day_court_reservations_fk_index" in contract[
        "required_ledger_names"
    ]
    assert "tournament_team_retirement_results" in contract[
        "required_ledger_names"
    ]
    assert "tournament_podium_row_versions" in contract[
        "required_ledger_names"
    ]
    assert "tournament_podium_badge_catalog" in contract[
        "required_ledger_names"
    ]
    assert "tournament_playoff_round_scoring" in contract[
        "required_ledger_names"
    ]
    assert "tournament_best_of_three_game_scores" in contract[
        "required_ledger_names"
    ]
    assert "fix_tournament_day_score_id_types" in contract[
        "required_ledger_names"
    ]
    assert "independent_singles_registration_rating" in contract[
        "required_ledger_names"
    ]
    assert "transactional_bulk_tournament_check_in" in contract[
        "required_ledger_names"
    ]
    assert {
        "tournament_draw_pools",
        "tournament_pool_schedule_recovery",
        "tournament_pool_playoff_progression",
    }.issubset(contract["required_ledger_names"])
    assert contract["allow_additional_ledger_names"] is False
    assert contract["schema_contract_only_repository_migrations"] == (
        "tournament_registrations_player_id_postgrest_reload",
    )


def test_repository_migration_inventory_rejects_new_non_numeric_placeholders(
    tmp_path: Path,
) -> None:
    (tmp_path / "20260101000000_valid.sql").write_text("select 1;", encoding="utf-8")
    (tmp_path / "future_placeholder.sql").write_text("select 1;", encoding="utf-8")

    with pytest.raises(ValueError, match="future_placeholder.sql"):
        verifier.expected_migration_versions(tmp_path)


def test_reviewed_migration_contract_is_bound_to_sql_bytes(tmp_path: Path) -> None:
    migrations = tmp_path / "migrations"
    shutil.copytree(ROOT / "supabase/migrations", migrations)
    target = migrations / "20260719155515_server_only_data_api_lockdown.sql"
    target.write_text(
        target.read_text(encoding="utf-8") + "\n-- changed after review\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="stale for repository migration SQL"):
        verifier.load_migration_contract(
            ROOT / "config/production_migration_contract.json",
            migrations,
        )


@pytest.mark.parametrize("missing_name", [
    "reopen_four_player_team_after_withdrawal",
    "managed_interclub_club_entries",
    "tournament_team_open_roster_spots",
    "interclub_organizer_managed",
    "immediate_player_game_reactivation",
    "badge_queue_worker_leases",
    "weekly_recap_engagement",
    "public_registration_withdrawal",
    "starting_rating_review",
    "play_generator_operation_surface",
    "round_robin_hub_atomic_operations",
    "round_robin_hub_participant_identities",
    "round_robin_hub_public_checkin",
    "round_robin_operation_recovery",
    "badge_conflicts_are_not_serialization_failures",
    "unrated_match_activity",
    "restrict_team_match_admin_rpc_execution",
    "tournament_draw_pools",
    "tournament_pool_schedule_recovery",
    "tournament_pool_playoff_progression",
])
def test_audit_fix_migrations_are_required_in_the_deployment_ledger(missing_name: str) -> None:
    required_names = MIGRATION_CONTRACT["required_ledger_names"]
    remote = [
        (f"20260101{index:06d}", name)
        for index, name in enumerate(required_names)
        if name != missing_name
    ]
    errors = verifier.migration_ledger_errors(
        required_names, remote,
        allow_additional_names=MIGRATION_CONTRACT["allow_additional_ledger_names"],
    )
    assert any("missing" in error.lower() and missing_name in error for error in errors)


def test_migration_ledger_uses_reviewed_logical_names_not_filename_versions() -> None:
    expected = ("first_contract", "second_contract")
    remote = [
        ("20260720033650", "first_contract"),
        ("20260720123402", "second_contract"),
    ]

    assert verifier.migration_ledger_errors(expected, remote) == []
    missing = verifier.migration_ledger_errors(expected, remote[:1])
    assert any("missing" in error.lower() for error in missing)

    additional = verifier.migration_ledger_errors(
        expected,
        [*remote, ("20250101000000", "unreviewed_contract")],
    )
    assert any("outside the reviewed" in error.lower() for error in additional)
    assert (
        verifier.migration_ledger_errors(
            expected,
            [*remote, ("20250101000000", "unreviewed_contract")],
            allow_additional_names=True,
        )
        == []
    )

    duplicate = verifier.migration_ledger_errors(
        expected,
        [*remote, ("20260720130000", "first_contract")],
    )
    assert any("repeats logical names" in error.lower() for error in duplicate)

    parsed, invalid_rows = verifier.parse_remote_migration_ledger(
        [
            "20260720033650\tfirst_contract",
            "2026XX\tbad",
        ]
    )
    assert parsed == [("20260720033650", "first_contract")]
    assert invalid_rows == ["2026XX\tbad"]


def test_migration_schema_contract_requires_hotfix_shape_and_no_duplicates() -> None:
    valid = {
        "tournament_registrations_player_id_column": True,
        "idx_tournament_registrations_player_id": True,
        "uq_tournament_registrations_tournament_player": True,
        "tournament_player_duplicate_groups": 0,
    }
    assert verifier.migration_schema_contract_errors(valid) == []
    assert verifier.migration_schema_contract_errors(
        {
            **valid,
            "uq_tournament_registrations_tournament_player": False,
            "tournament_player_duplicate_groups": 1,
        }
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            f"postgresql://postgres:secret@db.{PRODUCTION_REF}.supabase.co:5432/postgres",
            PRODUCTION_REF,
        ),
        (
            "postgres://"
            f"postgres.{PRODUCTION_REF}:secret@aws-0-us-east-1.pooler.supabase.com:6543/postgres",
            PRODUCTION_REF,
        ),
        (f"postgresql://postgres:secret@db.{PRODUCTION_REF}.supabase.co/postgres", None),
        (
            f"postgresql://postgres:secret@db.{PRODUCTION_REF}.supabase.co:5432/other",
            None,
        ),
    ],
)
def test_database_url_project_ref_is_fail_closed(
    url: str, expected: str | None
) -> None:
    assert verifier.database_url_project_ref(url) == expected


def test_preflight_accepts_only_matching_protected_project_and_config() -> None:
    errors, migrations = verifier.preflight_errors(
        _production_env(),
        config_path=ROOT / "fly.toml",
        migrations_dir=ROOT / "supabase/migrations",
    )

    assert errors == []
    assert migrations[-1] == "20270101045105"

    wrong_project_errors, _ = verifier.preflight_errors(
        _production_env(
            SUPABASE_URL="https://zzzzzzzzzzzzzzzzzzzz.supabase.co"
        ),
        config_path=ROOT / "fly.toml",
        migrations_dir=ROOT / "supabase/migrations",
    )
    assert any("protected production project" in error for error in wrong_project_errors)

    staging_errors, _ = verifier.preflight_errors(
        _production_env(
            EXPECTED_SUPABASE_PROJECT_REF="sijpxjxvdtrehmqvirfi",
            SUPABASE_URL="https://sijpxjxvdtrehmqvirfi.supabase.co",
            SUPABASE_DATABASE_URL=(
                "postgresql://postgres:secret@"
                "db.sijpxjxvdtrehmqvirfi.supabase.co:5432/postgres"
            ),
        ),
        config_path=ROOT / "fly.toml",
        migrations_dir=ROOT / "supabase/migrations",
    )
    assert any("staging Supabase project" in error for error in staging_errors)


def test_runtime_identity_requires_exact_sha_image_project_and_read_only_policy() -> None:
    errors = verifier.runtime_identity_errors(
        _health_payload(),
        candidate_sha=CANDIDATE_SHA,
        expected_project_ref=PRODUCTION_REF,
        expected_migration_head=REMOTE_MIGRATION_HEAD,
        expected_migration_contract=MIGRATION_CONTRACT_FINGERPRINT,
        expected_migration_profile=MIGRATION_PROFILE,
        fly_machines=[
            _machine(),
            _machine(machine_id="stopped", state="stopped"),
            {
                "id": "destroyed",
                "state": "destroyed",
                "config": {"image": "registry.fly.io/juprleagues-api:old"},
            },
        ],
        fly_secrets=_fly_secrets(),
    )
    assert errors == []

    unsafe = _health_payload()
    unsafe["production_business_write_policy"] = "enabled"
    unsafe["business_data_write_wave_active"] = True
    unsafe["feature_flags"] = {
        **unsafe["feature_flags"],
        "JUPR_ENABLE_NEXT_ADMIN_SCORE_ENTRY": True,
    }
    unsafe_errors = verifier.runtime_identity_errors(
        unsafe,
        candidate_sha=CANDIDATE_SHA,
        expected_project_ref=PRODUCTION_REF,
        expected_migration_head=REMOTE_MIGRATION_HEAD,
        expected_migration_contract=MIGRATION_CONTRACT_FINGERPRINT,
        expected_migration_profile=MIGRATION_PROFILE,
        fly_machines=[_machine()],
        fly_secrets=_fly_secrets(),
    )
    assert any("production_business_write_policy" in error for error in unsafe_errors)
    assert any("feature_flags" in error for error in unsafe_errors)


def test_predeploy_snapshot_preserves_exact_image_and_sha_pair() -> None:
    health = _health_payload()
    errors, snapshot = verifier.predeploy_rollback_snapshot(
        health,
        {"Machines": [_machine()]},
        fly_config_sha256=FLY_CONFIG_SHA,
    )

    assert errors == []
    assert snapshot == {
        "fly_app": verifier.PRODUCTION_FLY_APP,
        "git_commit_sha": CANDIDATE_SHA,
        "image_build_git_sha": CANDIDATE_SHA,
        "fly_image_ref": IMAGE_REF,
        "fly_image_digest": IMAGE_DIGEST,
        "fly_immutable_image_ref": IMMUTABLE_IMAGE_REF,
        "fly_config_sha256": FLY_CONFIG_SHA,
    }

    legacy = {**health, "git_commit_sha": None, "image_build_git_sha": None}
    legacy_errors, _ = verifier.predeploy_rollback_snapshot(
        legacy,
        {"Machines": [_machine()]},
        fly_config_sha256=FLY_CONFIG_SHA,
    )
    assert any("no exact git sha" in error.lower() for error in legacy_errors)
    assert any("image-build git sha" in error.lower() for error in legacy_errors)


def test_runtime_identity_rejects_image_or_secret_inventory_mismatch() -> None:
    errors = verifier.runtime_identity_errors(
        _health_payload(),
        candidate_sha=CANDIDATE_SHA,
        expected_project_ref=PRODUCTION_REF,
        expected_migration_head=REMOTE_MIGRATION_HEAD,
        expected_migration_contract=MIGRATION_CONTRACT_FINGERPRINT,
        expected_migration_profile=MIGRATION_PROFILE,
        fly_machines=[
            _machine(image="registry.fly.io/juprleagues-api:different")
        ],
        fly_secrets=[],
    )

    assert any("image ref" in error.lower() for error in errors)
    assert any("secret inventory" in error.lower() for error in errors)

    mixed_machine_errors = verifier.runtime_identity_errors(
        _health_payload(),
        candidate_sha=CANDIDATE_SHA,
        expected_project_ref=PRODUCTION_REF,
        expected_migration_head=REMOTE_MIGRATION_HEAD,
        expected_migration_contract=MIGRATION_CONTRACT_FINGERPRINT,
        expected_migration_profile=MIGRATION_PROFILE,
        fly_machines=[
            _machine(machine_id="valid"),
            _machine(
                machine_id="foreign",
                image="registry.fly.io/another-app:deployment-02",
            ),
        ],
        fly_secrets=_fly_secrets(),
    )
    assert any(
        "foreign image reference" in error.lower()
        for error in mixed_machine_errors
    )

    forbidden_secrets = [
        *_fly_secrets(),
        {"Name": "JUPR_ALLOWED_ORIGIN_REGEX", "Digest": "forbidden"},
    ]
    assert any(
        "forbidden names" in error.lower()
        for error in verifier.secret_inventory_errors(forbidden_secrets)
    )

    staged = _fly_secrets()
    staged[0] = {**staged[0], "DeploymentStatus": "Staged"}
    assert any(
        "staged, partial, or unknown" in error.lower()
        for error in verifier.pending_secret_errors(staged)
    )
    assert verifier.safe_secret_convergence_errors(staged) == []
    assert verifier.safe_secret_convergence_errors(
        [
            *staged,
            {
                "Name": "EXTERNAL_PENDING_SECRET",
                "DeploymentStatus": "Staged",
            },
        ]
    )


def test_runtime_identity_checks_starting_machines_and_immutable_digest() -> None:
    common = {
        "candidate_sha": CANDIDATE_SHA,
        "expected_project_ref": PRODUCTION_REF,
        "expected_migration_head": REMOTE_MIGRATION_HEAD,
        "expected_migration_contract": MIGRATION_CONTRACT_FINGERPRINT,
        "expected_migration_profile": MIGRATION_PROFILE,
        "fly_secrets": _fly_secrets(),
    }

    assert verifier.runtime_identity_errors(
        _health_payload(),
        fly_machines=[_machine(state="starting")],
        **common,
    ) == []

    mixed_errors = verifier.runtime_identity_errors(
        _health_payload(),
        fly_machines=[
            _machine(machine_id="started"),
            _machine(
                machine_id="starting",
                state="starting",
                image="registry.fly.io/juprleagues-api:different",
                digest="sha256:" + ("2" * 64),
            ),
        ],
        **common,
    )
    assert any("one exact image" in error.lower() for error in mixed_errors)

    stale_stopped_errors = verifier.runtime_identity_errors(
        _health_payload(),
        fly_machines=[
            _machine(machine_id="started"),
            _machine(
                machine_id="stopped",
                state="stopped",
                image="registry.fly.io/juprleagues-api:old",
                digest="sha256:" + ("2" * 64),
            ),
        ],
        **common,
    )
    assert any("one exact image" in error.lower() for error in stale_stopped_errors)

    missing_digest_errors = verifier.runtime_identity_errors(
        _health_payload(),
        fly_machines=[
            {
                "id": "starting",
                "state": "starting",
                "config": {"image": IMAGE_REF},
                "image_ref": {
                    "registry": "registry.fly.io",
                    "repository": verifier.PRODUCTION_FLY_APP,
                },
            }
        ],
        **common,
    )
    assert any("immutable image digest" in error.lower() for error in missing_digest_errors)

    foreign_registry = _machine()
    foreign_registry["image_ref"] = {
        **foreign_registry["image_ref"],
        "repository": "another-app",
    }
    foreign_registry_errors = verifier.runtime_identity_errors(
        _health_payload(),
        fly_machines=[foreign_registry],
        **common,
    )
    assert any(
        "foreign image registry or repository" in error.lower()
        for error in foreign_registry_errors
    )

    conflicting_digest = _machine(image=IMMUTABLE_IMAGE_REF)
    conflicting_digest["image_ref"] = {
        **conflicting_digest["image_ref"],
        "digest": "sha256:" + ("2" * 64),
    }
    conflicting_digest_errors = verifier.runtime_identity_errors(
        _health_payload(),
        fly_machines=[conflicting_digest],
        **common,
    )
    assert any(
        "conflicting configured and immutable image digests" in error.lower()
        for error in conflicting_digest_errors
    )


def test_final_runtime_attests_candidate_or_exact_immutable_rollback() -> None:
    snapshot = {
        "fly_app": verifier.PRODUCTION_FLY_APP,
        "git_commit_sha": "b" * 40,
        "image_build_git_sha": "b" * 40,
        "fly_image_ref": "registry.fly.io/juprleagues-api:previous",
        "fly_image_digest": "sha256:" + ("3" * 64),
        "fly_immutable_image_ref": (
            "registry.fly.io/juprleagues-api@sha256:" + ("3" * 64)
        ),
    }

    assert verifier.final_runtime_errors(
        _health_payload(),
        candidate_sha=CANDIDATE_SHA,
        promotion_accepted=True,
        expected_project_ref=PRODUCTION_REF,
        expected_migration_head=REMOTE_MIGRATION_HEAD,
        expected_migration_contract=MIGRATION_CONTRACT_FINGERPRINT,
        expected_migration_profile=MIGRATION_PROFILE,
        rollback_snapshot=snapshot,
        fly_machines=[_machine()],
        fly_secrets=_fly_secrets(),
    ) == []

    rolled_back_health = {
        **_health_payload(),
        "git_commit_sha": "b" * 40,
        "image_build_git_sha": "b" * 40,
        "fly_image_ref": "registry.fly.io/juprleagues-api:rollback-release",
    }
    rolled_back_machine = _machine(
        image=rolled_back_health["fly_image_ref"],
        digest=snapshot["fly_image_digest"],
    )
    assert verifier.final_runtime_errors(
        rolled_back_health,
        candidate_sha=CANDIDATE_SHA,
        promotion_accepted=False,
        expected_project_ref=PRODUCTION_REF,
        expected_migration_head=REMOTE_MIGRATION_HEAD,
        expected_migration_contract=MIGRATION_CONTRACT_FINGERPRINT,
        expected_migration_profile=MIGRATION_PROFILE,
        rollback_snapshot=snapshot,
        fly_machines=[rolled_back_machine],
        fly_secrets=_fly_secrets(),
    ) == []

    stale_sha_errors = verifier.final_runtime_errors(
        _health_payload(),
        candidate_sha=CANDIDATE_SHA,
        promotion_accepted=False,
        expected_project_ref=PRODUCTION_REF,
        expected_migration_head=REMOTE_MIGRATION_HEAD,
        expected_migration_contract=MIGRATION_CONTRACT_FINGERPRINT,
        expected_migration_profile=MIGRATION_PROFILE,
        rollback_snapshot=snapshot,
        fly_machines=[rolled_back_machine],
        fly_secrets=_fly_secrets(),
    )
    assert any("git_commit_sha" in error for error in stale_sha_errors)
    assert any("image_build_git_sha" in error for error in stale_sha_errors)

    unsafe_final = _health_payload()
    unsafe_final["feature_flags"] = {
        **unsafe_final["feature_flags"],
        "JUPR_ENABLE_NEXT_ADMIN_SCORE_ENTRY": True,
    }
    unsafe_final["write_prerequisites"] = {
        **unsafe_final["write_prerequisites"],
        "email_mode": "live",
    }
    unsafe_final_errors = verifier.final_runtime_errors(
        unsafe_final,
        candidate_sha=CANDIDATE_SHA,
        promotion_accepted=True,
        expected_project_ref=PRODUCTION_REF,
        expected_migration_head=REMOTE_MIGRATION_HEAD,
        expected_migration_contract=MIGRATION_CONTRACT_FINGERPRINT,
        expected_migration_profile=MIGRATION_PROFILE,
        rollback_snapshot=snapshot,
        fly_machines=[_machine()],
        fly_secrets=_fly_secrets(),
    )
    assert any("feature_flags" in error for error in unsafe_final_errors)
    assert any("email mode" in error.lower() for error in unsafe_final_errors)


def test_openapi_and_cors_verifiers_require_exact_contract() -> None:
    assert (
        verifier.openapi_errors(
            {
                "openapi": "3.1.0",
                "info": {"title": "JUPR API"},
                "paths": {"/health": {"get": {}}},
            }
        )
        == []
    )
    assert verifier.openapi_errors({"openapi": "2.0", "paths": {}})

    headers = {
        origin: (
            "HTTP/2 200\n"
            f"access-control-allow-origin: {origin}\n"
            "access-control-allow-credentials: true\n"
            "access-control-allow-methods: GET, POST, OPTIONS\n"
        )
        for origin in verifier.PRODUCTION_ALLOWED_ORIGINS
    }
    assert verifier.cors_header_errors(headers) == []
    headers[verifier.PRODUCTION_ALLOWED_ORIGINS[0]] = "HTTP/2 200\n"
    assert verifier.cors_header_errors(headers)

    blocked = {
        verifier.PRODUCTION_FLY_ORIGIN: "HTTP/2 400\ncontent-type: text/plain\n",
        verifier.PRODUCTION_API_ORIGIN: "HTTP/2 400\ncontent-type: text/plain\n",
    }
    assert verifier.disallowed_cors_header_errors(blocked) == []
    blocked[verifier.PRODUCTION_API_ORIGIN] = (
        "HTTP/2 200\n"
        "access-control-allow-origin: https://not-allowed.invalid\n"
    )
    assert verifier.disallowed_cors_header_errors(blocked)


def test_public_database_read_verifier_requires_safe_leaderboard_contract() -> None:
    payload = {
        "club": {"id": "tres_palapas", "slug": "tres-palapas"},
        "scopes": [{"name": "OVERALL", "label": "Overall"}],
        "summary": {"players": 0},
        "leaderboard": [],
        "pagination": {"total": 0, "offset": 0, "limit": 1, "has_more": False},
    }

    assert verifier.public_database_read_errors(payload) == []
    assert verifier.public_database_read_errors(
        {**payload, "club": {"slug": "wrong"}, "leaderboard": None}
    )


def test_production_identity_reads_retry_transient_failures() -> None:
    workflow = (ROOT / ".github/workflows/fly_api_deploy.yml").read_text()
    reads = workflow.split("      - name: Collect deployed production identity", 1)[1]
    reads = reads.split("          flyctl machines list", 1)[0]
    assert "verification_get=(curl --fail --silent --show-error --retry 3 --retry-max-time 120)" in reads
    assert reads.count('"${verification_get[@]}"') == 3
    leaderboard_read = reads.rsplit('"${verification_get[@]}"', 1)[1]
    assert "--max-time 60" in leaderboard_read
    assert "$PRODUCTION_FLY_ORIGIN/clubs/tres-palapas/leaderboards?limit=1" in leaderboard_read
    assert "--retry-all-errors" not in reads


def test_production_workflow_is_exact_candidate_and_never_creates_or_retargets_app() -> None:
    workflow = (
        ROOT / ".github/workflows/fly_api_deploy.yml"
    ).read_text(encoding="utf-8")

    assert workflow.startswith("name: Deploy FastAPI production to Fly\n")
    assert "environment: production" in workflow
    assert "FLY_APP_NAME: juprleagues-api" in workflow
    assert "PRODUCTION_SUPABASE_PROJECT_REF" in workflow
    assert "SUPABASE_PROD_DATABASE_URL" in workflow
    assert "FLY_SSH_TOKEN" in workflow
    assert "PRODUCTION_SOURCE_BRANCH: rollback-feb8" in workflow
    assert "ref: rollback-feb8" in workflow
    assert "github.event.repository.default_branch" not in workflow
    assert (
        "EXPECTED_MIGRATION_HEAD: "
        "${{ vars.PRODUCTION_MIGRATION_LEDGER_HEAD }}"
    ) in workflow
    assert 'if [ "$GITHUB_REF" != "refs/heads/$PRODUCTION_SOURCE_BRANCH" ]; then' in workflow
    assert '"$HEAD_SHA" != "$GITHUB_SHA"' in workflow
    assert '"$HEAD_SHA" != "$PRODUCTION_SHA"' in workflow
    assert '"$HEAD_SHA" != "$CANDIDATE_SHA_INPUT"' in workflow
    assert "apps create" not in workflow
    assert "setup-flyctl@master" not in workflow
    assert "app_name:" not in workflow
    assert "primary_region:" not in workflow
    assert "custom_domain:" not in workflow
    assert "|| true" not in workflow


def test_production_workflow_verifies_database_runtime_cors_and_final_write_policy() -> None:
    workflow = (
        ROOT / ".github/workflows/fly_api_deploy.yml"
    ).read_text(encoding="utf-8")

    assert workflow.count(
        "select version || E'\\t' || coalesce(name, '') "
        "from supabase_migrations.schema_migrations order by version"
    ) == 2
    assert workflow.count(
        "'tournament_player_duplicate_groups'"
    ) == 2
    assert "config/production_migration_contract.json" in workflow
    assert "deployment_verifier.py preflight" in workflow
    assert "deployment_verifier.py migrations" in workflow
    assert "deployment_verifier.py snapshot" in workflow
    assert "deployment_verifier.py secrets" in workflow
    assert "deployment_verifier.py runtime" in workflow
    assert "deployment_verifier.py final" in workflow
    assert "deployment_verifier.py public-read" in workflow
    assert "deployment_verifier.py cors" in workflow
    assert '"JUPR_PRODUCTION_WRITE_POLICY=read_only"' in workflow
    assert '"JUPR_STAGING_WRITE_WAVE=none"' in workflow
    assert '--build-arg "JUPR_DEPLOYMENT_GIT_SHA=$GITHUB_SHA"' in workflow
    assert "flyctl machines list" in workflow
    assert "$PRODUCTION_FLY_ORIGIN/openapi.json" in workflow
    assert "$PRODUCTION_API_ORIGIN/health" in workflow
    assert 'api_origins=(' in workflow
    assert '"$PRODUCTION_FLY_ORIGIN"' in workflow
    assert '"$PRODUCTION_API_ORIGIN"' in workflow
    assert "https://not-allowed.invalid" in workflow
    assert "Establish and verify write_wave none before deploy" in workflow
    assert "Restore and attest final read-only production state" in workflow
    assert "actions/upload-artifact@v4" in workflow
    assert "production-rollback-snapshot.json" in workflow
    assert "steps.quiesce.outcome != 'skipped'" in workflow
    assert "PROMOTION_ACCEPTED:" in workflow
    assert "steps.deploy.outcome == 'success'" in workflow
    assert "steps.cors_verify.outcome == 'success'" in workflow
    assert "--promotion-accepted \"$PROMOTION_ACCEPTED\"" in workflow
    assert workflow.index("deployment_verifier.py preflight") < workflow.index(
        "flyctl deploy"
    )
    assert workflow.index("deployment_verifier.py migrations") < workflow.index(
        "flyctl deploy"
    )
    assert workflow.index("deployment_verifier.py snapshot") < workflow.index(
        "Establish and verify write_wave none before deploy"
    )
    assert workflow.index("Establish and verify write_wave none before deploy") < (
        workflow.index("flyctl deploy")
    )
    assert workflow.count("flyctl secrets set") == 2
    safe_bundles = re.findall(
        r"runtime_secrets=\(\n(?P<body>.*?)\n\s+\)",
        workflow,
        flags=re.DOTALL,
    )
    assert len(safe_bundles) == 2
    assert [
        line.strip()
        for line in safe_bundles[0].splitlines()
        if line.strip()
    ] == [
        line.strip()
        for line in safe_bundles[1].splitlines()
        if line.strip()
    ]
    assert workflow.index("flyctl secrets set") < workflow.index("flyctl deploy")
    assert workflow.rindex("flyctl secrets set") > workflow.index("flyctl deploy")
    assert '--safe-convergence-only' in workflow
    assert 'if [ "$QUIESCE_OUTCOME" != "success" ]; then' in workflow
    assert "--stage" not in workflow
    assert workflow.count("JUPR_DEPLOYMENT_GIT_SHA=") == 1
    assert "fly_immutable_image_ref" in workflow
    assert '--image "$PREDEPLOY_IMMUTABLE_IMAGE"' in workflow
    assert "flyctl config save" in workflow
    assert "fly_config_sha256" in workflow
    assert '--config "$PREDEPLOY_CONFIG"' in workflow
    assert '&& [ "$DEPLOY_OUTCOME" != "skipped" ]; then' in workflow
    assert workflow.index("--no-pending-only") < workflow.index("flyctl secrets set")
    assert workflow.count("flyctl ssh console") == 2


def test_staging_deploy_bakes_the_exact_candidate_sha_into_the_image() -> None:
    workflow = (
        ROOT / ".github/workflows/fly_api_staging_deploy.yml"
    ).read_text(encoding="utf-8")

    assert '--build-arg "JUPR_DEPLOYMENT_GIT_SHA=$GITHUB_SHA"' in workflow


def test_preflight_cli_never_prints_secret_values(tmp_path: Path) -> None:
    github_env = tmp_path / "github-env"
    secret_marker = "do-not-print-739"
    env = {
        **os.environ,
        **_production_env(
            FLY_API_TOKEN=secret_marker,
            SUPABASE_SERVICE_ROLE_KEY=secret_marker,
        ),
        "GITHUB_ENV": str(github_env),
    }
    result = subprocess.run(
        [
            sys.executable,
            "scripts/deployment_verifier.py",
            "preflight",
            "--config",
            "fly.toml",
            "--migrations-dir",
            "supabase/migrations",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert secret_marker not in result.stdout + result.stderr
    github_env_text = github_env.read_text(encoding="utf-8")
    assert (
        f"EXPECTED_MIGRATION_CONTRACT={MIGRATION_CONTRACT_FINGERPRINT}"
        in github_env_text
    )
    assert f"EXPECTED_MIGRATION_PROFILE={MIGRATION_PROFILE}" in github_env_text
    assert "EXPECTED_MIGRATION_HEAD=" not in github_env_text


def test_api_image_bakes_candidate_revision_for_runtime_cross_check() -> None:
    dockerfile = (ROOT / "Dockerfile.api").read_text(encoding="utf-8")

    assert "ARG JUPR_DEPLOYMENT_GIT_SHA=unknown" in dockerfile
    assert 'org.opencontainers.image.revision="${JUPR_DEPLOYMENT_GIT_SHA}"' in dockerfile
    assert 'JUPR_IMAGE_BUILD_GIT_SHA="${JUPR_DEPLOYMENT_GIT_SHA}"' in dockerfile
