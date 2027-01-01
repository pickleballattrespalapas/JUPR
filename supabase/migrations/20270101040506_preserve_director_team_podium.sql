-- Preserve director awards that were recorded independently of bracket results.
-- Only the existing server-owned rows can supply a ruling. The RPC still checks
-- the caller's placements, draw version, completed games and official results.
create or replace function public.calculate_tournament_team_podium(
  p_draw_id uuid
)
returns jsonb
language plpgsql
security invoker
set search_path = ''
as $$
declare
  v_draw public.tournament_event_draws%rowtype;
  v_event public.tournament_event_options%rowtype;
  v_final public.tournament_team_matchups%rowtype;
  v_bronze public.tournament_team_matchups%rowtype;
  v_seed_ids uuid[];
  v_third uuid;
  v_director_podium jsonb;
begin
  select draw.* into v_draw
    from public.tournament_event_draws draw
   where draw.id = p_draw_id
     and draw.draw_kind = 'TEAM_PARENT';
  if not found then
    raise exception using errcode = 'P0002',
      message = 'JUPR_TOURNAMENT_TEAM_DRAW_NOT_FOUND';
  end if;
  select event.* into v_event
    from public.tournament_event_options event
   where event.id = v_draw.event_option_id
     and event.tournament_id = v_draw.tournament_id::text
     and event.competition_format = 'FOUR_PLAYER_TEAM';
  if not found then
    raise exception using errcode = '22023',
      message = 'JUPR_TOURNAMENT_FOUR_PLAYER_DRAW_REQUIRED';
  end if;
  if exists (
    select 1
      from public.tournament_team_matchups matchup
     where matchup.draw_id = v_draw.id
       and matchup.status not in ('FINAL', 'VOID')
       and (
         matchup.stage = 'ROUND_ROBIN'
         or matchup.playoff_game_code in ('FINAL', 'BRONZE')
       )
  ) then
    raise exception using errcode = 'P0001',
      message = 'JUPR_TOURNAMENT_TEAM_PODIUM_MATCHUPS_INCOMPLETE';
  end if;
  with team_stats as (
    select team.id,
           team.name,
           count(matchup.id) filter (
             where matchup.winner_team_id = team.id
           )::integer as match_wins,
           count(matchup.id) filter (
             where matchup.loser_team_id = team.id
           )::integer as match_losses,
           coalesce(sum(
             case
               when matchup.team_a_id = team.id then matchup.team_a_game_wins
               when matchup.team_b_id = team.id then matchup.team_b_game_wins
               else 0
             end
           ), 0)::integer as game_wins,
           coalesce(sum(
             case
               when matchup.team_a_id = team.id then matchup.team_b_game_wins
               when matchup.team_b_id = team.id then matchup.team_a_game_wins
               else 0
             end
           ), 0)::integer as game_losses
      from public.tournament_four_player_teams team
      left join public.tournament_team_matchups matchup
        on matchup.draw_id = v_draw.id
       and matchup.stage = 'ROUND_ROBIN'
       and matchup.status = 'FINAL'
       and team.id in (matchup.team_a_id, matchup.team_b_id)
     where team.draw_id = v_draw.id
       and team.tournament_id = v_draw.tournament_id
       and team.event_option_id = v_draw.event_option_id
       and team.status = 'CONFIRMED'
       and team.eligibility_state in ('ELIGIBLE', 'NOT_REQUIRED')
     group by team.id, team.name
  ),
  ranked_stats as (
    select stats.*,
           (
             select count(*)
               from public.tournament_team_matchups head_to_head
               join team_stats opponent
                 on opponent.id = case
                   when head_to_head.team_a_id = stats.id
                     then head_to_head.team_b_id
                   else head_to_head.team_a_id
                 end
                and opponent.match_wins = stats.match_wins
                and opponent.match_losses = stats.match_losses
              where head_to_head.draw_id = v_draw.id
                and head_to_head.stage = 'ROUND_ROBIN'
                and head_to_head.status = 'FINAL'
                and head_to_head.winner_team_id = stats.id
           )::integer as tied_head_to_head_wins
      from team_stats stats
  )
  select array_agg(
           ranked.id
           order by ranked.match_wins desc,
                    ranked.match_losses,
                    ranked.tied_head_to_head_wins desc,
                    (ranked.game_wins - ranked.game_losses) desc,
                    ranked.game_wins desc,
                    lower(ranked.name),
                    ranked.id
         )
    into v_seed_ids
    from ranked_stats ranked;
  if coalesce(cardinality(v_seed_ids), 0) < 3 then
    raise exception using errcode = 'P0001',
      message = 'JUPR_TOURNAMENT_TEAM_PODIUM_SOURCE_INCOMPLETE';
  end if;

  -- A partial, mixed-source or stale award must never fall back to seeding.
  -- The two unique indexes and placement check enforce distinct places and teams.
  if exists (
    select 1 from public.tournament_four_player_podium p
     where p.draw_id = v_draw.id and p.source = 'DIRECTOR_AWARD'
  ) then
    select jsonb_agg(
             jsonb_build_object('placement', p.placement, 'team_id', p.team_id::text)
             order by p.placement
           )
      into v_director_podium
      from public.tournament_four_player_podium p
     where p.draw_id = v_draw.id
       and p.tournament_id = v_draw.tournament_id
       and p.source = 'DIRECTOR_AWARD'
       and p.team_id = any(v_seed_ids);
    if coalesce(jsonb_array_length(v_director_podium), 0) <> 3 then
      raise exception using errcode = '22023',
        message = 'JUPR_TOURNAMENT_TEAM_DIRECTOR_PODIUM_INVALID';
    end if;
  end if;

  if v_event.team_playoff_format = 'NONE' then
    if v_director_podium is not null then
      return v_director_podium;
    end if;
    return jsonb_build_array(
      jsonb_build_object('placement', 1, 'team_id', v_seed_ids[1]::text),
      jsonb_build_object('placement', 2, 'team_id', v_seed_ids[2]::text),
      jsonb_build_object('placement', 3, 'team_id', v_seed_ids[3]::text)
    );
  end if;
  select matchup.* into v_final
    from public.tournament_team_matchups matchup
   where matchup.draw_id = v_draw.id
     and matchup.stage = 'PLAYOFF'
     and matchup.playoff_game_code = 'FINAL';
  if not found or v_final.status <> 'FINAL'
     or v_final.winner_team_id is null or v_final.loser_team_id is null
     or not (v_final.winner_team_id = any(v_seed_ids))
     or not (v_final.loser_team_id = any(v_seed_ids)) then
    raise exception using errcode = 'P0001',
      message = 'JUPR_TOURNAMENT_TEAM_PODIUM_FINAL_INCOMPLETE';
  end if;
  if v_event.team_playoff_format = 'TOP_4_SEMIFINALS_WITH_BRONZE' then
    select matchup.* into v_bronze
      from public.tournament_team_matchups matchup
     where matchup.draw_id = v_draw.id
       and matchup.stage = 'PLAYOFF'
       and matchup.playoff_game_code = 'BRONZE';
    if not found or v_bronze.status <> 'FINAL'
       or v_bronze.winner_team_id is null
       or not (v_bronze.winner_team_id = any(v_seed_ids)) then
      raise exception using errcode = 'P0001',
        message = 'JUPR_TOURNAMENT_TEAM_PODIUM_BRONZE_INCOMPLETE';
    end if;
    v_third := v_bronze.winner_team_id;
  elsif v_event.team_playoff_format = 'TOP_4_SEMIFINALS' then
    select seed_id into v_third
      from unnest(v_seed_ids) with ordinality seed(seed_id, seed_number)
     where seed.seed_id in (
       select matchup.loser_team_id
         from public.tournament_team_matchups matchup
        where matchup.draw_id = v_draw.id
          and matchup.stage = 'PLAYOFF'
          and matchup.playoff_game_code in ('SF1', 'SF2')
          and matchup.status = 'FINAL'
     )
     order by seed.seed_number
     limit 1;
  else
    select seed_id into v_third
      from unnest(v_seed_ids) with ordinality seed(seed_id, seed_number)
     where seed.seed_id not in (
       v_final.winner_team_id, v_final.loser_team_id
     )
     order by seed.seed_number
     limit 1;
  end if;
  if v_third is null then
    raise exception using errcode = 'P0001',
      message = 'JUPR_TOURNAMENT_TEAM_PODIUM_THIRD_PLACE_INCOMPLETE';
  end if;
  if v_director_podium is not null then
    return v_director_podium;
  end if;
  return jsonb_build_array(
    jsonb_build_object('placement', 1, 'team_id', v_final.winner_team_id::text),
    jsonb_build_object('placement', 2, 'team_id', v_final.loser_team_id::text),
    jsonb_build_object('placement', 3, 'team_id', v_third::text)
  );
end;
$$;

revoke all on function public.calculate_tournament_team_podium(uuid)
  from public, anon, authenticated;
grant execute on function public.calculate_tournament_team_podium(uuid)
  to service_role;

create or replace function public.admin_replace_tournament_team_podium_cas(
  p_club_id text,
  p_tournament_id text,
  p_draw_id text,
  p_expected_draw_updated_at timestamptz,
  p_podium jsonb,
  p_publish boolean,
  p_reason text,
  p_operation_key text,
  p_request_fingerprint text,
  p_actor text
)
returns jsonb
language plpgsql
security invoker
set search_path = ''
as $$
declare
  v_draw public.tournament_event_draws%rowtype;
  v_authorized_draw_id uuid;
  v_before jsonb;
  v_before_placements jsonb;
  v_requested_placements jsonb;
  v_derived_placements jsonb;
  v_saved jsonb;
  v_was_public boolean;
  v_operation jsonb;
  v_result jsonb;
begin
  v_operation := public.begin_tournament_team_operation(
    p_operation_key, p_request_fingerprint, p_club_id, p_tournament_id,
    'operations', 'team_podium_replace', 'tournament_event_draw',
    p_draw_id, p_actor
  );
  if coalesce((v_operation->>'replay')::boolean, false) then
    return v_operation->'result';
  end if;
  if pg_catalog.jsonb_typeof(coalesce(p_podium, 'null'::jsonb)) <> 'array' then
    raise exception using errcode = '22023',
      message = 'JUPR_TOURNAMENT_TEAM_PODIUM_INVALID';
  end if;
  select draw.id into v_authorized_draw_id
    from public.tournament_event_draws draw
    join public.tournaments tournament on tournament.id = draw.tournament_id
   where draw.id::text = p_draw_id
     and draw.tournament_id::text = p_tournament_id
     and tournament.club_id::text = p_club_id
     and draw.draw_kind = 'TEAM_PARENT';
  if not found then
    raise exception using errcode = 'P0002',
      message = 'JUPR_TOURNAMENT_TEAM_DRAW_NOT_FOUND';
  end if;
  perform public.lock_tournament_team_draw(v_authorized_draw_id);
  select draw.* into v_draw
    from public.tournament_event_draws draw
    join public.tournaments tournament on tournament.id = draw.tournament_id
   where draw.id::text = p_draw_id
     and draw.tournament_id::text = p_tournament_id
     and tournament.club_id::text = p_club_id
     and draw.draw_kind = 'TEAM_PARENT'
   for update of draw;
  if not found or p_expected_draw_updated_at is null
     or v_draw.updated_at is distinct from p_expected_draw_updated_at then
    raise exception using errcode = '40001',
      message = 'JUPR_TOURNAMENT_TEAM_DRAW_STALE';
  end if;
  -- Hold the exact award rows through validation and any publication state update.
  perform p.id from public.tournament_four_player_podium p
   where p.draw_id = v_draw.id
   order by p.placement for update;
  v_derived_placements := public.calculate_tournament_team_podium(v_draw.id);
  select coalesce(
           jsonb_agg(
             jsonb_build_object(
               'placement', podium.placement, 'team_id', podium.team_id::text
             )
             order by podium.placement
           ),
           '[]'::jsonb
         )
    into v_before_placements
    from public.tournament_four_player_podium podium
   where podium.draw_id = v_draw.id;
  if pg_catalog.jsonb_array_length(p_podium) = 0 then
    v_requested_placements := v_derived_placements;
  else
    select coalesce(
             jsonb_agg(
               jsonb_build_object(
                 'placement', x.placement, 'team_id', x.team_id
               )
               order by x.placement
             ),
             '[]'::jsonb
           )
      into v_requested_placements
      from pg_catalog.jsonb_to_recordset(p_podium) as x(
        placement integer, team_id text
      );
    if v_requested_placements is distinct from v_derived_placements then
      raise exception using errcode = '22023',
        message = 'JUPR_TOURNAMENT_TEAM_PODIUM_CALCULATION_MISMATCH';
    end if;
  end if;
  v_was_public := upper(coalesce(v_draw.status, '')) = 'PUBLISHED';
  if v_was_public
     and (
       not coalesce(p_publish, false)
       or v_before_placements is distinct from v_requested_placements
     )
     and nullif(btrim(p_reason), '') is null then
    raise exception using errcode = '22023',
      message = 'JUPR_TOURNAMENT_TEAM_PUBLIC_CORRECTION_REASON_REQUIRED';
  end if;
  if p_publish and exists (
    select 1 from public.tournament_team_matchups matchup
     where matchup.draw_id = v_draw.id
       and matchup.status not in ('FINAL', 'VOID')
  ) then
    raise exception using errcode = 'P0001',
      message = 'JUPR_TOURNAMENT_TEAM_PODIUM_MATCHUPS_INCOMPLETE';
  end if;
  if p_publish then
    perform child.id
      from public.tournament_team_match_games child
      join public.tournament_team_matchups matchup
        on matchup.id = child.matchup_id
     where matchup.draw_id = v_draw.id
       and child.counts_for_rating
       and child.status = 'FINAL'
     order by child.id
     for share of child;
    -- Canonical match exclusions are soft deletes. Unrated matches cannot
    -- satisfy an outstanding rated game.
    perform canonical.id
      from public.matches canonical
      join public.tournament_team_match_games child
        on child.tournament_game_id = canonical.tournament_game_id
      join public.tournament_team_matchups matchup
        on matchup.id = child.matchup_id
     where matchup.draw_id = v_draw.id
       and child.counts_for_rating
       and child.status = 'FINAL'
       and canonical.deleted_at is null
       and coalesce(canonical.rating_scope, '') <> 'unrated'
     order by canonical.id
     for share of canonical;
  end if;
  if p_publish and exists (
    select 1
      from public.tournament_team_match_games child
      join public.tournament_team_matchups matchup
        on matchup.id = child.matchup_id
     where matchup.draw_id = v_draw.id
       and child.counts_for_rating
       and child.status = 'FINAL'
       and (
         child.tournament_game_id is null
         or (
           select count(*)
             from public.matches canonical
            where canonical.tournament_id = v_draw.tournament_id
              and canonical.tournament_game_id = child.tournament_game_id
              and canonical.deleted_at is null
              and coalesce(canonical.rating_scope, '') <> 'unrated'
         ) <> 1
       )
  ) then
    raise exception using errcode = 'P0001',
      message = 'JUPR_TOURNAMENT_TEAM_RATED_CHILD_CANONICAL_RESULT_REQUIRED';
  end if;
  if exists (
    select 1
      from pg_catalog.jsonb_to_recordset(v_derived_placements) as x(
        placement integer, team_id text
      )
     where x.placement not between 1 and 3
        or not exists (
          select 1 from public.tournament_four_player_teams team
           where team.id::text = x.team_id
             and team.tournament_id = v_draw.tournament_id
             and team.event_option_id::text = v_draw.event_option_id::text
             and team.draw_id = v_draw.id
             and team.status = 'CONFIRMED'
             and team.eligibility_state in ('ELIGIBLE', 'NOT_REQUIRED')
        )
  ) then
    raise exception using errcode = '22023',
      message = 'JUPR_TOURNAMENT_TEAM_PODIUM_TEAM_INVALID';
  end if;
  select coalesce(jsonb_agg(to_jsonb(podium) order by podium.placement), '[]'::jsonb)
    into v_before
    from public.tournament_four_player_podium podium
   where podium.draw_id = v_draw.id;
  if exists (
    select 1 from public.tournament_four_player_podium p
     where p.draw_id = v_draw.id and p.source = 'DIRECTOR_AWARD'
  ) then
    -- Never replace the original IDs, source or placement of a director decision.
    if v_before_placements is distinct from v_derived_placements then
      raise exception using errcode = '22023',
        message = 'JUPR_TOURNAMENT_TEAM_DIRECTOR_PODIUM_INVALID';
    end if;
    update public.tournament_four_player_podium p
       set published_at = case when p_publish then statement_timestamp() end,
           published_by = case when p_publish then coalesce(nullif(p_actor, ''), 'unknown') end
     where p.draw_id = v_draw.id
       and p.tournament_id = v_draw.tournament_id
       and p.source = 'DIRECTOR_AWARD';
    select jsonb_agg(to_jsonb(p) order by p.placement)
      into v_saved
      from public.tournament_four_player_podium p
     where p.draw_id = v_draw.id;
  else
    delete from public.tournament_four_player_podium podium
     where podium.draw_id = v_draw.id;
    with inserted as (
      insert into public.tournament_four_player_podium (
        tournament_id, draw_id, placement, team_id, source,
        published_at, published_by
      )
      select v_draw.tournament_id, v_draw.id, x.placement, x.team_id::uuid,
             'CALCULATED',
             case when p_publish then clock_timestamp() else null end,
             case when p_publish
               then coalesce(nullif(p_actor, ''), 'unknown') else null end
        from pg_catalog.jsonb_to_recordset(v_derived_placements) as x(
          placement integer, team_id text
        )
       order by x.placement
      returning *
    )
    select coalesce(jsonb_agg(to_jsonb(inserted) order by inserted.placement), '[]'::jsonb)
      into v_saved from inserted;
  end if;
  update public.tournament_event_draws draw
     set status = case when p_publish then 'published' else 'draft' end,
         updated_at = clock_timestamp()
   where draw.id = v_draw.id;
  insert into public.tournament_team_audit_events (
    club_id, tournament_id, event_option_id, entity_type, entity_id,
    action, actor, before_json, after_json, request_fingerprint
  ) values (
    p_club_id, v_draw.tournament_id, v_draw.event_option_id,
    'tournament_four_player_podium', v_draw.id::text,
    case
      when p_publish and v_was_public
        and v_before_placements is distinct from v_requested_placements
        then 'four_player_podium_corrected'
      when p_publish then 'four_player_podium_published'
      when v_was_public then 'four_player_podium_unpublished'
      else 'four_player_podium_saved'
    end,
    coalesce(nullif(p_actor, ''), 'unknown'), v_before,
    jsonb_build_object(
      'podium', v_saved, 'published', p_publish,
      'public_draw_status', case when p_publish then 'published' else 'draft' end,
      'correction_reason', nullif(btrim(p_reason), '')
    ),
    p_request_fingerprint
  );
  v_result := jsonb_build_object(
    'ok', true, 'podium', v_saved, 'published', p_publish,
    'draw_status', case when p_publish then 'published' else 'draft' end,
    'operation_key', p_operation_key
  );
  return public.complete_tournament_team_operation(
    p_operation_key, p_request_fingerprint, v_result
  );
end;
$$;

revoke all on function public.admin_replace_tournament_team_podium_cas(
  text, text, text, timestamptz, jsonb, boolean, text, text, text, text
) from public, anon, authenticated;
grant execute on function public.admin_replace_tournament_team_podium_cas(
  text, text, text, timestamptz, jsonb, boolean, text, text, text, text
) to service_role;
