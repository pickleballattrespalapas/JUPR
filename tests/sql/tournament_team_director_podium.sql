-- Run against a migrated test database. The inner block always rolls back.
do $test$
declare
  tid uuid := gen_random_uuid();
  did uuid := gen_random_uuid();
  eid text := gen_random_uuid()::text;
  day_id text := gen_random_uuid()::text;
  teams uuid[] := array[gen_random_uuid(), gen_random_uuid(), gen_random_uuid()];
  captain text;
  final_id uuid := gen_random_uuid();
  original_ids uuid[];
  expected jsonb;
  bracket jsonb;
  result jsonb;
  stamp timestamptz;
  op text := gen_random_uuid()::text;
  fp text := md5(op);
begin
  begin
    insert into public.tournaments (id, club_id, name, team_count, start_date, end_date, status)
      values (tid, 'tres_palapas', 'Podium regression', 3, current_date, current_date, 'ACTIVE');
    insert into public.tournament_registration_days (id, tournament_id, sort_order, label)
      values (day_id, tid::text, 1, 'Day one');
    insert into public.tournament_event_options (
      id, tournament_id, registration_day_id, sort_order, label, event_type, competition_format,
      eligibility_mode, team_roster_size, team_gender_rule, team_playoff_format,
      team_tiebreak_mode, team_allow_substitutes
    ) values (
      eid, tid::text, day_id, 1, 'Test', 'mixed', 'FOUR_PLAYER_TEAM', 'STANDARD',
      4, 'TWO_MEN_TWO_WOMEN', 'TOP_2_FINAL', 'SKINNY_RELAY', false
    );
    insert into public.tournament_event_draws (
      id, tournament_id, name, registration_day_id, event_option_id, draw_kind, status
    ) values (did, tid, 'Test draw', day_id, eid, 'TEAM_PARENT', 'draft');
    for i in 1..3 loop
      captain := gen_random_uuid()::text;
      insert into public.tournament_registrations (id, tournament_id, display_name, email)
        values (captain, tid::text, 'Captain ' || i, captain || '@example.invalid');
      insert into public.tournament_four_player_teams (
        id, tournament_id, event_option_id, draw_id, name, captain_registration_id, status, eligibility_state
      ) values (teams[i], tid, eid, did, 'Team ' || i, captain, 'CONFIRMED', 'NOT_REQUIRED');
    end loop;
    insert into public.tournament_team_matchups (
      id, tournament_id, event_option_id, draw_id, stage, round_number, slot_number, playoff_game_code,
      team_a_id, team_b_id, tiebreak_mode, status, team_a_game_wins, team_b_game_wins,
      winner_team_id, loser_team_id, finalized_at
    ) values (
      final_id, tid, eid, did, 'PLAYOFF', 1, 1, 'FINAL', teams[1], teams[2], 'SKINNY_RELAY',
      'FINAL', 3, 1, teams[1], teams[2], now()
    );
    select updated_at into stamp from public.tournament_event_draws where id = did;
    select jsonb_agg(jsonb_build_object('placement', n, 'team_id', teams[n]) order by n),
           jsonb_agg(jsonb_build_object('placement', n, 'team_id', teams[4-n]) order by n)
      into bracket, expected from generate_series(1, 3) n;
    if public.calculate_tournament_team_podium(did) is distinct from bracket then
      raise exception 'Standard bracket changed';
    end if;
    begin
      result := public.admin_replace_tournament_team_podium_cas(
        'tres_palapas', tid::text, did::text, stamp, '[]', true, null, op, fp, 'test'
      );
      if result->>'draw_status' is distinct from 'published' or 3 <> (
        select count(*) from public.tournament_four_player_podium
        where draw_id = did and source = 'CALCULATED' and published_at is not null
          and team_id = teams[placement]
      ) then raise exception 'Normal publication failed'; end if;
      raise sqlstate 'Z0002';
    exception when sqlstate 'Z0002' then null;
    end;
    insert into public.tournament_four_player_podium (tournament_id, draw_id, placement, team_id, source)
      values (tid, did, 1, teams[3], 'DIRECTOR_AWARD');
    begin
      perform public.calculate_tournament_team_podium(did);
      raise exception 'Partial override accepted';
    exception when sqlstate '22023' then
      if sqlerrm <> 'JUPR_TOURNAMENT_TEAM_DIRECTOR_PODIUM_INVALID' then raise; end if;
    end;
    insert into public.tournament_four_player_podium (tournament_id, draw_id, placement, team_id, source)
      values (tid, did, 2, teams[2], 'DIRECTOR_AWARD'), (tid, did, 3, teams[1], 'DIRECTOR_AWARD');
    begin
      update public.tournament_four_player_podium set source = 'CALCULATED'
       where draw_id = did and placement = 3;
      perform public.calculate_tournament_team_podium(did);
      raise exception 'Mixed-source override accepted';
    exception when sqlstate '22023' then
      if sqlerrm <> 'JUPR_TOURNAMENT_TEAM_DIRECTOR_PODIUM_INVALID' then raise; end if;
    end;
    select array_agg(id order by placement) into original_ids
      from public.tournament_four_player_podium where draw_id = did;
    if public.calculate_tournament_team_podium(did) is distinct from expected then
      raise exception 'Did not honor director override';
    end if;
    begin
      perform public.admin_replace_tournament_team_podium_cas(
        'tres_palapas', tid::text, did::text, stamp, bracket, true, null, op, fp, 'test'
      );
      raise exception 'Contradictory placements accepted';
    exception when sqlstate '22023' then
      if sqlerrm <> 'JUPR_TOURNAMENT_TEAM_PODIUM_CALCULATION_MISMATCH' then raise; end if;
    end;
    begin
      insert into public.tournament_team_match_games (
        tournament_id, matchup_id, game_code, game_order, match_format, counts_for_rating,
        team_a_player_ids, team_b_player_ids, status, score_a, score_b
      ) values (tid, final_id, 'MENS', 2, 'DOUBLES', true, array[1,2], array[3,4], 'FINAL', 11, 6);
      perform public.admin_replace_tournament_team_podium_cas(
        'tres_palapas', tid::text, did::text, stamp, expected, true, null, op, fp, 'test'
      );
      raise exception 'Rated child without a canonical match accepted';
    exception when sqlstate 'P0001' then
      if sqlerrm <> 'JUPR_TOURNAMENT_TEAM_RATED_CHILD_CANONICAL_RESULT_REQUIRED' then raise; end if;
    end;
    result := public.admin_replace_tournament_team_podium_cas(
      'tres_palapas', tid::text, did::text, stamp, '[]', false, null, op, fp, 'test'
    );
    if result->>'draw_status' is distinct from 'draft' then raise exception 'Draft save failed'; end if;
    select updated_at into stamp from public.tournament_event_draws where id = did;
    op := gen_random_uuid()::text;
    fp := md5(op);
    result := public.admin_replace_tournament_team_podium_cas(
      'tres_palapas', tid::text, did::text, stamp, expected, true, null, op, fp, 'test'
    );
    if result->>'draw_status' is distinct from 'published'
       or result is distinct from public.admin_replace_tournament_team_podium_cas(
         'tres_palapas', tid::text, did::text, stamp, expected, true, null, op, fp, 'test'
       ) then raise exception 'Publish or replay failed'; end if;
    if original_ids is distinct from (
      select array_agg(id order by placement) from public.tournament_four_player_podium
       where draw_id = did and source = 'DIRECTOR_AWARD' and published_at is not null
    ) or public.calculate_tournament_team_podium(did) is distinct from expected then
      raise exception 'Director award identity, source or placement changed';
    end if;
    raise sqlstate 'Z0001';
  exception when sqlstate 'Z0001' then null;
  end;
  if exists (select 1 from public.tournaments where id = tid) then
    raise exception 'Test fixture rollback failed';
  end if;
end;
$test$;
