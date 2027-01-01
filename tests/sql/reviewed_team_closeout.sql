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
      insert into public.tournament_four_player_team_members
        (team_id,tournament_id,event_option_id,slot,invited_email,status,player_id)
      select teams[i],tid,eid,(array['MAN_1','MAN_2','WOMAN_1','WOMAN_2'])[row_number() over ()],
        id::text || '@example.invalid','ACCEPTED',id
        from (select id from public.players where club_id='tres_palapas' order by id limit 4 offset (i-1)*4) x;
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
    insert into public.tournament_four_player_podium (tournament_id,draw_id,placement,team_id,source)
      select tid,did,n,teams[4-n],'DIRECTOR_AWARD' from generate_series(1,3) n;
    begin
      update public.tournaments set status='COMPLETED' where id=tid;
      raise exception 'Premature completion';
    exception when others then
      if sqlerrm not like 'STALE or missing%' then raise; end if;
    end;
    result := public.admin_team_closeout_review('tres_palapas',tid::text,did::text);
    begin
      perform public.admin_publish_reviewed_team_podium('tres_palapas',tid::text,did::text,stamp,
        expected,true,'Reviewed',op,fp,'test','stale');
      raise exception 'Stale review accepted';
    exception when others then
      if sqlerrm <> 'STALE team review' then raise; end if;
    end;
    perform public.admin_publish_reviewed_team_podium('tres_palapas',tid::text,did::text,stamp,
      expected,true,'Reviewed',op,fp,'test',result->>'stamp');
    result := public.admin_team_closeout_review('tres_palapas',tid::text,did::text);
    if result->>'verified' is distinct from 'true' or result->'awards' is distinct from expected then
      raise exception 'Review mismatch';
    end if;
    begin
      update public.tournament_team_matchups set version=version+1 where id=final_id;
      update public.tournaments set status='COMPLETED' where id=tid;
      raise exception 'Changed scores accepted';
    exception when others then
      if sqlerrm not like 'STALE or missing%' then raise; end if;
    end;
    update public.tournaments set status='COMPLETED' where id=tid;
    raise sqlstate 'Z0001';
  exception when sqlstate 'Z0001' then null;
  end;
  if exists (select 1 from public.tournaments where id = tid) then
    raise exception 'Test fixture rollback failed';
  end if;
end;
$test$;
