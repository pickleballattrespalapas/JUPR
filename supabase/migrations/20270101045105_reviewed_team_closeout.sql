-- Full draw review. No writes to official matches, player ratings or badges.
create function public.admin_team_closeout_review(p_club_id text,p_tournament_id text,p_draw_id text)
returns jsonb language plpgsql security invoker set search_path = '' set timezone='UTC' as $$
declare
  d public.tournament_event_draws%rowtype;
  awards jsonb;
  stamp text;
  n int;
  verified boolean;
begin
  select a.* into strict d from public.tournament_event_draws a
    join public.tournaments t on t.id=a.tournament_id
    where t.club_id=p_club_id and t.id::text=p_tournament_id
      and a.id::text=p_draw_id and a.draw_kind='TEAM_PARENT';
  awards := public.calculate_tournament_team_podium(d.id);
  select count(*) into n from public.tournament_team_matchups where draw_id=d.id and status='FINAL';
  if n=0 or exists (
    select from public.tournament_team_matchups m where m.draw_id=d.id and m.status<>'VOID'
    and (m.status<>'FINAL' or m.tournament_id<>d.tournament_id or m.event_option_id<>d.event_option_id
      or m.winner_team_id is null or m.loser_team_id is null or m.winner_team_id=m.loser_team_id
      or (select count(*) from public.tournament_four_player_teams t
          where t.draw_id=d.id and t.id in (m.team_a_id,m.team_b_id)
            and t.id in (m.winner_team_id,m.loser_team_id) and t.status='CONFIRMED'
            and t.eligibility_state in ('ELIGIBLE','NOT_REQUIRED'))<>2)
  ) then raise exception 'Team matchups incomplete'; end if;
  if exists (
    select from public.tournament_four_player_teams t where t.draw_id=d.id and t.status='CONFIRMED'
    and (select count(distinct b.player_id) from public.tournament_four_player_team_members b
         where b.team_id=t.id and b.tournament_id=d.tournament_id and b.status='ACCEPTED')<>4
  ) then raise exception 'Confirm four distinct players per team'; end if;
  if exists (select from public.tournament_team_operations where tournament_id=d.tournament_id
             and status<>'COMPLETED') then raise exception 'Pending team operation'; end if;
  if exists (
    select from public.tournament_team_match_games g
     join public.tournament_team_matchups m on m.id=g.matchup_id
     where m.draw_id=d.id and (
       (g.status='SCHEDULED' and m.status<>'VOID') or
       (g.status='FINAL' and g.counts_for_rating and (
         (select count(*) from public.matches r where r.tournament_game_id=g.tournament_game_id)<>1
         or not exists (
           select from public.matches r join public.tournament_games b on b.id=r.tournament_game_id
            where r.tournament_game_id=g.tournament_game_id and r.club_id=p_club_id
              and r.tournament_id=d.tournament_id and r.deleted_at is null and r.rating_scope is distinct from 'unrated'
              and r.score_t1=g.score_a and r.score_t2=g.score_b
              and b.team_match_game_id=g.id and b.tournament_id=d.tournament_id
              and b.score_a=g.score_a and b.score_b=g.score_b and b.finalized_at is not null
              and not coalesce(b.parent_result_only,false)
              and upper(r.match_format)=g.match_format
              and cardinality(g.team_a_player_ids)=case when g.match_format='SINGLES' then 1 else 2 end
              and cardinality(g.team_b_player_ids)=cardinality(g.team_a_player_ids)
              and not (g.team_a_player_ids && g.team_b_player_ids)
              and array_remove(array[r.t1_p1,r.t1_p2]::integer[],null) @> g.team_a_player_ids
              and array_remove(array[r.t2_p1,r.t2_p2]::integer[],null) @> g.team_b_player_ids
              and array_remove(array[r.t1_p1,r.t1_p2]::integer[],null) <@ g.team_a_player_ids
              and array_remove(array[r.t2_p1,r.t2_p2]::integer[],null) <@ g.team_b_player_ids
         )))
       or ((not g.counts_for_rating or g.status<>'FINAL') and exists
          (select from public.matches r where r.tournament_game_id=g.tournament_game_id))
     )
  ) then raise exception 'Reconcile official team game results'; end if;
  -- Digest all reviewed inputs, including the exact published medal rows.
  select md5(jsonb_build_array(
    to_jsonb(d), awards,
    (select to_jsonb(e) from public.tournament_event_options e where e.id=d.event_option_id),
    (select jsonb_agg(to_jsonb(t) order by t.id) from public.tournament_four_player_teams t where t.draw_id=d.id),
    (select jsonb_agg(jsonb_build_array(b.id,b.team_id,b.player_id,b.slot,b.status) order by b.id)
       from public.tournament_four_player_team_members b join public.tournament_four_player_teams t on t.id=b.team_id where t.draw_id=d.id),
    (select jsonb_agg(to_jsonb(m) order by m.id) from public.tournament_team_matchups m where m.draw_id=d.id),
    (select jsonb_agg(jsonb_build_array(g,b,r.id,r.row_version) order by g.id)
       from public.tournament_team_match_games g join public.tournament_team_matchups m on m.id=g.matchup_id
       left join public.tournament_games b on b.id=g.tournament_game_id
       left join public.matches r on r.tournament_game_id=b.id where m.draw_id=d.id),
    (select jsonb_agg(to_jsonb(p) order by p.placement) from public.tournament_four_player_podium p where p.draw_id=d.id)
  )::text) into stamp;
  verified := d.status='published' and
    (select count(*) from public.tournament_four_player_podium p where p.draw_id=d.id and p.published_at is not null)=3
    and exists (select from public.tournament_team_audit_events e
      where e.tournament_id=d.tournament_id and e.club_id=p_club_id and e.entity_id=p_draw_id
        and e.action='team_closeout_reviewed' and e.after_json->>'stamp'=stamp
        and e.after_json->'awards'=awards);
  return jsonb_build_object('stamp',stamp,'verified',verified,'awards',awards,'matches',n);
end;
$$;

create function public.admin_publish_reviewed_team_podium(
  p_club_id text,p_tournament_id text,p_draw_id text,p_expected_draw_updated_at timestamptz,
  p_podium jsonb,p_publish boolean,p_reason text,p_operation_key text,p_request_fingerprint text,
  p_actor text,p_review_stamp text
) returns jsonb language plpgsql security invoker set search_path='' as $$
declare
  review jsonb;
  result jsonb;
  d public.tournament_event_draws%rowtype;
begin
  if p_publish is not true or nullif(trim(p_actor),'') is null or nullif(trim(p_reason),'') is null then
    raise exception 'Explicit review required';
  end if;
  select a.* into strict d from public.tournament_event_draws a join public.tournaments t on t.id=a.tournament_id
    where t.id::text=p_tournament_id and t.club_id=p_club_id and t.status='ACTIVE'
      and a.id::text=p_draw_id and a.draw_kind='TEAM_PARENT' for update of t;
  perform public.lock_tournament_team_draw(d.id);
  select result_json into result from public.tournament_team_operations
    where operation_key=p_operation_key and request_fingerprint=p_request_fingerprint
      and tournament_id=d.tournament_id and entity_id=p_draw_id and status='COMPLETED';
  if found then return result; end if;
  lock table public.tournament_four_player_teams, public.tournament_four_player_team_members,
    public.tournament_team_matchups, public.tournament_team_match_games, public.tournament_games,
    public.matches, public.tournament_four_player_podium in share mode;
  review := public.admin_team_closeout_review(p_club_id,p_tournament_id,p_draw_id);
  if review->>'stamp' is distinct from p_review_stamp or review->'awards' is distinct from p_podium then
    raise exception 'STALE team review';
  end if;
  result := public.admin_replace_tournament_team_podium_cas(p_club_id,p_tournament_id,p_draw_id,
    p_expected_draw_updated_at,p_podium,true,p_reason,p_operation_key,p_request_fingerprint,p_actor);
  insert into public.tournament_team_audit_events
    (club_id,tournament_id,event_option_id,entity_type,entity_id,action,actor,before_json,after_json,request_fingerprint)
  values (p_club_id,d.tournament_id,d.event_option_id,'tournament_four_player_podium',p_draw_id,
    'team_closeout_reviewed',p_actor,review,
    public.admin_team_closeout_review(p_club_id,p_tournament_id,p_draw_id) || jsonb_build_object('reason',p_reason),
    p_request_fingerprint);
  return result;
end;
$$;

create function private.check_team_terminal_review() returns trigger
language plpgsql security invoker set search_path='' as $$
declare
  d record;
begin
  if not exists (select from public.tournament_event_draws where tournament_id=new.id and draw_kind='TEAM_PARENT') then
    return new;
  end if;
  lock table public.tournament_four_player_teams, public.tournament_four_player_team_members,
    public.tournament_team_matchups, public.tournament_team_match_games, public.tournament_four_player_podium in share mode;
  for d in select id from public.tournament_event_draws where tournament_id=new.id and draw_kind='TEAM_PARENT'
    and lower(status) not in ('archived','cancelled','canceled','deleted','disabled','inactive','void','voided')
    order by id
  loop
    perform public.lock_tournament_team_draw(d.id);
    if (public.admin_team_closeout_review(new.club_id,new.id::text,d.id::text)->>'verified') is distinct from 'true' then
      raise exception 'STALE or missing team podium review';
    end if;
  end loop;
  return new;
end;
$$;
create trigger require_reviewed_team_closeout before update of status on public.tournaments
for each row when (new.status='COMPLETED' and old.status='ACTIVE')
execute function private.check_team_terminal_review();

revoke all on function public.admin_publish_reviewed_team_podium(text,text,text,timestamptz,jsonb,boolean,text,text,text,text,text),
  public.admin_team_closeout_review(text,text,text),private.check_team_terminal_review() from public,anon,authenticated;
grant execute on function public.admin_publish_reviewed_team_podium(text,text,text,timestamptz,jsonb,boolean,text,text,text,text,text),
  public.admin_team_closeout_review(text,text,text),private.check_team_terminal_review() to service_role;
