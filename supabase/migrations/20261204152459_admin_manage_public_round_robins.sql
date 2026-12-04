-- Let club-authorized admins resume standalone public round robins. Preserve
-- ownership, both version leases, result locks, hub authority and atomic receipts.
create or replace function public.commit_admin_play_generator_session(
  p_club_id text,p_session_key text,p_expected_version timestamptz,p_expected_numeric_version bigint,
  p_patch jsonb,p_operation_key text,p_request_fingerprint text
) returns jsonb language plpgsql security invoker set search_path=public,pg_temp as $$
declare
  op public.live_ladder_admin_operations%rowtype;
  receipt public.play_generator_mutation_receipts%rowtype;
  live public.live_sessions%rowtype;
  now_at timestamptz := clock_timestamp();
begin
  select * into op from public.live_ladder_admin_operations where operation_key=p_operation_key for update;
  if op.operation_key is null or op.club_id is distinct from p_club_id or op.surface<>'play_generator'
     or op.request_fingerprint is distinct from p_request_fingerprint
     or (op.entity_id <> p_session_key and not (op.entity_id='new' and p_expected_version is null)) then
    raise exception using errcode='22023',message='The generator write does not match its durable operation.';
  end if;
  select * into receipt from public.play_generator_mutation_receipts where operation_key=p_operation_key;
  if found then
    if receipt.club_id<>p_club_id or receipt.request_fingerprint<>p_request_fingerprint
      or (op.entity_id<>'new' and receipt.session_key<>p_session_key) then
      raise exception using errcode='PT409',message='This generator operation key belongs to a different request.';
    end if;
    select * into live from public.live_sessions where club_id=p_club_id and session_key=receipt.session_key;
    return to_jsonb(live);
  end if;
  if op.status not in ('running','recovery_required') then
    raise exception using errcode='55000',message='This generator operation is not available for mutation.';
  end if;
  if jsonb_typeof(p_patch) is distinct from 'object' or nullif(p_session_key,'') is null then
    raise exception using errcode='22023',message='Invalid generator mutation.';
  end if;
  select * into live from public.live_sessions where club_id=p_club_id and session_key=p_session_key for update;
  if p_expected_version is null then
    if live.id is not null or op.entity_id<>'new' or p_patch->>'club_id' is distinct from p_club_id
      or p_patch->>'session_key' is distinct from p_session_key or p_patch#>>'{state,mode}' is distinct from 'admin_play_generator'
      or nullif(p_patch#>>'{state,round_robin_hub_id}','') is not null then
      raise exception using errcode='22023',message='Invalid new generator session.';
    end if;
    insert into public.live_sessions(club_id,session_key,title,status,state,source,created_by_email,created_at,updated_at,
      last_seen_at,expires_at,version,last_operation_key,last_request_fingerprint)
      values(p_club_id,p_session_key,p_patch->>'title','active',p_patch->'state','play_generator',p_patch->>'created_by_email',
      now_at,now_at,now_at,(p_patch->>'expires_at')::timestamptz,1,p_operation_key,p_request_fingerprint) returning * into live;
  else
    if live.id is null or live.updated_at is distinct from p_expected_version
       or live.version is distinct from p_expected_numeric_version then
      raise exception using errcode='PT409',message='This generator session changed. Reload it before saving.';
    end if;
    -- The API authenticates the club operator before creating this private
    -- durable operation. Original public organizers retain their own access.
    if not (coalesce(live.state->>'mode','') = 'admin_play_generator'
            or (coalesce(live.state->>'mode','') = 'public_play_generator'
                and coalesce(live.state#>>'{page_state,event,generatorKind}','') = 'round_robin'))
      or nullif(live.state->>'round_robin_hub_id','') is not null or nullif(live.pending_operation_key,'') is not null
      or live.state->'generator_submission' is not null and live.state->'generator_submission'<>'null'::jsonb
      or nullif(live.state#>>'{official_publish,published_at}','') is not null
      or jsonb_array_length(coalesce(live.state#>'{official_publish,published_match_ids}','[]'::jsonb))>0 then
      raise exception using errcode='55000',message='This generator requires its authorized hub or results-review workflow.';
    end if;
    if exists(select 1 from jsonb_object_keys(p_patch) k where k not in
        ('state','status','updated_at','last_seen_at','completed_at','last_operation_key','last_request_fingerprint'))
      or p_patch#>>'{state,mode}' is distinct from live.state->>'mode'
      or (live.state->>'mode' = 'public_play_generator'
          and p_patch#>>'{state,page_state,event,generatorKind}' is distinct from 'round_robin')
      or nullif(p_patch#>>'{state,round_robin_hub_id}','') is not null then
      raise exception using errcode='22023',message='Unsupported generator mutation fields.';
    end if;
    update public.live_sessions s set state=p_patch->'state',
      status=case when p_patch ? 'status' then p_patch->>'status' else s.status end,
      completed_at=case when p_patch ? 'completed_at' then (p_patch->>'completed_at')::timestamptz else s.completed_at end,
      version=s.version+1,updated_at=now_at,last_seen_at=now_at,last_operation_key=p_operation_key,
      last_request_fingerprint=p_request_fingerprint
      where club_id=p_club_id and session_key=p_session_key returning * into live;
  end if;
  perform public.record_play_generator_mutation_receipt(p_club_id,live.session_key,p_operation_key,p_request_fingerprint,live.updated_at);
  return to_jsonb(live);
end;
$$;
revoke all on function public.commit_admin_play_generator_session(text,text,timestamptz,bigint,jsonb,text,text) from public,anon,authenticated;
grant execute on function public.commit_admin_play_generator_session(text,text,timestamptz,bigint,jsonb,text,text) to service_role;
