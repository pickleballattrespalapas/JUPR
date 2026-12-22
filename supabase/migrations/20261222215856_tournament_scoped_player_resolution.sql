-- Registration identity is local to this tournament. The club's verified
-- profile contacts are independent of prior event entries. Do not backfill,
-- change player ratings, or trust a player_id supplied by a public form.
create or replace function private.resolve_public_tournament_primary_player_v1(
  p_club_id text,
  p_tournament_id text,
  p_registration jsonb
)
returns jsonb
language plpgsql
security definer
set search_path = ''
as $function$
declare
  v_registration_id text := nullif(pg_catalog.btrim(p_registration ->> 'id'), '');
  v_email text := pg_catalog.lower(nullif(pg_catalog.btrim(p_registration ->> 'email'), ''));
  v_display_name text := nullif(pg_catalog.btrim(coalesce(
    p_registration ->> 'display_name',
    pg_catalog.concat_ws(
      ' ',
      nullif(pg_catalog.btrim(p_registration ->> 'first_name'), ''),
      nullif(pg_catalog.btrim(p_registration ->> 'last_name'), '')
    )
  )), '');
  v_normalized_name text;
  v_email_lock bigint;
  v_name_lock bigint;
  v_existing_registration public.tournament_registrations%rowtype;
  v_existing_reconciliation public.tournament_primary_player_reconciliation%rowtype;
  v_verified_ids bigint[];
  v_matching_ids integer[];
  v_full_name text;
  v_doubles_skill numeric;
  v_player public.players%rowtype;
  v_state text;
begin
  if v_registration_id is null or v_email is null or v_display_name is null then
    raise exception 'JUPR_PRIMARY_PLAYER_IDENTITY_INVALID: name and email are required.';
  end if;
  if not exists (
    select 1
      from public.tournaments as tournament
     where tournament.id::text = p_tournament_id
       and tournament.club_id::text = p_club_id
  ) then
    raise exception 'JUPR_PRIMARY_PLAYER_TOURNAMENT_MISMATCH: tournament does not belong to this club.';
  end if;

  v_normalized_name := pg_catalog.lower(pg_catalog.regexp_replace(
    pg_catalog.btrim(v_display_name), '[[:space:]]+', ' ', 'g'
  ));
  v_full_name := pg_catalog.lower(pg_catalog.regexp_replace(
    pg_catalog.btrim(pg_catalog.concat_ws(' ', p_registration ->> 'first_name',
                                         p_registration ->> 'last_name')),
    '[[:space:]]+', ' ', 'g'
  ));
  v_email_lock := pg_catalog.hashtextextended(
    'public-primary-player-email:' || p_club_id || ':' || v_email,
    0
  );
  v_name_lock := pg_catalog.hashtextextended(
    'public-primary-player-name:' || p_club_id || ':' || v_normalized_name,
    0
  );
  perform pg_catalog.pg_advisory_xact_lock(case
    when v_email_lock <= v_name_lock then v_email_lock else v_name_lock
  end);
  if v_email_lock <> v_name_lock then
    perform pg_catalog.pg_advisory_xact_lock(case
      when v_email_lock > v_name_lock then v_email_lock else v_name_lock
    end);
  end if;

  select registration.*
    into v_existing_registration
    from public.tournament_registrations as registration
   where registration.id = v_registration_id
     and registration.tournament_id::text = p_tournament_id
   limit 1;
  if v_existing_registration.id is not null
     and v_existing_registration.player_id is not null then
    select reconciliation.*
      into v_existing_reconciliation
      from public.tournament_primary_player_reconciliation as reconciliation
     where reconciliation.registration_id = v_registration_id
       and reconciliation.tournament_id::text = p_tournament_id
       and reconciliation.club_id = p_club_id
     limit 1;
    if v_existing_reconciliation.registration_id is not null
       and v_existing_reconciliation.created_player_id = v_existing_registration.player_id
       and v_existing_reconciliation.state in ('CREATED', 'CREATED_UNRATED') then
      return pg_catalog.jsonb_build_object(
        'player_id', v_existing_registration.player_id,
        'state', v_existing_reconciliation.state,
        'reason_code', v_existing_reconciliation.reason_code
      );
    end if;
    return pg_catalog.jsonb_build_object(
      'player_id', v_existing_registration.player_id,
      'state', 'EXISTING_REGISTRATION',
      'reason_code', null
    );
  end if;

  -- Preserve the same-event duplicate guard and idempotent retry above.
  -- Entries in other tournaments never supply or block a player match.
  if exists (
    select 1 from public.tournament_registrations as registration
     where registration.tournament_id = p_tournament_id
       and pg_catalog.lower(pg_catalog.btrim(registration.email)) = v_email
       and registration.id <> v_registration_id
  ) then
    return pg_catalog.jsonb_build_object(
      'player_id', null, 'state', 'STAFF_RECONCILIATION_REQUIRED',
      'reason_code', 'EMAIL_COLLISION'
    );
  end if;

  -- Only current, staff-verified PCS contacts qualify. Count distinct
  -- owners before matching names so a shared inbox never selects a player.
  select pg_catalog.array_agg(distinct contact.player_id)
    into v_verified_ids
    from public.player_profile_update_subscriptions as contact
   where contact.club_id = p_club_id
     and contact.email_normalized = v_email
     and pg_catalog.lower(pg_catalog.btrim(contact.email)) = v_email
     and contact.request_status = 'active'
     and contact.verified_at is not null
     and contact.unsubscribed_at is null
     and contact.superseded_by_subscription_id is null;

  select pg_catalog.array_agg(player.id)
    into v_matching_ids
    from public.players as player
   where player.club_id = p_club_id
     and pg_catalog.lower(pg_catalog.regexp_replace(
           pg_catalog.btrim(player.name), '[[:space:]]+', ' ', 'g'
         )) = v_normalized_name;

  if pg_catalog.cardinality(v_verified_ids) = 1
     and pg_catalog.cardinality(v_matching_ids) = 1
     and v_verified_ids[1] = v_matching_ids[1]
     and v_full_name = v_normalized_name
     and nullif(pg_catalog.btrim(p_registration ->> 'first_name'), '') is not null
     and nullif(pg_catalog.btrim(p_registration ->> 'last_name'), '') is not null then
    -- Recheck both locked rows. A registration association confers no
    -- account access and cannot change an existing profile's data.
    perform 1
      from public.players as player
      join public.player_profile_update_subscriptions as contact
        on contact.club_id = player.club_id and contact.player_id = player.id
     where player.club_id = p_club_id and player.id = v_matching_ids[1]
       and player.active is true
       and pg_catalog.lower(player.name) not like '%(merged into %'
       and pg_catalog.lower(pg_catalog.regexp_replace(
             pg_catalog.btrim(player.name), '[[:space:]]+', ' ', 'g'
           )) = v_normalized_name
       and contact.email_normalized = v_email
       and pg_catalog.lower(pg_catalog.btrim(contact.email)) = v_email
       and contact.request_status = 'active' and contact.verified_at is not null
       and contact.unsubscribed_at is null and contact.superseded_by_subscription_id is null
       for share of player, contact;
    if found and not exists (
      select 1 from public.tournament_registrations as other
       where other.tournament_id = p_tournament_id and other.id <> v_registration_id
         and other.player_id = v_matching_ids[1]
         and pg_catalog.lower(other.status) not in ('cancelled', 'canceled', 'withdrawn')
    ) then
      return pg_catalog.jsonb_build_object(
        'player_id', v_matching_ids[1], 'state', 'EXISTING_REGISTRATION',
        'reason_code', 'VERIFIED_CLUB_CONTACT_MATCH'
      );
    end if;
  end if;

  if v_verified_ids is not null or v_matching_ids is not null then
    return pg_catalog.jsonb_build_object(
      'player_id', null, 'state', 'STAFF_RECONCILIATION_REQUIRED',
      'reason_code', case when v_verified_ids is not null then 'VERIFIED_CONTACT_CONFLICT'
                          else 'EXISTING_PLAYER_NAME_COLLISION' end
    );
  end if;

  begin
    v_doubles_skill := nullif(p_registration ->> 'doubles_skill', '')::numeric;
  exception when others then
    v_doubles_skill := null;
  end;
  if (
    v_doubles_skill is null
    or v_doubles_skill < 1
    or v_doubles_skill > 7
  ) then
    -- A singles-only self-rating belongs to this registration, not the
    -- player's canonical overall/doubles history.
    v_doubles_skill := 3.0;
    v_state := 'CREATED_UNRATED';
  else
    v_state := 'CREATED';
  end if;

  begin
    insert into public.players (
      club_id,
      name,
      rating,
      starting_rating,
      singles_rating,
      wins,
      losses,
      matches_played,
      active,
      last_game_at,
      inactive_at
    ) values (
      p_club_id,
      v_display_name,
      v_doubles_skill * 400.0,
      v_doubles_skill * 400.0,
      null,
      0,
      0,
      0,
      true,
      null,
      null
    )
    returning * into v_player;
  exception when unique_violation then
    return pg_catalog.jsonb_build_object(
      'player_id', null,
      'state', 'STAFF_RECONCILIATION_REQUIRED',
      'reason_code', 'EXISTING_PLAYER_NAME_COLLISION'
    );
  end;

  return pg_catalog.jsonb_build_object(
    'player_id', v_player.id,
    'state', v_state,
    'reason_code', case
      when v_state = 'CREATED_UNRATED' then 'TEMPORARY_3_0_BASELINE'
      else null
    end
  );
end
$function$;

revoke all on function private.resolve_public_tournament_primary_player_v1(
  text,
  text,
  jsonb
) from public, anon, authenticated;
grant execute on function private.resolve_public_tournament_primary_player_v1(
  text,
  text,
  jsonb
) to service_role;

comment on function private.resolve_public_tournament_primary_player_v1(text, text, jsonb)
  is 'Resolve within one tournament using only a unique exact name and current verified club contact for automatic links. No prior event lookups.';
