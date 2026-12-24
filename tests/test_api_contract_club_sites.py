from copy import deepcopy
from types import SimpleNamespace
from uuid import uuid4
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError
from services.api import admin_auth_routes, club_site_routes as routes
from services.api.club_site_models import SiteDocument, SiteBlock
from services.api.interclub_public_routes import ResultsDocument, league_standings, validate_results, public_document

class Query:
    def __init__(self, rows): self.rows=deepcopy(rows); self.filters=[]; self.fields='*'; self.span=None
    def select(self, fields, **kwargs): self.fields=fields; return self
    def eq(self, key, value): self.filters.append(lambda r:r.get(key)==value); return self
    def in_(self, key, values): self.filters.append(lambda r:r.get(key) in values); return self
    def ilike(self,key,value): self.filters.append(lambda r:value.strip('%').casefold() in r.get(key,'').casefold());return self
    def order(self,*args,**kwargs): return self
    def range(self,a,b):self.span=(a,b+1);return self
    def limit(self,n):self.span=(0,n);return self
    def execute(self):
        rows=[r for r in self.rows if all(f(r) for f in self.filters)];count=len(rows)
        if self.span:rows=rows[slice(*self.span)]
        site_fields = {routes.PUBLIC_SITE_FIELDS, routes.PUBLIC_SHELL_FIELDS, routes.PUBLIC_LOGO_FIELDS}
        fields = 'id,slug,is_active,public_site_status,site' if self.fields in site_fields else self.fields
        if self.fields in {routes.PUBLIC_SHELL_FIELDS, routes.PUBLIC_LOGO_FIELDS}:
            for row in rows:
                site = row.get('site')
                if site:
                    published = site.get('published') or {}
                    projection = self.fields.split('site:pcs_club_sites(')[1].rstrip(')').split(',')
                    row['site'] = {field.split(':')[0]: (published.get(field.split(':')[0]) if ':' in field else site.get(field)) for field in projection}
        if fields!='*':rows=[{k:r.get(k) for k in fields.split(',')} for r in rows]
        return SimpleNamespace(data=rows,count=count)

@pytest.fixture
def setup(monkeypatch):
    user=SimpleNamespace(user_id='verified',email='owner@example.test')
    monkeypatch.setattr(admin_auth_routes,'authenticate_bearer',lambda _:user)
    monkeypatch.setattr(routes,'authenticate_bearer',lambda _:user)
    public=SiteDocument(name='Published Alpha').model_dump()
    tables={'clubs':[dict(id='alpha',slug='alpha',name='Operational name',tagline='',logo_url='',is_active=True,public_site_status='published'),dict(id='beta',slug='beta',is_active=True,public_site_status='draft')],
      'pcs_club_sites':[dict(club_id='alpha',revision=5,draft=SiteDocument(name='Private next version').model_dump(),published=public,published_at='2026-09-16T00:00:00Z')],
      'admin_role_assignments':[dict(club_id='alpha',role='administrator',email=user.email,user_id=user.user_id)]}
    state={'tables':tables,'calls':[],'error':None}
    def rpc(name,args):
        state['calls'].append((name,args))
        def execute():
            if state['error']:
                e=RuntimeError('private internal failure');e.code=state['error'];raise e
            return SimpleNamespace(data={'ok':True})
        return SimpleNamespace(execute=execute)
    def table(name):
        rows = tables.get(name, [])
        if name == 'clubs':
            rows = [{**row, 'site': next(({k: site.get(k) for k in ('published', 'published_at')}
                for site in tables.get('pcs_club_sites', []) if site['club_id'] == row['id']), None)} for row in rows]
        return Query(rows)
    db=SimpleNamespace(table=table,rpc=rpc)
    app=FastAPI();routes.install_club_site_routes(app,get_supabase_client=lambda:db)
    return TestClient(app),state,db

def test_public_snapshot_never_returns_draft_or_contact(setup):
    c,_,_=setup;r=c.get('/public/clubs/alpha/site');assert r.status_code==200
    assert r.json()['document']['name']=='Published Alpha'
    assert 'Private next version' not in r.text and 'owner@example.test' not in r.text
    assert r.headers['cache-control']=='no-store' and 'noindex' in r.headers['x-robots-tag']
    assert c.get('/public/clubs/beta/site').status_code==404
    assert c.get('/public/clubs/missing/site').status_code==404

def test_public_site_uses_one_fresh_join_and_obeys_immediate_unpublish(setup):
    client, state, db = setup
    original_table = db.table
    reads = []
    def table(name):
        reads.append(name)
        return original_table(name)
    db.table = table
    assert client.get('/public/clubs/alpha/site').status_code == 200
    assert reads == ['clubs']
    assert 'draft' not in routes.PUBLIC_SITE_FIELDS
    for field, value in [('is_active', False), ('public_site_status', 'draft')]:
        club = state['tables']['clubs'][0]
        before = club[field]
        club[field] = value
        assert client.get('/public/clubs/alpha/site').status_code == 404
        club[field] = before
    state['tables']['pcs_club_sites'][0]['published'] = None
    assert client.get('/public/clubs/alpha/site').status_code == 404
    state['tables']['pcs_club_sites'] = []
    assert client.get('/public/clubs/alpha/site').status_code == 404
    assert reads == ['clubs'] * 5


def test_compact_shell_omits_logo_and_custom_content_but_preserves_visibility(setup):
    client, state, db = setup
    document = state['tables']['pcs_club_sites'][0]['published']
    document.update(logo_url='data:image/png;base64,' + 'AAAA' * 50000,
                    display={'ratings': False}, page_visibility={'players': 'private'})
    document['pages'] = [{'slug': 'home', 'title': 'Home', 'in_navigation': True,
                          'blocks': [{'invalid': 'Optional content does not gate RR pages'}]}]
    reads = []
    original = db.table
    def table(name):
        query = original(name)
        select = query.select
        def tracked_select(fields, **kwargs):
            reads.append(fields)
            return select(fields, **kwargs)
        query.select = tracked_select
        return query
    db.table = table
    response = client.get('/public/clubs/alpha/site/shell')
    assert response.status_code == 200
    shell = response.json()['document']
    assert reads == [routes.PUBLIC_SHELL_FIELDS]
    assert 'logo_url' not in reads[0] and '(published,' not in reads[0]
    assert len(response.content) < 2000
    assert shell['logo_url'] == '/public/clubs/alpha/site/logo'
    assert shell['display']['ratings'] is False
    assert shell['page_visibility']['players'] == 'private'
    assert shell['pages'] == [{'slug': 'home', 'title': 'Home', 'in_navigation': True}]
    assert response.headers['cache-control'] == 'no-store'
    assert 'noindex' in response.headers['x-robots-tag']


@pytest.mark.parametrize('path', ['shell', 'logo'])
def test_shell_and_logo_freshly_enforce_publication(setup, path):
    client, state, _ = setup
    url = f'/public/clubs/alpha/site/{path}'
    assert client.get(url).status_code in (200, 204)
    for field, value in [('is_active', False), ('public_site_status', 'draft')]:
        club = state['tables']['clubs'][0]
        before = club[field]
        club[field] = value
        assert client.get(url).status_code == 404
        club[field] = before
    state['tables']['pcs_club_sites'][0]['published'] = None
    assert client.get(url).status_code == 404
    assert client.get(f'/public/clubs/beta/site/{path}').status_code == 404


def test_logo_revalidates_before_304_and_optional_logo_errors_stay_local(setup):
    client, state, _ = setup
    document = state['tables']['pcs_club_sites'][0]['published']
    document['logo_url'] = 'data:image/png;base64,aGVsbG8='
    url = '/public/clubs/alpha/site/logo'
    response = client.get(url)
    assert response.status_code == 200 and response.content == b'hello'
    assert response.headers['content-type'] == 'image/png'
    assert response.headers['cache-control'] == 'private, no-cache'
    headers = {'If-None-Match': response.headers['etag']}
    assert client.get(url, headers=headers).status_code == 304
    state['tables']['clubs'][0]['public_site_status'] = 'draft'
    assert client.get(url, headers=headers).status_code == 404
    state['tables']['clubs'][0]['public_site_status'] = 'published'
    for logo in ['javascript:alert(1)', 'data:image/png;base64,xxx', '']:
        document['logo_url'] = logo
        assert client.get(url).status_code == 204
        assert client.get('/public/clubs/alpha/site/shell').status_code == 200

def test_admin_cannot_read_or_publish_another_club(setup):
    c,s,_=setup
    assert c.get('/admin/clubs/beta/site').status_code==403
    assert c.post('/admin/clubs/beta/site/publish',json={'revision':5}).status_code==403
    assert not s['calls']

@pytest.mark.parametrize('change',[{'role':'operator'},{'revoked_at':'2020-01-01'}, {'expires_at':'2020-01-01T00:00:00Z'},{'user_id':'someone-else'}])
def test_operator_revoked_expired_foreign_identity_denied(setup,change):
    c,s,_=setup;s['tables']['admin_role_assignments'][0].update(change)
    assert c.get('/admin/clubs/alpha/site').status_code==403
    assert c.put('/admin/clubs/alpha/site',json={'revision':5,'document':SiteDocument(name='X').model_dump()}).status_code==403

def test_save_publication_identity_and_conflict_handling(setup):
    c,s,_=setup;payload={'revision':5,'document':SiteDocument(name='New draft').model_dump()}
    assert c.put('/admin/clubs/alpha/site',json=payload).status_code==200
    name,args=s['calls'][-1];assert name=='pcs_write_club_site'
    assert args['p_actor_id']=='verified' and args['p_club_id']=='alpha' and args['p_action']=='save'
    assert args['p_revision']==5 and args['p_document']['name']=='New draft'
    s['error']='40001';assert c.post('/admin/clubs/alpha/site/publish',json={'revision':5}).status_code==409
    s['error']='42501';assert c.post('/admin/clubs/alpha/site/publish',json={'revision':5}).status_code==403
    assert c.put('/admin/clubs/alpha/site',json={**payload,'actor_id':'forged'}).status_code==422


def test_leaderboard_settings_save_dates_as_json_without_changing_publication(setup):
    c, state, _ = setup
    settings = {
        'cards': ['most_matches', 'most_improved'], 'show_summary': False,
        'seasons': [{'id': 'winter', 'name': '2026–27', 'start_date': '2026-09-15',
                     'end_date': '2027-09-14', 'timezone': 'America/Mazatlan'}],
        'default_season_id': 'winter', 'min_games': 10,
        'card_options': {'most_improved': {'minimum': 15, 'depth': 3}},
        'timezone': 'America/Mazatlan',
    }
    doc = SiteDocument(name='Club', leaderboard=settings).model_dump(mode='json')
    response = c.put('/admin/clubs/alpha/site', json={'revision': 5, 'document': doc})
    assert response.status_code == 200
    saved = state['calls'][-1][1]['p_document']['leaderboard']
    assert saved == settings
    assert c.get('/public/clubs/alpha/site').json()['document']['leaderboard']['seasons'] == []


@pytest.mark.parametrize('settings', [
    {'cards': ['most_wins', 'most_wins']},
    {'cards': ['arbitrary_sql']},
    {'card_options': {'unknown': {'minimum': 2}}},
    {'card_options': {'close_game_record': {'minimum': -1}}},
    {'card_options': {'most_upsets': {'minimum': 10001}}},
    {'card_options': {'best_partnership': {'depth': 0}}},
    {'card_options': {'playing_days': {'depth': 11}}},
    {'card_options': {'hot_hand': {'sql': 'select *'}}},
    {'timezone': 'not/a/zone'},
    {'default_season_id': 'missing'},
    {'min_games': -1},
    {'seasons': [{'id': 'all', 'name': 'Reserved', 'start_date': '2026-09-15'}]},
    {'seasons': [{'id': 's', 'name': 'Bad dates', 'start_date': '2026-09-15', 'end_date': '2026-09-14'}]},
    {'seasons': [{'id': 's', 'name': 'Bad zone', 'start_date': '2026-09-15', 'timezone': 'not/a/zone'}]},
    {'seasons': [{'id': 's', 'name': 'A', 'start_date': '2026-09-15'}, {'id': 's', 'name': 'B', 'start_date': '2026-09-16'}]},
])
def test_invalid_leaderboard_settings_cannot_be_saved(setup, settings):
    c, state, _ = setup
    doc = SiteDocument(name='Club').model_dump(mode='json')
    doc['leaderboard'] = settings
    assert c.put('/admin/clubs/alpha/site', json={'revision': 5, 'document': doc}).status_code == 422
    assert not state['calls']


def test_full_card_catalog_and_options_round_trip_through_publication(setup):
    from jupr_app.domain.leaderboard_metrics import LEADERBOARD_CARD_KEYS
    from services.api.club_site_models import LeaderboardSettings
    c, state, _ = setup
    settings = LeaderboardSettings(
        cards=list(LEADERBOARD_CARD_KEYS),
        card_options={key: {'minimum': 6, 'depth': 3} for key in LEADERBOARD_CARD_KEYS},
        timezone='Pacific/Auckland',
    ).model_dump(mode='json')
    document = SiteDocument(name='Expanded choices', leaderboard=settings).model_dump(mode='json')
    assert c.put('/admin/clubs/alpha/site', json={'revision': 5, 'document': document}).status_code == 200
    saved = state['calls'][-1][1]['p_document']
    assert saved['leaderboard'] == settings
    row = state['tables']['pcs_club_sites'][0]
    row['draft'] = saved
    assert c.get('/public/clubs/alpha/site').json()['document']['leaderboard']['card_options'] == {}
    row['published'] = deepcopy(saved)
    public = c.get('/public/clubs/alpha/site').json()['document']['leaderboard']
    assert public == settings

def test_page_visibility_round_trip_uses_published_snapshot_and_keeps_shared_access(setup):
    c, state, db = setup
    draft = SiteDocument(name='New draft', page_visibility={'players':'private', 'matches':'private'}).model_dump()
    assert c.put('/admin/clubs/alpha/site',json={'revision':5,'document':draft}).status_code == 200
    _, args = state['calls'][-1]
    assert args['p_document']['page_visibility'] == {'players':'private', 'matches':'private'}
    row = state['tables']['pcs_club_sites'][0]
    row['draft'] = draft
    assert c.get('/public/clubs/alpha/site').json()['document']['page_visibility'] == {}
    row['published'] = deepcopy(draft)
    shared = c.get('/public/clubs/alpha/site')
    assert shared.status_code == 200
    assert shared.json()['document']['page_visibility']['players'] == 'private'
    # A private section is unlisted, not authenticated. Keep direct public access.
    assert routes.published_site(db, 'alpha')['club_id'] == 'alpha'
    assert c.get('/public/clubs/beta/site').status_code == 404

@pytest.mark.parametrize('visibility', [{'admin':'private'}, {'players':'secret'}, {'players':False}, None])
def test_page_visibility_rejects_unknown_sections_or_states(setup,visibility):
    c, state, _ = setup
    document = SiteDocument(name='Alpha').model_dump()
    document['page_visibility'] = visibility
    assert c.put('/admin/clubs/alpha/site',json={'revision':5,'document':document}).status_code == 422
    assert not state['calls']

def test_creation_never_accepts_requested_owner_or_existing_club_access(setup):
    c,s,_=setup
    assert c.post('/clubs/create',json={'name':'Beta','slug':'new-beta','owner_id':'other'}).status_code==422
    assert c.post('/clubs/create',json={'name':'Beta','slug':'new-beta'}).status_code==201
    name,args=s['calls'][-1];assert name=='pcs_create_own_club'
    assert args['p_actor_id']=='verified' and args['p_document']['visibility']=='unlisted'
    s['error']='23505';assert c.post('/clubs/create',json={'name':'Alpha','slug':'alpha'}).status_code==409

@pytest.mark.parametrize('url',['javascript:alert(1)','//evil.test','http://insecure.test','https://safe.test\\@evil.test','data:image/svg+xml;base64,PHN2Zz4='])
def test_custom_content_cannot_execute_or_use_unsafe_links(url):
    with pytest.raises(ValidationError):SiteBlock(id='x',kind='button',url=url)

def test_duplicate_pages_and_image_accessibility_are_validated():
    with pytest.raises(ValidationError):SiteDocument(name='X',pages=[{'slug':'home','title':'Home'},{'slug':'home','title':'Duplicate'}])
    with pytest.raises(ValidationError):SiteBlock(id='x',kind='image',url='https://example.test/pic.png')
    assert SiteBlock(id='x',kind='image',url='https://example.test/pic.png',alt='Courts').alt=='Courts'

def encounter(meet,**kw):return {'id':str(uuid4()),'meet_id':meet,'division':'3.5','club_a':'alpha','club_b':'beta','games':[{'a':11,'b':8},{'a':9,'b':11},{'a':12,'b':10}],**kw}

def test_whole_league_standings_use_only_valid_encounters():
    mid=str(uuid4());season={'details':{'name':'League','start_date':'2026-01-01','end_date':'2026-12-31','timezone':'America/Mazatlan','divisions':['3.5','4.0']}}
    clubs=[{'id':c,'name':c.title()} for c in ['alpha','beta','gamma']]
    meets=[{'id':mid,'club_ids':['alpha','beta','gamma'],'host_club_id':'alpha','starts_at':'2026-09-15T15:00:00Z'}]
    results=ResultsDocument(results=[encounter(mid)])
    validate_results(results,season,clubs,meets)
    doc=public_document(season,clubs,meets,results.model_dump(mode='json'));standing=league_standings(doc)
    alpha=standing[0]['rows'][0];assert alpha['club_id']=='alpha' and alpha['wins']==1 and alpha['point_difference']==3
    beta=next(r for r in standing[0]['rows'] if r['club_id']=='beta');assert beta['losses']==1 and beta['games_won']==1
    assert len(standing[1]['rows'])==3 and all(r['played']==0 for r in standing[1]['rows'])
    for result in [encounter(str(uuid4())),encounter(mid,club_a='foreign'),encounter(mid,division='6.0'),encounter(mid,club_a='beta')]:
        with pytest.raises(HTTPException):validate_results(ResultsDocument(results=[result]),season,clubs,meets)
    with pytest.raises(HTTPException):validate_results(ResultsDocument(results=[encounter(mid),encounter(mid)]),season,clubs,meets)
    with pytest.raises(ValidationError):ResultsDocument(results=[encounter(mid,games=[{'a':11,'b':10}]*3)])

def test_central_public_club_guard_blocks_unpublished_records(setup,monkeypatch):
    from services.api import main
    _,state,db=setup;monkeypatch.setattr(main,'get_supabase_client',lambda:db)
    assert main.get_club('alpha')['name']=='Published Alpha'
    with pytest.raises(HTTPException) as err:main.get_club('beta')
    assert err.value.status_code==404
    state['tables']['pcs_club_sites']=[]
    with pytest.raises(HTTPException) as err:main.get_club('alpha')
    assert err.value.status_code==404


EVENT = {
    "id": "moneyball", "title": "Moneyball", "start_date": "2026-12-26", "start_time": "18:00",
    "hide_after": "2026-12-26T17:30", "url": "https://app.courtreserve.com/Online/Events/Public/8043/2308082",
    "level": "4.0+", "price": "$10", "description": "Check in at the desk.", "featured": True,
}


def test_homepage_events_use_existing_revision_and_publication_boundary(setup):
    client, state, _ = setup
    stored = state['tables']['pcs_club_sites'][0]
    stored['published'].pop('homepage_events')  # pre-upgrade site
    doc = {"name": "Alpha", "homepage_events": [EVENT, {**EVENT, 'id': 'other', 'start_date': '2027-01-02',
           'hide_after': ''}, {'id': 'pcs', 'title': 'Team Cup', 'start_date': '2026-12-31',
           'url': '/clubs/alpha/tournament-registration?tournament_id=id-1'}]}
    assert client.put('/admin/clubs/alpha/site', json={'revision': 5, 'document': doc}).status_code == 200
    assert len(state['calls']) == 1
    procedure, change = state['calls'][0]
    assert procedure == 'pcs_write_club_site' and change['p_revision'] == 5
    assert change['p_document']['homepage_events'][0] == EVENT
    assert client.get('/public/clubs/alpha/site').json()['document']['homepage_events'] == []
    stored['published'] = change['p_document']
    assert client.get('/public/clubs/alpha/site').json()['document']['homepage_events'][0] == EVENT
    assert 'homepage_events' not in client.get('/public/clubs/alpha/site/shell').json()['document']
    assert len(state['calls']) == 1


@pytest.mark.parametrize('patch', [
    {'title': ' '}, {'start_date': '2027-02-29'}, {'start_time': '24:00'},
    {'hide_after': '2026-12-01T13:60'}, {'hide_after': '2026-02-30T14:00'},
    {'url': 'javascript:alert(1)'}, {'url': '//app.courtreserve.com/'},
    {'url': EVENT['url'] + '?resId=12&secret=value'}, {'url': EVENT['url'] + '?resId=x'},
    {'url': EVENT['url'].replace('app.', 'staff.')}, {'url': EVENT['url'] + '#staff'},
    {'url': EVENT['url'] + '?token=private'}, {'url': EVENT['url'].replace('.com', '.com.evil.com')},
    {'url': 'https://app.courtreserve.com/Admin/Events/8043/2308082'}, {'attendees': ['Member']},
    {'url': '/clubs/alpha/tournament-registration?tournament_id=id-1&token=private'},
])
def test_invalid_homepage_events_cannot_be_saved(setup, patch):
    client, state, _ = setup
    doc = {"name": "Alpha", "homepage_events": [{**EVENT, **patch}]}
    assert client.put('/admin/clubs/alpha/site', json={'revision': 5, 'document': doc}).status_code == 422
    assert state['calls'] == []


def test_homepage_events_bounded_and_unique():
    for rows in [
        [EVENT, {**EVENT, "url": ""}],
        [EVENT, {**EVENT, "id": "dup", "url": EVENT["url"].replace("Public", "Details") + "/"}],
        [{**EVENT, "url": "", "id": str(i)} for i in range(41)],
    ]:
        with pytest.raises(ValidationError):
            SiteDocument(name='Alpha', homepage_events=rows)


def test_public_courtreserve_event_codes_and_reservation_queries():
    link = "https://mobileapp.courtreserve.com/Online/Events/Details/8043/ABC1234"
    camp = link.replace("mobileapp.", "app.") + "?resId=12345678"
    for url in [link, camp]:
        doc = SiteDocument(name="Alpha", homepage_events=[{**EVENT, "url": url}])
        assert doc.homepage_events[0].url == url
    with pytest.raises(ValidationError, match="only once per date"):
        SiteDocument(name="Alpha", homepage_events=[
            {**EVENT, "url": link}, {**EVENT, "id": "same-occurrence", "url": camp},
        ])
