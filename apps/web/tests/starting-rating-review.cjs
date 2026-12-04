const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const ts = require('typescript');
const React = require('react');
const { create, act } = require('react-test-renderer');
global.IS_REACT_ACT_ENVIRONMENT = true;
const code = ts.transpileModule(fs.readFileSync(path.join(__dirname,'../components/StartingRatingReview.tsx'),'utf8'), {compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.CommonJS,jsx:ts.JsxEmit.ReactJSX,esModuleInterop:true}}).outputText;
const moduleValue={exports:{}};
new Function('require','module','exports',code)(name=>name.endsWith('.module.css')?new Proxy({},{get:(_,key)=>String(key)}):require(name),moduleValue,moduleValue.exports);
const Component=moduleValue.exports.default;
const text=node=>typeof node==='string'?node:(node?.children||[]).map(text).join('');
const button=(tree,label)=>tree.root.findAllByType('button').find(node=>text(node)===label);
const seed=(id,extra={})=>({player_id:id,name:`Player ${id}`,rating_jupr:3,starting_jupr:3,rated_matches:0,has_rated_history:false,review_required:true,requested_rating:null,requested_jupr:null,requested_rating_differs:false,state_fingerprint:`fingerprint-${id}`,confirmed_at:null,can_edit_starting_rating:true,...extra});
const props={apiBase:'https://api.test',clubId:'club',accessToken:'token',playerIds:[1,2],requestedRatings:{'1':'3.5','2':'3.75–4.0'}};
(async()=>{
  let tree,ready=[],calls=[],rows=[seed(1,{requested_rating:'3.5',requested_jupr:3.5,requested_rating_differs:true}),seed(2,{rating_jupr:3.812,rated_matches:30,has_rated_history:true,review_required:false,requested_rating:'3.75–4.0'})];
  global.fetch=async(url,options)=>{
    const body=JSON.parse(options.body); calls.push({url,body,headers:options.headers});
    if(url.endsWith('/confirm')) rows=rows.map(row=>row.player_id===1?{...row,starting_jupr:body.reviews[0].rating_jupr,rating_jupr:body.reviews[0].rating_jupr,review_required:false,confirmed_at:'2026-10-30T10:00:00Z'}:row);
    return {ok:true,json:async()=>({players:structuredClone(rows)})};
  };
  await act(async()=>{tree=create(React.createElement(Component,{...props,onReady:(value)=>ready.push(value)}));});
  assert.equal(ready.at(-1),false);
  assert.equal(tree.root.findByProps({'aria-label':'Player 1 doubles starting rating'}).props.value,'3.5');
  assert.equal(tree.root.findAllByProps({'aria-label':'Player 2 doubles starting rating'}).length,0);
  assert.equal((text(tree.toJSON()).match(/requested level differs/g)||[]).length,1,'Only no-history mismatch is flagged');
  await act(async()=>tree.root.findByProps({'aria-label':'Player 1 doubles starting rating'}).props.onChange({target:{value:'3.25'}}));
  await act(async()=>button(tree,'Confirm starting rating (1)').props.onClick());
  const write=calls.find(call=>call.url.endsWith('/confirm'));
  assert.deepEqual(write.body,{match_format:'doubles',reviews:[{player_id:1,rating_jupr:3.25,expected_state_fingerprint:'fingerprint-1',requested_rating:'3.5'}]});
  assert.equal(write.headers.Authorization,'Bearer token');
  assert.equal(ready.at(-1),true);
  assert.equal(calls.filter(call=>call.url.endsWith('/preview')).length,2,'Readback verifies readiness after confirmation');
  await act(async()=>tree.unmount());

  // A range is never silently averaged or rounded into a new player's seed.
  rows=[seed(1,{requested_rating:'3.75–4.0',requested_rating_differs:true})];ready=[];
  await act(async()=>{tree=create(React.createElement(Component,{...props,playerIds:[1],onReady:value=>ready.push(value)}));});
  assert.equal(tree.root.findByProps({'aria-label':'Player 1 doubles starting rating'}).props.value,'');
  assert.equal(button(tree,'Confirm starting rating (1)').props.disabled,true);
  await act(async()=>tree.root.findByProps({'aria-label':'Player 1 doubles starting rating'}).props.onChange({target:{value:'7.1'}}));
  assert.equal(button(tree,'Confirm starting rating (1)').props.disabled,true);
  await act(async()=>tree.unmount());

  // An incomplete server preview must not enable rated play.
  rows=[];ready=[];
  await act(async()=>{tree=create(React.createElement(Component,{...props,playerIds:[1],onReady:value=>ready.push(value)}));});
  assert.equal(ready.at(-1),false);assert.match(text(tree.toJSON()),/every selected player/);
  await act(async()=>tree.unmount());

  // Late requests from a previous roster cannot turn the new selection ready.
  let resolveOld;ready=[];
  global.fetch=async(url,options)=>{
    const id=JSON.parse(options.body).player_ids[0];
    if(id===1) return new Promise(resolve=>{resolveOld=()=>resolve({ok:true,json:async()=>({players:[seed(1,{review_required:false})]})});});
    return {ok:true,json:async()=>({players:[seed(2)]})};
  };
  const onReady=value=>ready.push(value);
  await act(async()=>{tree=create(React.createElement(Component,{...props,playerIds:[1],onReady}));});
  await act(async()=>tree.update(React.createElement(Component,{...props,playerIds:[2],onReady})));
  await act(async()=>resolveOld());
  assert.equal(ready.at(-1),false);assert.equal(tree.root.findAllByProps({'aria-label':'Player 1 doubles starting rating'}).length,0);
  await act(async()=>tree.unmount());

  // An uncertain confirmation is recovered with a read, not an automatic repeat write.
  let committed=false;calls=[];ready=[];
  global.fetch=async(url,options)=>{
    calls.push({url});
    if(url.endsWith('/confirm')){committed=true;throw new TypeError('Connection lost');}
    return {ok:true,json:async()=>({players:[seed(1,{review_required:!committed,confirmed_at:committed?'2026-10-30T10:00:00Z':null})]})};
  };
  await act(async()=>{tree=create(React.createElement(Component,{...props,playerIds:[1],requestedRatings:{},onReady:value=>ready.push(value)}));});
  await act(async()=>button(tree,'Confirm starting rating (1)').props.onClick());
  assert.equal(ready.at(-1),false);assert.equal(button(tree,'Confirm starting rating (1)').props.disabled,true);
  await act(async()=>button(tree,'Recheck ratings').props.onClick());
  assert.equal(ready.at(-1),true);assert.equal(calls.filter(call=>call.url.endsWith('/confirm')).length,1);
  await act(async()=>tree.unmount());

  // Confirming a pre-play estimate must not permanently remove staff editing.
  rows=[seed(1,{name:'Michael Porter',rating_jupr:3.6,starting_jupr:3.6,review_required:false,confirmed_at:'2026-12-02T10:00:00Z',requested_rating:'4.0',requested_jupr:4,requested_rating_differs:true}),seed(2),seed(3,{has_rated_history:true,rated_matches:8,review_required:false,can_edit_starting_rating:false})];
  calls=[];ready=[];
  let conflict=false,confirmedRows=[];
  global.fetch=async(url,options)=>{
    const body=JSON.parse(options.body);calls.push({url,body});
    if(url.endsWith('/confirm')){
      if(conflict)return {ok:false,json:async()=>({detail:{message:'Rating history changed. Recheck ratings.'}})};
      rows=rows.map(row=>{
        const review=body.reviews.find(item=>item.player_id===row.player_id);
        return review?{...row,starting_jupr:review.rating_jupr,rating_jupr:review.rating_jupr,review_required:false,confirmed_at:'2026-12-04T10:00:00Z',state_fingerprint:`updated-${row.player_id}`} : row;
      });
      return {ok:true,json:async()=>({players:structuredClone(rows.filter(row=>body.reviews.some(item=>item.player_id===row.player_id)))})};
    }
    return {ok:true,json:async()=>({players:structuredClone(rows.filter(row=>body.player_ids.includes(row.player_id)))})};
  };
  const editProps={...props,playerIds:[1,2,3],requestedRatings:{'1':'4.0'},onReady:value=>ready.push(value),onConfirmed:value=>{confirmedRows=value;}};
  const edit=id=>tree.root.findByProps({'aria-label':`Edit starting rating for ${id===1?'Michael Porter':`Player ${id}`}`});
  const cancel=id=>tree.root.findByProps({'aria-label':`Cancel starting rating edit for ${id===1?'Michael Porter':`Player ${id}`}`});
  const michael=()=>tree.root.findByProps({'aria-label':'Michael Porter doubles starting rating'});
  await act(async()=>{tree=create(React.createElement(Component,editProps));});
  assert.equal(ready.at(-1),false,'Other unconfirmed players still require review');
  assert.equal(tree.root.findAllByProps({'aria-label':'Edit starting rating for Player 3'}).length,0);
  await act(async()=>edit(1).props.onClick());
  assert.equal(michael().props.value,'3.6','Reopen the confirmed estimate, not a previously reviewed CourtReserve request');
  await act(async()=>cancel(1).props.onClick());
  assert.equal(ready.at(-1),false,'Cancel does not bypass another player’s required review');
  await act(async()=>edit(1).props.onClick());
  await act(async()=>michael().props.onChange({target:{value:''}}));
  assert.equal(button(tree,'Save starting ratings (2)').props.disabled,true);
  await act(async()=>michael().props.onChange({target:{value:'7.1'}}));
  assert.equal(button(tree,'Save starting ratings (2)').props.disabled,true);
  await act(async()=>michael().props.onChange({target:{value:'3.8'}}));
  await act(async()=>button(tree,'Save starting ratings (2)').props.onClick());
  assert.deepEqual(calls.find(call=>call.url.endsWith('/confirm')).body.reviews,[
    {player_id:1,rating_jupr:3.8,expected_state_fingerprint:'fingerprint-1',requested_rating:'4.0'},
    {player_id:2,rating_jupr:3,expected_state_fingerprint:'fingerprint-2'}
  ]);
  assert.equal(ready.at(-1),true,'Saved edits become ready only after an authoritative readback');
  assert.equal(confirmedRows.find(row=>row.player_id===1).rating_jupr,3.8,'Parents receive the revised rating for court placement');
  assert.match(text(tree.toJSON()),/Confirmed estimate: 3.8/);
  await act(async()=>edit(1).props.onClick());
  assert.equal(michael().props.value,'3.8');
  assert.equal(ready.at(-1),false,'Even an optional edit pauses rated-play readiness');
  await act(async()=>edit(2).props.onClick());
  await act(async()=>cancel(1).props.onClick());
  assert.equal(ready.at(-1),false,'Another optional edit is still open');
  await act(async()=>cancel(2).props.onClick());
  assert.equal(ready.at(-1),true);
  assert.equal(calls.filter(call=>call.url.endsWith('/confirm')).length,1,'Cancel never writes');

  // Unsaved edits are scoped to the current roster, and disabled forms stay read-only.
  await act(async()=>edit(1).props.onClick());
  await act(async()=>tree.update(React.createElement(Component,{...editProps,playerIds:[2],requestedRatings:{}})));
  assert.equal(ready.at(-1),true);
  assert.equal(tree.root.findAllByType('input').length,0);
  await act(async()=>tree.update(React.createElement(Component,{...editProps,disabled:true})));
  assert.equal(edit(1).props.disabled,true);
  await act(async()=>edit(1).props.onClick());
  assert.equal(tree.root.findAllByProps({'aria-label':'Michael Porter doubles starting rating'}).length,0);
  await act(async()=>tree.update(React.createElement(Component,editProps)));

  // A first rated result arriving during an edit requires readback; it cannot be overridden.
  await act(async()=>edit(1).props.onClick());
  await act(async()=>michael().props.onChange({target:{value:'3.9'}}));
  conflict=true;
  rows=rows.map(row=>row.player_id===1?{...row,has_rated_history:true,rated_matches:1,can_edit_starting_rating:false}:row);
  await act(async()=>button(tree,'Save starting rating (1)').props.onClick());
  assert.equal(ready.at(-1),false);
  assert.equal(cancel(1).props.disabled,true,'An uncertain or rejected write must be rechecked before continuing');
  assert.equal(button(tree,'Save starting rating (1)').props.disabled,true);
  await act(async()=>button(tree,'Recheck ratings').props.onClick());
  assert.equal(ready.at(-1),true);
  assert.equal(tree.root.findAllByProps({'aria-label':'Edit starting rating for Michael Porter'}).length,0);
  assert.equal(calls.filter(call=>call.url.endsWith('/confirm')).length,2,'Recheck does not automatically repeat a write');
  await act(async()=>tree.unmount());

  // The doubles override does not imply that immutable singles baselines can be edited.
  rows=[seed(1,{review_required:false,can_edit_starting_rating:false})];
  await act(async()=>{tree=create(React.createElement(Component,{...props,playerIds:[1],requestedRatings:{},matchFormat:'singles',onReady:()=>{}}));});
  assert.equal(button(tree,'Edit starting rating'),undefined);
  assert.equal(tree.root.findAllByType('input').length,0);
  await act(async()=>tree.unmount());
  console.log('PASS Starting-rating review: initial and revised estimates, mixed reviews, save/cancel gates, readonly history and singles, validation, fingerprints, readback, roster changes, and uncertain-write recovery.');
})().catch(error=>{console.error(error);process.exitCode=1;});
