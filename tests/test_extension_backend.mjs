import assert from "node:assert/strict";
import test from "node:test";
import "../extension/contract.js";
import "../extension/backend.js";
import "../extension/articles.js";

const C = globalThis.ClickbaitContract;
const makeClient = globalThis.ClickbaitBackend.createBackendClient;
const settings = (value = {}) => C.normalizeSettings(value);
const policy = {name:"Balanced",full:.4,masked:.53};
const health = {
  status:"ok",default_model:C.MODEL,model_version:"logistic-regression-v1",preprocessing_version:"vi-v2",
  threshold_policy:policy,backend_instance:"a".repeat(32)
};
const row = (item,meta=health,override) => {
  // Fixture makes mode disagree with either raw presence or absence to test trust in backend metadata.
  const input_mode = item.title.includes("hidden sapo") ? "masked" : "full";
  const threshold = override ?? policy[input_mode];
  return {
    id:item.id,score:.48,effective_threshold:threshold,input_mode,
    is_clickbait:.48>=threshold,label:.48>=threshold?"clickbait":"non-clickbait",badge_level:"yellow",
    requested_model:C.MODEL,effective_model:C.MODEL,model_version:meta.model_version,
    preprocessing_version:meta.preprocessing_version,threshold_policy:policy.name,
    threshold_source:override === undefined ? "model_default" : "explicit_override",
    fallback_reason:null,score_calibrated:false
  };
};
function fixture() {
  const state = { meta:{...health},status:200,malformed:false,wrongId:false,wrongInstance:false };
  const calls = [];
  const client = makeClient(async (url,opt) => {
    const path = new URL(url).pathname;
    const body = opt.body ? JSON.parse(opt.body) : null;
    calls.push({path,body,redirect:opt.redirect,credentials:opt.credentials});
    if (path.endsWith("health")) return Response.json(state.meta);
    if (state.error) throw state.error;
    if (state.status!==200) return Response.json({}, {status:state.status});
    if (state.malformed) return new Response("broken");
    const instance = state.wrongInstance ? "b".repeat(32) : state.meta.backend_instance;
    const override = item => body.thresholds?.[item.title.includes("hidden sapo") ? "masked" : "full"] ?? body.sensitivity;
    if (path.endsWith("batch")) return Response.json({
      backend_instance:instance,count:body.items.length,
      results:body.items.map(item=>row(state.wrongId ? {...item,id:"bad"} : item,state.meta,override(item)))
    });
    const article = body.title ? body : {title:"from URL"};
    return Response.json({...row(article,state.meta,override(article)),
      backend_instance:instance});
  });
  return {client,calls,state};
}

test("migration keeps numeric setting but requires an explicit custom flag",() => {
  for (const old of [.5,.41]) {
    const s = settings({sensitivity:old});
    assert.equal(s.thresholdMode,"model");
    assert.equal(s.sensitivity,old);
    assert.deepEqual(C.policyBody(s),{});
  }
  assert.deepEqual(C.policyBody(settings({thresholdMode:"custom",sensitivity:.5})),{sensitivity:.5});
  assert.deepEqual(C.policyBody(settings({thresholdMode:"custom",sensitivity:.99})),{});
  assert.equal(settings({apiUrl:"https://example.invalid"}).apiUrl,C.LOCAL_URL);
  assert.equal(settings({apiUrl:"http://localhost:7860"}).apiUrl,"http://localhost:7860");
  assert.equal(settings({apiUrl:"http://user@localhost:7860"}).apiUrl,C.LOCAL_URL);
});

test("dual thresholds migrate only the active model and isolate both cache dimensions",async () => {
  const legacy = settings({modelId:"linear-svm",thresholdMode:"custom",sensitivity:.41});
  assert.deepEqual(legacy.thresholdProfiles,{"linear-svm":{mode:"custom",full:.41,masked:.41}});
  assert.deepEqual(C.policyBody(settings({thresholdProfiles:legacy.thresholdProfiles})),{});
  assert.deepEqual(C.policyBody(settings({modelId:"linear-svm",thresholdProfiles:legacy.thresholdProfiles})),
    {thresholds:{full:.41,masked:.41}});
  const {client} = fixture();
  const inputs = [{id:"a",title:"Có đoạn mở đầu"},{id:"b",title:"hidden sapo"}];
  const configure = (full,masked) => settings({thresholdProfiles:{[C.DEFAULT_MODEL_ID]:{mode:"custom",full,masked}}});
  const request = ({full,masked}) => client.batch(inputs,configure(full,masked));
  const first = await request({full:.42,masked:.71});
  assert.deepEqual(first.results.map(item=>item.effective_threshold),[.42,.71]);
  assert.equal((await request({full:.42,masked:.71})).metrics.cacheHits,2);
  for (const [full,masked] of [[.42,.75],[.43,.75]]) {
    const edit = await request({full,masked});
    assert.equal(edit.metrics.cacheMisses,2);
    assert.deepEqual(edit.results.map(item=>item.effective_threshold),[full,masked]);
    assert.deepEqual(edit.results.map(item=>item.score),first.results.map(item=>item.score));
  }
});

test("single, batch and analyze omit default and use backend-declared input mode",async () => {
  const {client,calls} = fixture();
  const lead = "Có chuỗi nhưng backend đã trừ nội dung";
  const single = await client.single("hidden sapo",lead,settings());
  assert.equal(single.input_mode,"masked");
  assert.equal(single.effective_threshold,.53);
  const list = await client.batch([{id:"a",title:"Quỹ thành phố",lead_paragraph:""}],settings());
  assert.equal(list.results[0].input_mode,"full");
  const url = await client.analyze("https://vnexpress.net/tin.html",settings());
  assert.equal(url.effective_threshold,.4);
  for (const request of calls.filter(c=>c.body)) assert.equal("sensitivity" in request.body,false);
  for (const request of calls) {
    assert.equal(request.redirect,"error");
    assert.equal(request.credentials,"omit");
  }
  const overridden = await client.single("hidden sapo",lead,settings({thresholdMode:"custom",sensitivity:.5}));
  assert.equal(overridden.effective_threshold,.5);
  assert.equal(overridden.threshold_source,"explicit_override");
});

test("cache scopes content, threshold mode, model version and backend instance",async () => {
  const {client,calls,state} = fixture();
  const one = {id:"1",title:"Tin thử nghiệm",lead_paragraph:""};
  const custom = settings({thresholdMode:"custom",sensitivity:.4});
  const hit = async (item,s=settings()) => (await client.batch([item],s)).metrics.cacheHits;
  assert.equal(await hit(one),0);
  assert.equal(await hit({...one,id:"new"}),1);
  assert.equal(await hit({...one,lead_paragraph:"new lead"}),0);
  assert.equal(await hit(one,custom),0);
  assert.equal(await hit(one,custom),1);
  state.meta = {...state.meta,model_version:"new-version"};
  assert.equal(await hit(one,custom),0);
  state.meta = {...state.meta,backend_instance:"b".repeat(32)};
  assert.equal(await hit(one,custom),0);
  state.meta = {...state.meta,preprocessing_version:"next"};
  assert.equal(await hit(one,custom),0);
  state.meta = {...state.meta,threshold_policy:{...policy,name:"Other"}};
  await assert.rejects(client.batch([one],custom),{code:"invalid_response"});
  assert.equal(calls.filter(r => r.path.endsWith("batch")).length,7);
});

test("worker replies must carry a fresh attestation, exact IDs, and a matching production decision",async () => {
  const {client} = fixture();
  const input = [{id:"a",title:"Tin A"},{id:"b",title:"Tin B"}];
  const s = settings(), response = {ok:true,...await client.batch(input,s)};
  assert.ok(C.replyBatch(response,s,input));
  assert.equal(C.replyBatch({...response,engine:"local_ml"},s,input),false);
  assert.equal(C.replyBatch({...response,session:undefined},s,input),false);
  assert.equal(C.replyBatch({...response,backendInstance:"other"},s,input),false);
  assert.equal(C.replyBatch({...response,session:{...response.session,checkedAt:Date.now()-C.SESSION_TTL_MS}},s,input),false);
  assert.equal(C.replyBatch({...response,results:[response.results[0],response.results[0]]},s,input),false);
  assert.equal(C.replyBatch(response,settings({thresholdMode:"custom",sensitivity:.53}),input),false);
  const single = await client.single("Tin A","",s);
  const {session,...result} = single;
  assert.ok(C.replyResult({ok:true,engine:"server_lr",session,result},s));
  assert.equal(C.replyResult({ok:true,engine:"server_lr",session,result:{...result,backend_instance:"other"}},s),false);
  for (const score of [undefined,null,"","0.48",NaN,Infinity,-1,2]) {
    const results = [{...response.results[0],score,prob_clickbait:.48},response.results[1]];
    assert.equal(C.replyBatch({...response,results},s,input),false);
  }
});

test("an offline health check invalidates warm cache and an in-flight reply from that epoch",async () => {
  let online = true, complete, begin;
  let batchCalls = 0;
  const inFlight = new Promise(resolve => { begin = resolve; });
  const client = makeClient(async (url,opt) => {
    if (url.endsWith("health")) {
      if (!online) throw new Error("offline");
      return Response.json(health);
    }
    const items = JSON.parse(opt.body).items;
    batchCalls++;
    if (items[0].title === "Delayed") await new Promise(resolve => { complete = resolve; begin(); });
    return Response.json({backend_instance:health.backend_instance,count:items.length,results:items.map(item => row(item))});
  });
  const s = settings(), warm = [{id:"a",title:"Old cache"}];
  const initial = await client.batch(warm,s);
  assert.equal((await client.batch(warm,s)).metrics.cacheHits,1);
  const late = client.batch([{id:"b",title:"Delayed"}],s);
  const rejected = assert.rejects(late,{code:"backend_changed"});
  await inFlight;
  online = false;
  await assert.rejects(client.batch(warm,s),{code:"connection"});
  assert.equal(client.isCurrent(initial.session,s),false);
  complete();
  await rejected;
  online = true;
  const recovered = await client.batch(warm,s);
  assert.notEqual(recovered.session.epoch,initial.session.epoch);
  assert.equal(recovered.metrics.cacheHits,0);
  assert.equal(batchCalls,3);
});

test("dedupes repeated text, partitions at 100 and preserves item order and IDs",async () => {
  const {client,calls} = fixture();
  const items = Array.from({length:203},(_,i)=>({id:"id"+i,title:"Article "+(i%202),lead_paragraph:""}));
  const r = await client.batch(items,settings());
  assert.deepEqual(r.results.map(x=>x.id),items.map(x=>x.id));
  assert.deepEqual(calls.filter(c=>c.path.endsWith("/predict_batch")).map(c=>c.body.items.length),[100,100,2]);
  assert.equal(r.metrics.uniqueInputs,202);
  assert.equal((await client.batch(items,settings())).metrics.batchRequests,0);
  await assert.rejects(client.batch([items[0],items[0]],settings()),{code:"invalid_input"});
});

test("rejects 422, 503, timeout, connection, bad JSON, invalid ID and changed session",async () => {
  const {client,state} = fixture();
  for (const [status,code] of [[422,"invalid_input"],[503,"model_unavailable"]]) {
    state.status = status;
    await assert.rejects(client.single("Title","",settings()),{code});
  }
  state.status = 200;
  for (const [error,code] of [[new Error("network"),"connection"],
    [new DOMException("fixture","TimeoutError"),"timeout"]]) {
    state.error = error;
    await assert.rejects(client.single("Title","",settings()),{code});
  }
  state.error = null;
  state.malformed = true;
  await assert.rejects(client.single("Title","",settings()),{code:"invalid_response"});
  state.malformed = false;
  state.wrongInstance = true;
  await assert.rejects(client.single("Title","",settings()),{code:"backend_changed"});
  state.wrongInstance = false;
  state.wrongId = true;
  await assert.rejects(client.batch([{id:"1",title:"title"}],settings()),{code:"invalid_response"});
  await assert.rejects(async () => client.analyze("http://localhost:7860",settings()),{code:"unsupported_url"});
});

test("semantic guard rejects relabelled fallback and computes color from decision",() => {
  const value = row({title:"a"},health,undefined);
  assert.ok(C.validResult(value,health,settings()));
  assert.equal(C.validResult({...value,effective_model:"JS"},health,settings()),false);
  assert.equal(C.validResult({...value,score_calibrated:true},health,settings()),false);
  assert.equal(C.validResult({...value,is_clickbait:false},health,settings()),false);
  assert.equal(C.level({...value,badge_level:"green"}),"yellow");
  assert.equal(C.level({...value,is_clickbait:false,badge_level:"red"}),"green");
  assert.equal(C.verdict({...value,is_clickbait:false}),"Dưới ngưỡng cảnh báo");
  const xai = {method:"linear_logit_contribution",positive:[{feature:"quỹ",branch:"title_tfidf",contribution:.3}],
    negative:[{feature:"has_question",branch:"hc",contribution:-.2}]};
  assert.deepEqual(C.xaiRows({...value,xai}),["+0.300 · TF-IDF tiêu đề · quỹ","-0.200 · Thủ công · has_question"]);
  assert.deepEqual(C.xaiRows({...value,effective_model:"SVM",xai}),[]);
});

test("article URL canonicalization respects fixture, news allowlist and duplicate tracking URLs",() => {
  const makeLink = href => ({getAttribute:() => href});
  const articleURL = globalThis.ClickbaitArticles.articleURL;
  const news = new URL("https://vnexpress.net/thoi-su");
  const demo = new URL("http://127.0.0.1:7860/demo-news");
  assert.equal(articleURL(makeLink("/tin.html?utm_source=sample#spot"),news,false),"https://vnexpress.net/tin.html");
  assert.equal(articleURL(makeLink("/tin.html?fbclid=c&section=a"),news,false),"https://vnexpress.net/tin.html?section=a");
  assert.equal(articleURL(makeLink("https://example.invalid/tin.html"),news,false),"");
  assert.equal(articleURL(makeLink("javascript:void(0)"),news,false),"");
  assert.equal(articleURL(makeLink("#article"),news,true),"");
  assert.equal(articleURL(makeLink("#article"),demo,false),"");
  assert.equal(articleURL(makeLink("#article"),demo,true),"http://127.0.0.1:7860/demo-news#article");
});

test("non-LR requests attest their own model, isolate caches and coalesce overlapping batches",async () => {
  const svm = {id:"linear-svm",name:"Linear SVM",display_name:"Linear SVM",model_version:"svm-1",
    preprocessing_version:"vi-v1",status:"loaded",unavailable_reason:null,
    threshold_policy:{name:"validation-title-lead",full:.5,masked:null}};
  const meta = {...health,default_model_id:C.DEFAULT_MODEL_ID,models:[...C.catalog(health),svm]};
  const calls = [];
  let begin, release;
  const dispatched = new Promise(resolve => { begin = resolve; });
  const client = makeClient(async (url,opt) => {
    if (url.endsWith("health")) return Response.json(meta);
    const body = JSON.parse(opt.body);
    calls.push(body);
    if (calls.length === 1) await new Promise(resolve => { release = resolve; begin(); });
    const results = body.items.map(item => body.model_choice === svm.id ? {
      id:item.id,model_id:svm.id,requested_model:svm.name,effective_model:svm.name,model_version:svm.model_version,
      preprocessing_version:svm.preprocessing_version,score:.48,threshold_policy:svm.threshold_policy.name,
      input_mode:"masked",effective_threshold:null,is_clickbait:null,label:null,threshold_source:"unverified",
      fallback_reason:null,score_calibrated:false
    } : {...row(item),model_id:C.DEFAULT_MODEL_ID});
    return Response.json({backend_instance:meta.backend_instance,count:results.length,results});
  });
  const svmSettings = settings({modelId:svm.id});
  const item = {id:"a",title:"Tin đang chờ"};
  const first = client.batch([item],svmSettings);
  await dispatched;
  const second = client.batch([item,{id:"b",title:"Tin mới"}],svmSettings);
  await new Promise(resolve=>setImmediate(resolve));
  release();
  const [one,two] = await Promise.all([first,second]);
  assert.deepEqual(calls.map(body=>[body.model_choice,body.items.length]),[[svm.id,1],[svm.id,1]]);
  assert.ok(C.replyBatch({ok:true,...one},svmSettings,[item]));
  assert.ok(C.scoreOnly(two.results[1]));
  assert.equal(C.validResult({...two.results[1],model_id:C.DEFAULT_MODEL_ID},meta,svmSettings),false);
  assert.equal(C.validResult({...two.results[1],effective_threshold:.53,threshold_source:"model_default"},meta,svmSettings),false);
  assert.equal((await client.batch([item],settings())).metrics.cacheHits,0);
  assert.equal((await client.batch([item],svmSettings)).metrics.cacheHits,1);
});

test("migrate renamed LR profiles and discard retired model overrides", () => {
  const profile = {mode:"custom",full:.42,masked:.62};
  const old = "lr-h-d04-v2";
  for (const id of [old, "ensemble-4", "lr-h-legacy"]) {
    const updated = settings({modelId:id,thresholdProfiles:{[id]:profile,"linear-svm":profile}});
    assert.equal(updated.modelId, "logistic-regression");
    assert.equal(updated.thresholdMode, id === old ? "custom" : "model");
    assert.equal(updated.thresholdProfiles[id], undefined);
    assert.deepEqual(updated.thresholdProfiles["linear-svm"], profile);
    assert.deepEqual(settings(updated).thresholdProfiles, updated.thresholdProfiles);
  }
});
