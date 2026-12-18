import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = name => readFileSync(new URL(`../extension/${name}`, import.meta.url), "utf8");
const contract = source("contract.js");
const content = process.env.RUNTIME_SESSION_CONTENT
  ? readFileSync(process.env.RUNTIME_SESSION_CONTENT, "utf8") : source("content.js");

function fixture() {
  const start = 100_000;
  let now = start, nextTimer = 0, onMessage, onSettings, onMutation;
  const timers = new Map(), batches = [], checks = [], notifications = [];
  const events = new Map();
  function timer(callback, delay, repeat = false) {
    const id = ++nextTimer;
    timers.set(id,{callback,due:now+delay,interval:repeat ? delay : 0});
    return id;
  }
  async function settle() {
    // Drain Chrome's Promise chain and the content script without advancing the fake clock.
    await new Promise(resolve => setImmediate(resolve));
  }
  async function advance(elapsed) {
    const target = start+elapsed;
    assert.ok(target >= now);
    for (;;) {
      const scheduled = [...timers].sort((a,b) => a[1].due-b[1].due)[0];
      if (!scheduled || scheduled[1].due > target) break;
      const [id,task] = scheduled;
      now = task.due;
      if (task.interval) task.due += task.interval;
      else timers.delete(id);
      task.callback();
      await settle();
    }
    now = target;
    await settle();
  }
  function node(tag = "", textContent = "") {
    const attributes = new Set(), classes = new Set();
    return {tag,textContent,dataset:{},isConnected:true,addEventListener(){},setAttribute(){},prepend(){},
      removeAttribute:name => attributes.delete(name),
      toggleAttribute:(name,on) => on ? attributes.add(name) : attributes.delete(name),
      hasAttribute:name => attributes.has(name),
      classList:{add:name => classes.add(name),remove:name => classes.delete(name),contains:name => classes.has(name)},
      insertAdjacentElement(_where,child) { this.badge = child; child.previousElementSibling = this; },
      remove() { this.isConnected = false; }
    };
  }
  const document = {hidden:false,documentElement:node(),body:node(),querySelectorAll:() => [],
    addEventListener:(name,callback) => events.set(name,callback)};
  const items = [];
  function add(title,lead) {
    const titleEl = node("h2",title);
    items.push({title,lead,titleEl,kind:"listing"});
    return titleEl;
  }
  const first = add("Tin đã phân loại","Sapo hiện có");
  const raw = {blurClickbait:true,blurExplicitChoice:true};
  const sandbox = vm.createContext({
    Date:class extends Date {static now() { return now; }},
    URL,document,window:{addEventListener(){}},
    location:new URL("https://vnexpress.net/"),
    performance:{now:() => now,measure(){},getEntriesByName:() => []},
    MutationObserver:class { constructor(callback) { onMutation = callback; } observe(){} },
    setTimeout:timer,setInterval:(callback,delay) => timer(callback,delay,true),
    clearTimeout:id => timers.delete(id),
    ClickbaitArticles:{collect:() => items},
    ClickbaitPresentation:{node:(tag,_class,text) => node(tag,text),
      scorePercent:prediction => Math.round(prediction.score*100)+"%",
      badgeLabel:prediction => (prediction.score*100).toFixed(2)+"%"},
    chrome:{storage:{local:{get:async () => ({...raw})},onChanged:{addListener:fn => { onSettings = fn; }}},
      runtime:{id:"extension",onMessage:{addListener:fn => { onMessage = fn; }},
        sendMessage:message => {
          const queue = message.type === "CHECK_BACKEND" ? checks : message.type === "VERIFIED_PREDICT_BATCH" ? batches : null;
          if (queue) return new Promise(resolve => queue.push({message,resolve,settings:sandbox.ClickbaitContract.normalizeSettings(raw)}));
          notifications.push(message);
          return Promise.resolve({});
        }}}
  });
  vm.runInContext(contract,sandbox,{filename:"contract.js"});
  vm.runInContext(content,sandbox,{filename:"content.js"});
  const C = sandbox.ClickbaitContract;
  const policy = {name:"Balanced",full:.4,masked:.53};
  const lr = {id:C.DEFAULT_MODEL_ID,name:C.MODEL,display_name:"Logistic Regression",
    model_version:"logistic-regression-v1",preprocessing_version:"vi-v2",status:"loaded",
    unavailable_reason:null,threshold_policy:policy};
  const svm = {...lr,id:"linear-svm",name:"TF-IDF + Linear SVM",model_version:"svm-1",
    threshold_policy:{name:"Balanced",full:.29,masked:.39}};
  function reply(request,{instance = "a",checkedAt = now,score = .48,backendInstance = instance.repeat(32)} = {}) {
    const model = {status:"ok",default_model:C.MODEL,default_model_id:lr.id,model_version:lr.model_version,
      preprocessing_version:lr.preprocessing_version,threshold_policy:policy,models:[lr,svm],
      backend_instance:instance.repeat(32)};
    const {settings,message} = request;
    const selected = C.selectedModel(model,settings);
    const thresholds = C.policyBody(settings).thresholds;
    const results = message.items?.map(item => {
      const input_mode = item.lead_paragraph ? "full" : "masked";
      const effective_threshold = thresholds?.[input_mode] ?? selected.threshold_policy[input_mode];
      return {id:item.id,score,input_mode,effective_threshold,is_clickbait:score>=effective_threshold,
        label:score>=effective_threshold ? "clickbait" : "non-clickbait",badge_level:"yellow",
        requested_model:selected.name,effective_model:selected.name,model_id:selected.id,
        model_version:selected.model_version,preprocessing_version:selected.preprocessing_version,
        fallback_reason:null,threshold_policy:selected.threshold_policy.name,
        threshold_source:thresholds ? "explicit_override" : "model_default",score_calibrated:false};
    });
    return {ok:true,online:true,engine:C.engine(settings),backendInstance,results,
      session:{protocol:C.SESSION_PROTOCOL,epoch:instance,model,policyKey:C.policyKey(settings),checkedAt}};
  }
  async function complete(request,options) {
    const payload = reply(request,options);
    request.resolve(payload);
    await settle();
    return payload;
  }
  function summary() {
    let result;
    onMessage({type:"GET_PAGE_SUMMARY"},null,reply => { result = reply.pageStats; });
    return result;
  }
  function visible(value) {
    document.hidden = !value;
    events.get("visibilitychange")();
  }
  function change(key,value) {
    raw[key] = value;
    onSettings({[key]:{newValue:value}},"local");
  }
  async function crossing() {
    await settle();
    await complete(batches[0]);
    assert.equal(summary().totalScanned,1);
    visible(false);
    await advance(7_700);
    const second = add("Bài mới xuất hiện khi tab ẩn","");
    onMutation([{target:document.body,type:"childList",addedNodes:[second],removedNodes:[]}]);
    await advance(7_840);
    assert.equal(batches.length,2);
    assert.equal(first.badge.textContent,"48.00%");
    return second;
  }
  return {start,first,add,advance,settle,batches,checks,notifications,complete,summary,visible,change,crossing,
    document,C,rescan:() => new Promise(resolve => onMessage({type:"RESCAN",waitForSummary:true},null,resolve))};
}

test("hidden DOM scan accepts fresh batch after old lease expires", async t => {
  const f = fixture();
  const second = await f.crossing();
  await f.advance(8_000);
  const during = f.summary();
  t.diagnostic(JSON.stringify({at:8000,state:during.state,scanned:during.totalScanned,
    oldBadge:f.first.badge.textContent,newBadge:second.badge.textContent,batches:f.batches.length,checks:f.checks.length}));
  assert.equal(during.totalScanned,0);
  assert.equal(during.session,null);
  assert.equal(f.document.documentElement.hasAttribute("data-vn-acb-blur"),false);
  assert.equal(f.first.classList.contains("vn-acb-blurred-title"),false);
  await f.advance(8_040);
  const fresh = await f.complete(f.batches[1]);
  assert.equal(f.C.replyBatch(fresh,f.batches[1].settings,f.batches[1].message.items,f.start+8_040),true);
  const after = f.summary();
  t.diagnostic(JSON.stringify({at:8040,state:after.state,scanned:after.totalScanned,
    newBadge:second.badge.textContent,batches:f.batches.length,checks:f.checks.length}));
  assert.equal(after.state,"ready","fresh attested reply must survive the old lease's expiry");
  assert.equal(during.state,"pending");
  assert.equal(after.totalScanned,2);
  assert.equal(second.badge.textContent,"48.00%");
  assert.deepEqual(f.notifications.filter(item => item.type === "CLEAR_TAB_BADGE")
    .map(item => item.expiredCheckedAt),[f.start]);
  assert.equal(f.batches.length,2);
  assert.equal(f.checks.length,0);
});

test("fresh reply at the exact expiry and at the next tab activation", async () => {
  const f = fixture();
  await f.crossing();
  await f.advance(8_000);
  f.visible(true);
  assert.equal(f.checks.length,1);
  await f.complete(f.checks[0]);
  assert.equal(f.summary().state,"pending");
  await f.complete(f.batches[1]);
  assert.equal(f.summary().totalScanned,2);
  await f.advance(8_002);
  assert.equal(f.batches.length,2);
});

for (const [fault,invalidOptions] of [
  ["expired attestation",f => ({checkedAt:f.start})],
  ["wrong backend instance",() => ({backendInstance:"b".repeat(32)})],
  ["NaN score",() => ({score:NaN})]
]) {
  test(`pending scan rejects ${fault} after the old lease expires`, async () => {
    const f = fixture();
    const second = await f.crossing();
    await f.advance(8_000);
    await f.complete(f.batches[1],invalidOptions(f));
    assert.equal(f.summary().code,"invalid_response");
    assert.equal(f.summary().totalScanned,0);
    assert.equal(second.badge.textContent,"Chưa phân loại");
    await f.advance(40_000);
    assert.equal(f.batches.length,2);
    assert.equal(f.checks.length,0);
  });
}

test("unanswered batch times out on the original deadline and late replies are ignored", async () => {
  const f = fixture();
  await f.crossing();
  const waiting = f.rescan();
  await f.advance(7_980);
  assert.equal(f.batches.length,3);
  await f.advance(16_979);
  assert.equal(f.summary().state,"pending");
  await f.advance(16_980);
  assert.equal((await waiting).pageStats.code,"timeout");
  assert.equal(f.summary().session,null);
  await f.complete(f.batches[1]);
  await f.complete(f.batches[2]);
  await f.advance(40_000);
  assert.equal(f.summary().totalScanned,0);
  assert.equal(f.batches.length,3);
  assert.equal(f.checks.length,0);
});

test("confirmed shutdown discards in-flight replies, visibility reconnects with a new epoch", async () => {
  const f = fixture();
  const second = await f.crossing();
  f.visible(true);
  f.checks[0].resolve({ok:false,code:"connection"});
  await f.settle();
  assert.equal(f.summary().state,"unavailable");
  assert.equal(f.first.classList.contains("vn-acb-blurred-title"),false);
  assert.equal(second.badge.textContent,"Chưa phân loại");
  await f.complete(f.batches[1],{score:.99});
  assert.equal(f.summary().totalScanned,0);
  f.visible(false);
  await f.advance(15_000);
  assert.equal(f.checks.length,1);
  f.visible(true);
  await f.complete(f.checks[1],{instance:"b"});
  await f.advance(15_140);
  await f.complete(f.batches[2],{instance:"b"});
  assert.equal(f.summary().session.epoch,"b");
  assert.equal(f.summary().totalScanned,2);
  assert.equal(f.batches.length,3);
});

test("a new backend observed after expiry supersedes a still-pending old generation", async () => {
  const f = fixture();
  await f.crossing();
  await f.advance(8_001);
  f.visible(true);
  await f.complete(f.checks[0],{instance:"b"});
  await f.complete(f.batches[1],{instance:"a",score:.99});
  assert.equal(f.summary().totalScanned,0);
  await f.advance(8_141);
  assert.equal(f.batches.length,3);
  await f.complete(f.batches[2],{instance:"b"});
  assert.equal(f.summary().session.epoch,"b");
  assert.equal(f.summary().totalScanned,2);
});

test("a superseded response cannot start an immediate retry loop", async () => {
  const f = fixture();
  await f.crossing();
  await f.advance(8_000);
  f.batches[1].resolve({ok:false,code:"settings_changed",error:"fixture"});
  await f.settle();
  await f.advance(29_000);
  assert.equal(f.summary().code,"settings_changed");
  assert.equal(f.batches.length,2);
  assert.equal(f.checks.length,0);
  f.visible(true);
  await f.complete(f.checks[0]);
  await f.advance(29_140);
  await f.complete(f.batches[2]);
  assert.equal(f.summary().totalScanned,2);
});

for (const change of ["model","full threshold","masked threshold"]) {
  test(`changing ${change} supersedes an in-flight scan`, async () => {
    const f = fixture();
    await f.crossing();
    await f.advance(8_000);
    const model = change === "model" ? "linear-svm" : f.C.DEFAULT_MODEL_ID;
    const thresholds = change === "full threshold" ? [.81,.53] : [.4,.38];
    if (change === "model") f.change("modelId",model);
    else f.change("thresholdProfiles",{[model]:{mode:"custom",full:thresholds[0],masked:thresholds[1]}});
    await f.advance(8_140);
    assert.equal(f.batches.length,3);
    await f.complete(f.batches[1],{score:.99});
    assert.equal(f.summary().state,"pending");
    assert.equal(f.summary().totalScanned,0);
    const current = await f.complete(f.batches[2]);
    assert.equal(f.summary().modelId,model);
    assert.equal(f.summary().session.policyKey,current.session.policyKey);
    assert.deepEqual(Array.from(current.results,row => row.effective_threshold),change === "model" ? [.29,.39] : thresholds);
    assert.equal(f.summary().clickbaitCount,change === "full threshold" ? 0 : 2);
  });
}

test("toolbar lease expiry clears the old badge without cancelling the worker's pending batch", async () => {
  const badgeWrites = [];
  const pending = [];
  let route;
  const worker = vm.createContext({
    URL,
    importScripts(){},
    chrome:{
      tabs:{onRemoved:{addListener(){}}},
      action:{setBadgeText:async ({text}) => { badgeWrites.push(text); },setBadgeBackgroundColor:async () => {}},
      storage:{onChanged:{addListener(){}},local:{get:async () => ({}),set:async () => {}}},
      runtime:{onInstalled:{addListener(){}},onMessage:{addListener:fn => { route = fn; }}}
    },
    ClickbaitBackend:{
      BackendError:class extends Error {},
      createBackendClient:() => ({
        batch:() => new Promise(resolve => pending.push(resolve)),
        isCurrent:() => true
      })
    }
  });
  vm.runInContext(contract,worker,{filename:"contract.js"});
  vm.runInContext(source("background.js"),worker,{filename:"background.js"});
  const sender = {tab:{id:1,url:"https://vnexpress.net"}};
  const send = message => new Promise(resolve => route(message,sender,resolve));
  const scan = () => send({type:worker.ClickbaitContract.PREDICT.batch,items:[{id:"1",title:"Bản tin"}]});
  const response = checkedAt => ({session:{checkedAt},results:[{id:"1",is_clickbait:true}]});
  const settle = () => new Promise(resolve => setImmediate(resolve));
  const first = scan();
  await settle();
  pending[0](response(100_000));
  assert.equal((await first).ok,true);

  const crossing = scan();
  await settle();
  await send({type:"CLEAR_TAB_BADGE",expiredCheckedAt:100_000});
  assert.deepEqual(badgeWrites,["1",""]);
  pending[1](response(108_040));
  assert.equal((await crossing).ok,true);
  await send({type:"CLEAR_TAB_BADGE",expiredCheckedAt:100_000});
  assert.deepEqual(badgeWrites,["1","","1"]);

  const disconnected = scan();
  await settle();
  await send({type:"CLEAR_TAB_BADGE"});
  pending[2](response(109_000));
  assert.equal((await disconnected).code,"settings_changed");
  assert.deepEqual(badgeWrites,["1","","1",""]);
});
