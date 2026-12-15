import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const context = vm.createContext({URL,setTimeout,clearTimeout});
for (const file of ["contract.js","presentation.js"]) {
  vm.runInContext(readFileSync(new URL("../extension/"+file,import.meta.url),"utf8"),context,{filename:file});
}
const {ClickbaitContract: C, ClickbaitPresentation: P} = context;

test("an inherited blur flag has no effect without an explicit choice on this version",() => {
  assert.equal(C.normalizeSettings().blurClickbait,false);
  assert.equal(C.normalizeSettings({blurClickbait:true}).blurClickbait,false);
  assert.equal(C.normalizeSettings({blurClickbait:"true",blurExplicitChoice:true}).blurClickbait,false);
  assert.equal(C.normalizeSettings({blurClickbait:true,blurExplicitChoice:true}).blurClickbait,true);
  const restored = C.normalizeSettings({blurClickbait:false,blurExplicitChoice:true,thresholdMode:"custom",sensitivity:.35});
  assert.equal(restored.blurClickbait,false);
  assert.equal(restored.sensitivity,.35);
  assert.equal(restored.thresholdMode,"custom");
});

test("the old badge renders the model score for all tiers and takes the warning from the contract",() => {
  for (const [score,level,isClickbait,label] of [
    [.15,"green",false,"Trung lập · 15%"], [.37,"red",false,"Trung lập · 37%"],
    [.82,"red",true,"Giật tít · 82%"], [.95,"red",true,"Giật tít · 95%"],
    [.457,"green",true,"Chú ý · 46%"], [.457,"red",false,"Trung lập · 46%"],
    [0,"green",false,"Trung lập · 0%"], [1,"red",true,"Giật tít · 100%"]
  ]) {
    const effective_threshold = isClickbait ? .4 : .53;
    assert.equal(P.badgeLabel({score,is_clickbait:isClickbait,effective_threshold,badge_level:level,
      label:isClickbait ? "clickbait" : "non-clickbait",prob_clickbait:0.61}),label);
  }
});

test("badge refuses legacy probabilities, coercion, and contradictory decisions",() => {
  const row = {score:.82,effective_threshold:.4,is_clickbait:true,label:"clickbait",badge_level:"red"};
  for (const score of [undefined,null,"","0.82",NaN,Infinity,-0.1,1.1]) {
    const value = {...row,score,prob_clickbait:.99,probability:.99,confidence:.99};
    assert.equal(P.scorePercent(value),"");
    assert.equal(P.badgeLabel(value),"Chưa phân loại");
  }
  assert.equal(P.badgeLabel({...row,effective_threshold:NaN}),"Chưa phân loại");
  assert.equal(P.badgeLabel({...row,is_clickbait:false,label:"non-clickbait"}),"Chưa phân loại");
});

test("an unresponsive extension message channel cannot keep the UI pending indefinitely",async () => {
  context.chrome = {runtime:{sendMessage:() => new Promise(() => {})}};
  try {
    assert.equal((await C.sendRuntime({type:"CHECK_BACKEND"},10)).code,"timeout");
    context.chrome.runtime.sendMessage = () => { throw new Error("Extension context invalidated"); };
    assert.equal((await C.sendRuntime({type:"CHECK_BACKEND"},10)).code,"connection");
  } finally {
    delete context.chrome;
  }
});
