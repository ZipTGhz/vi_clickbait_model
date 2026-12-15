import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(new URL("../src/web_threshold_state.js",import.meta.url),"utf8");
const catalog = {
  lr:{id:"lr",status:"loaded",full:40,masked:53,html:{initial:"LR"}},
  svm:{id:"svm",status:"loaded",full:29,masked:39,html:{initial:"SVM"}},
  cnn:{id:"cnn",status:"not_loaded",full:37,masked:67,html:{initial:"CNN",loaded:"CNN loaded"}}
};

function setup() {
  const deferred = [];
  let replacement = null;
  const card = {dataset:{modelId:"cnn"},replaceWith:value => { replacement = value; }};
  const sandbox = vm.createContext({
    AbortSignal,
    document:{
      createElement:() => ({innerHTML:"",content:{firstElementChild:"updated",
        querySelectorAll:() => [{classList:{add(){}}},{classList:{add(){}}}]}}),
      querySelector:() => card
    },
    fetch:() => new Promise(resolve => deferred.push(resolve))
  });
  vm.runInContext(source,sandbox);
  const controller = sandbox.clickbaitWebThresholds;
  controller.init(catalog);
  const update = (model,action,value) => controller.update(catalog,model,action,value);
  const inputs = model => Array.from(controller.inputs(model,82,47));
  return {controller,update,inputs,deferred,replacement:() => replacement};
}

test("duplicate model and mode events preserve independent model profiles",() => {
  const {update,inputs,controller} = setup();
  assert.deepEqual(inputs("lr"),[false,40,53]);
  update("svm","select");
  update("svm","mode",true);
  update("svm","full",82);
  update("svm","masked",47);
  update("svm","mode",true);
  update("lr","select");
  assert.deepEqual(inputs("lr"),[false,40,53]);
  update("lr","mode",true);
  update("lr","masked",62);
  update("svm","select");
  const paint = update("svm","select");
  assert.deepEqual([paint[0],paint[1].value,paint[2].value],[true,82,47]);
  assert.deepEqual(inputs("svm"),[true,82,47]);
  assert.deepEqual(inputs("lr"),[true,40,62]);
  assert.deepEqual(Array.from(controller.drafts().lr),[true,40,62]);
  update("svm","reset");
  assert.deepEqual(inputs("svm"),[false,29,39]);
  assert.deepEqual(inputs("lr"),[true,40,62]);
});

test("a submission during a model switch uses the selected model profile before painting sliders",() => {
  const {update,inputs} = setup();
  update("svm","select");
  update("svm","mode",true);
  update("svm","full",82);
  update("svm","masked",47);
  assert.deepEqual(inputs("lr"),[false,40,53]);
  update("lr","select");
  assert.deepEqual(inputs("svm"),[true,82,47]);
});

test("cold-model status arriving after a switch cannot repaint the active model",async () => {
  const {update,inputs,deferred,replacement} = setup();
  update("cnn","select");
  assert.equal(deferred.length,1);
  update("svm","select");
  deferred[0]({ok:true,json:async () => ({models:[{id:"cnn",status:"loaded"}]})});
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(replacement(),null);
  assert.deepEqual(inputs("svm"),[false,29,39]);
  assert.equal(update("cnn","select")[3],"CNN loaded");
  assert.equal(deferred.length,1);
});
