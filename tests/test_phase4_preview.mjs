import test from "node:test";
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
const code=await readFile(new URL("../comfy/phase4/web/run_state.js",import.meta.url),"utf8");
const {validRun,runFromOutput,mediaForRun}=await import("data:text/javascript;base64,"+Buffer.from(code).toString("base64"));
const run="Motion-Pilot-34a07776abda";
test("automatic run ID comes from allocated parent status",()=>{
  assert.equal(validRun("auto:Motion-Pilot"),false);
  assert.equal(runFromOutput({text:["C:\\ComfyUI\\output\\ASMO_1_4\\"+run+"\\status.json"]}),run);
  assert.equal(runFromOutput({text:["/output/ASMO_1_4/"+run+"/scene_001/accepted.json"]}),"");
  assert.equal(runFromOutput({text:["/output/ASMO_1_4/../status.json"]}),"");
});
test("both finished states play their exact saved file",()=>{
  for(const [state,filename,draft] of [["complete","continuous.mp4",false],["complete_draft","continuous-draft.mp4",true]]){
    assert.deepEqual(mediaForRun({state,export:{path:"C:\\output\\ASMO_1_4\\"+run+"\\"+filename}},run),{relative:filename,final:true,draft});
  }
});
test("never substitute stale or unverified final media",()=>{
  assert.equal(mediaForRun({state:"complete_draft",export:{path:"/output/ASMO_1_4/other/continuous-draft.mp4"}},run),null);
  assert.equal(mediaForRun({state:"complete_draft",export:{path:"/output/ASMO_1_4/"+run+"/continuous.mp4"}},run),null);
  assert.equal(mediaForRun({state:"rendering",preview:"../bad.mp4"},run),null);
  const preview="candidates/scene_001/"+"a".repeat(64)+"/preview.mp4";
  assert.deepEqual(mediaForRun({state:"rendering",candidates:[{preview}]},run),{relative:preview,final:false,draft:false});
});
