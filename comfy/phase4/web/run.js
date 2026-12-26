import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { validRun, runFromOutput, mediaForRun } from "./run_state.js";

function videoURL(run, relative) {
  const parts = relative.split(/[\\/]/);
  const filename = parts.pop();
  const subfolder = ["ASMO_1_4", run, ...parts].join("/");
  return api.apiURL("/view?" + new URLSearchParams({filename, subfolder, type:"output"}));
}

app.registerExtension({
  name:"AudioAnalyze.Phase4Review",
  nodeCreated(node) {
    if (["AAOWindowPlan","AAOSceneWindow","AAOASMOMotionLoop"].includes(node.comfyClass)) {
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = "Execution details";
      const pre = document.createElement("pre");
      pre.style.cssText="max-height:160px;overflow:auto;white-space:pre-wrap";
      details.style.cssText="color:#eee;background:#24272a;padding:5px;font:12px system-ui;overflow:auto";
      details.append(summary,pre);
      node.addDOMWidget("details","ASMO_EVIDENCE",details,{serialize:false});
      const executed = node.onExecuted;
      node.onExecuted = function(output) {
        executed?.call(this,output);
        pre.textContent=(output?.text || []).join("\n");
      };
    }
    if (node.comfyClass !== "AAOContinuous") return;
    const panel = document.createElement("div");
    panel.style.cssText = "color:#eee;background:#24272a;padding:8px;overflow:auto;font:13px system-ui";
    const label = document.createElement("div");
    label.textContent = "Waiting for a GTRG run.";
    const input = document.createElement("input");
    input.type = "text";
    input.placeholder = "Saved run ID";
    input.setAttribute("aria-label", "Saved run ID");
    input.style.cssText = "width:65%";
    const view = document.createElement("button");
    view.textContent = "View run";
    const video = document.createElement("video");
    video.controls = true;
    video.preload = "metadata";
    video.playsInline = true;
    video.style.cssText = "width:100%;max-height:360px;display:none";
    const links = document.createElement("div");
    const buttons = document.createElement("div");
    const history = document.createElement("div");
    panel.append(label,input,view,video,links,buttons,history);
    const widget = node.addDOMWidget("run_status","ASMO_RUN_STATUS",panel,{serialize:false});
    widget.computeSize = width => [width,480];
    let run = "", timer, stopped = false, generation = 0, last = "";
    const terminal = new Set(["complete","complete_draft","failed","operator_rejected"]);

    function clearMedia() {
      video.pause();
      video.removeAttribute("src");
      video.style.display = "none";
      links.replaceChildren();
      buttons.replaceChildren();
      history.replaceChildren();
    }
    function showRun(value) {
      if (!validRun(value)) {
        label.textContent = "Enter an exact saved run ID.";
        return;
      }
      if (stopped) return;
      run = value;
      input.value = value;
      node.properties ||= {};
      node.properties.gtrgLastRun = value;
      generation++;
      last = "";
      window.clearTimeout(timer);
      clearMedia();
      label.textContent = "Loading " + value;
      refresh(generation);
    }
    view.onclick = () => showRun(input.value.trim());
    input.addEventListener("keydown", event => {
      if (event.key === "Enter") { event.preventDefault(); showRun(input.value.trim()); }
    });
    const executed = node.onExecuted;
    node.onExecuted = function(output) {
      executed?.call(this,output);
      const allocated = runFromOutput(output);
      if (allocated) showRun(allocated); // auto:prefix remains unchanged for the next queue.
    };

    async function refresh(token) {
      if (stopped || token !== generation || !run) return;
      const active = run;
      let done = false;
      try {
        const route = "/asmo-phase4/"+encodeURIComponent(active)+"/status";
        const response = await api.fetchApi(route,{cache:"no-store"});
        if (!response.ok) throw Error("Run status unavailable: HTTP "+response.status);
        const s = await response.json();
        if (stopped || token !== generation) return; // ignore stale response after selecting another run
        done = terminal.has(s.state);
        const key = JSON.stringify(s);
        if (last === key) return;
        last = key;
        label.textContent = [
          active, s.state?.replaceAll("_"," "), s.scene && "Scene "+s.scene,
          s.quality_status && "Quality: "+s.quality_status,
          s.export?.frames != null && s.export.frames+" frames",
          s.error
        ].filter(Boolean).join(" | ");
        const media = mediaForRun(s,active);
        links.replaceChildren();
        const status = document.createElement("a");
        status.href = api.apiURL(route);
        status.textContent = "Run status";
        status.target = "_blank";
        status.rel = "noopener";
        links.append(status);
        if (media) {
          const url = videoURL(active,media.relative);
          if (video.getAttribute("src") !== url) video.src = url;
          video.style.display = "block";
          const a = document.createElement("a");
          a.href = url;
          a.textContent = media.final ? (media.draft ? " | Open finished draft" : " | Open finished video") : " | Open candidate";
          a.target = "_blank";
          a.rel = "noopener";
          links.append(a);
        } else {
          video.pause();
          video.removeAttribute("src");
          video.style.display = "none";
        }
        history.replaceChildren();
        for (const c of (Array.isArray(s.candidates) ? s.candidates : [])) {
          const media = mediaForRun({candidates:[c]},active);
          if (!media) continue;
          const a = document.createElement("a");
          a.textContent = "Scene "+c.scene+" | "+c.decision;
          a.href = videoURL(active,media.relative);
          a.target = "_blank";
          a.rel = "noopener";
          a.style.cssText = "display:block;color:#a7dcdc";
          history.append(a);
        }
        buttons.replaceChildren();
        if (s.state === "review_required") for (const [action,title] of
          [["approve","Approve this take and continue"],["reject","Reject this take"]]) {
          const b = document.createElement("button");
          b.textContent = title;
          b.onclick = async () => {
            if (!window.confirm(title+"? Scene "+s.scene)) return;
            b.disabled = true;
            try {
              const result = await api.fetchApi("/asmo-phase4/"+encodeURIComponent(active)+"/review",{
                method:"POST",headers:{"Content-Type":"application/json"},
                body:JSON.stringify({decision:action,sha256:s.sha256})});
              if (!result.ok) throw Error(await result.text());
              if (token === generation) buttons.replaceChildren();
            } catch(e) { label.textContent = String(e); b.disabled = false; }
          };
          buttons.append(b);
        }
      } catch(e) {
        if (token === generation && !stopped) label.textContent = String(e);
      } finally {
        if (!stopped && token === generation && !done) timer = window.setTimeout(() => refresh(token),3500);
      }
    }
    const previous = node.onRemoved;
    node.onRemoved = function(...args) {
      stopped = true;
      window.clearTimeout(timer);
      video.pause();
      return previous?.apply(this,args);
    };
    // Wait for workflow deserialization. An explicit saved run can be reopened
    // without queueing anything; an auto-name is never sent as a status ID.
    timer = window.setTimeout(() => {
      if (run || stopped) return;
      const restored = node.properties?.gtrgLastRun;
      const configured = node.widgets?.find(w => w.name === "run_name")?.value;
      if (validRun(restored)) showRun(restored);
      else if (validRun(configured) && configured !== "auto") showRun(configured);
    },500);
  }
});
