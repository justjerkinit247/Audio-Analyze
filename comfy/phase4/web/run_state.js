// Pure helpers shared by the workflow preview and offline tests.
export function validRun(value) {
  return typeof value === "string" && /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(value);
}

export function runFromOutput(output) {
  // Parent execution returns the exact allocated status.json path. Child
  // checkpoint/video receipts are deliberately not allowed to change identity.
  for (const text of (Array.isArray(output?.text) ? output.text : [output?.text])) {
    if (typeof text !== "string") continue;
    const match = text.replaceAll("\\", "/").match(/(?:^|\/)ASMO_1_4\/([A-Za-z0-9][A-Za-z0-9_-]{0,63})\/status\.json$/);
    if (match && validRun(match[1])) return match[1];
  }
  return "";
}

export function mediaForRun(state, run) {
  if (!validRun(run)) return null;
  const definitive = state?.state === "complete" ? "continuous.mp4" :
    state?.state === "complete_draft" ? "continuous-draft.mp4" : null;
  if (definitive) {
    const path = String(state.export?.path ?? "").replaceAll("\\", "/");
    if (path.endsWith("/ASMO_1_4/" + run + "/" + definitive)) {
      return {relative:definitive, final:true, draft:state.state === "complete_draft"};
    }
    return null; // Never substitute a candidate for a reported final export.
  }
  const candidates = Array.isArray(state?.candidates) ? state.candidates : [];
  const candidate = state?.preview || candidates.at(-1)?.preview;
  return typeof candidate === "string" && /^candidates\/scene_\d+\/[a-f0-9]{64}\/preview\.mp4$/.test(candidate)
    ? {relative:candidate,final:false,draft:false} : null;
}
