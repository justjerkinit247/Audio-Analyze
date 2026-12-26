import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

app.registerExtension({
    name: "GTRG.Rhythmic.Preview",
    nodeCreated(node) {
        if (node.comfyClass !== "GTRGRhythmicExport") return;
        const panel = document.createElement("div");
        const status = document.createElement("div");
        status.style.whiteSpace = "pre-wrap";
        status.textContent = "Enable export to encode a separate edited reel.";
        const video = document.createElement("video");
        video.controls = true;
        video.preload = "metadata";
        video.playsInline = true;
        video.style.cssText = "width:100%;max-height:360px;display:none";
        const link = document.createElement("a");
        link.textContent = "Open edited reel";
        link.target = "_blank";
        link.rel = "noopener";
        link.style.display = "none";
        panel.append(status, video, link);
        const widget = node.addDOMWidget("edited_reel", "gtrg_editorial_video", panel, {serialize:false});
        widget.computeSize = width => [width, 320];
        const clear = () => {
            video.pause();
            video.removeAttribute("src");
            video.load();
            video.style.display = "none";
            link.removeAttribute("href");
            link.style.display = "none";
        };
        const previous = node.onExecuted;
        node.onExecuted = function(output) {
            previous?.call(this, output);
            clear();
            status.textContent = (output.text || []).join("\n");
            const media = output.gtrg_editorial_video?.[0];
            if (!media || media.type !== "output" || media.filename !== "edited.mp4"
                || !/^GTRG_Rhythmic\/[a-f0-9]{32}$/.test(media.subfolder)) return;
            const url = api.apiURL("/view?" + new URLSearchParams(media));
            video.src = url;
            video.style.display = "block";
            link.href = url;
            link.style.display = "block";
        };
        const removed = node.onRemoved;
        node.onRemoved = function() {
            clear();
            return removed?.apply(this, arguments);
        };
    },
});

