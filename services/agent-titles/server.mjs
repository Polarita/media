import express from "express";
import fs from "node:fs";
import path from "node:path";
import { renderMedia, renderStill, selectComposition } from "@remotion/renderer";

const PORT = Number(process.env.PORT || 8000);
const SERVE_URL = path.resolve(process.env.REMOTION_BUNDLE_DIR || "/app/bundle");
const ALLOWED_ROOTS = ["/studio/projects", "/media/Videa-nestrihana", "/tmp"];
const TEMPLATES = [
  { id: "IntroTitle", description: "Filmový úvodní titulek (styly: retro8mm, classic, modern)." },
  { id: "ChapterCard", description: "Mezititulek kapitoly." },
  { id: "LowerThird", description: "Spodní popisek scény / osoby." },
  { id: "EndCredits", description: "Plynule rolující závěrečné titulky." },
];

function safeOutPath(p) {
  const rp = path.resolve(p);
  if (!ALLOWED_ROOTS.some((r) => rp === r || rp.startsWith(r + path.sep))) {
    throw new Error(`Nepovolena vystupni cesta: ${p}`);
  }
  fs.mkdirSync(path.dirname(rp), { recursive: true });
  return rp;
}

const CHROMIUM_OPTS = {
  gl: "swangle",
  disableWebSecurity: true,
  headless: true,
};

let renderLock = Promise.resolve();
function withLock(fn) {
  const next = renderLock.then(fn, fn);
  renderLock = next.catch(() => {});
  return next;
}

async function handleRenderStill({ template, props = {}, width = 1280, height = 720, frame = 45, out_path }) {
  const out = safeOutPath(out_path);
  return withLock(async () => {
    const comp = await selectComposition({
      serveUrl: SERVE_URL,
      id: template,
      inputProps: props,
      chromiumOptions: CHROMIUM_OPTS,
    });
    const customComp = { ...comp, width: Number(width), height: Number(height) };
    const safeFrame = Math.max(0, Math.min(customComp.durationInFrames - 1, Number(frame)));
    await renderStill({
      composition: customComp,
      serveUrl: SERVE_URL,
      output: out,
      frame: safeFrame,
      inputProps: props,
      imageFormat: "png",
      chromiumOptions: CHROMIUM_OPTS,
    });
    const st = fs.statSync(out);
    return { output_path: out, size_bytes: st.size, template, width: customComp.width, height: customComp.height, frame: safeFrame };
  });
}

async function handleRenderClip({ template, props = {}, width = 1280, height = 720, fps = 25, duration_s = 4.5, out_path }) {
  const out = safeOutPath(out_path);
  const targetFps = Math.max(15, Math.min(60, Number(fps)));
  const durFrames = Math.max(25, Math.round(Number(duration_s) * targetFps));
  return withLock(async () => {
    const comp = await selectComposition({
      serveUrl: SERVE_URL,
      id: template,
      inputProps: props,
      chromiumOptions: CHROMIUM_OPTS,
    });
    const customComp = {
      ...comp,
      width: Number(width),
      height: Number(height),
      fps: targetFps,
      durationInFrames: durFrames,
    };
    const tmpOut = `${out}.tmp.mp4`;
    await renderMedia({
      composition: customComp,
      serveUrl: SERVE_URL,
      codec: "h264",
      outputLocation: tmpOut,
      inputProps: props,
      pixelFormat: "yuv420p",
      crf: 20,
      concurrency: 1,
      chromiumOptions: CHROMIUM_OPTS,
    });
    fs.renameSync(tmpOut, out);
    const st = fs.statSync(out);
    return {
      output_path: out,
      size_bytes: st.size,
      template,
      width: customComp.width,
      height: customComp.height,
      fps: targetFps,
      duration_s: Number((durFrames / targetFps).toFixed(3)),
    };
  });
}

const TOOL_DEFS = [
  {
    name: "list_templates",
    description: "Vrati seznam dostupnych Remotion 4 titulkovych sablon a stylu.",
    inputSchema: { type: "object", properties: {} },
  },
  {
    name: "render_still",
    description: "Vyrenderuje PNG nahled titulku pres Remotion 4 + Headless Chromium.",
    inputSchema: {
      type: "object",
      properties: {
        template: { type: "string" },
        props: { type: "object" },
        width: { type: "integer", default: 1280 },
        height: { type: "integer", default: 720 },
        frame: { type: "integer", default: 45 },
        out_path: { type: "string" },
      },
      required: ["template", "out_path"],
    },
  },
  {
    name: "render_clip",
    description: "Vyrenderuje animovany H.264 MP4 titulek pres Remotion 4 + Headless Chromium.",
    inputSchema: {
      type: "object",
      properties: {
        template: { type: "string" },
        props: { type: "object" },
        width: { type: "integer", default: 1920 },
        height: { type: "integer", default: 1080 },
        fps: { type: "number", default: 25 },
        duration_s: { type: "number", default: 4.5 },
        out_path: { type: "string" },
      },
      required: ["template", "out_path"],
    },
  },
];

const app = express();
app.use(express.json({ limit: "2mb" }));

app.get("/health", (_req, res) => {
  res.json({
    status: "ok",
    service: "kinolab-titles",
    bundle_ready: fs.existsSync(SERVE_URL),
    tools: TOOL_DEFS.map((t) => t.name),
  });
});

app.post("/mcp", async (req, res) => {
  const { id = null, method, params = {} } = req.body || {};
  if (method === "notifications/initialized") {
    return res.json({ jsonrpc: "2.0", id, result: {} });
  }
  if (method === "initialize") {
    return res.json({
      jsonrpc: "2.0",
      id,
      result: {
        protocolVersion: "2024-11-05",
        serverInfo: { name: "kinolab-titles", version: "0.1.0" },
        capabilities: { tools: { listChanged: false } },
      },
    });
  }
  if (method === "tools/list") {
    return res.json({ jsonrpc: "2.0", id, result: { tools: TOOL_DEFS } });
  }
  if (method === "tools/call") {
    const name = params.name;
    const args = params.arguments || {};
    try {
      let out;
      if (name === "list_templates") {
        out = { templates: TEMPLATES, styles: ["retro8mm", "classic", "modern"] };
      } else if (name === "render_still") {
        out = await handleRenderStill(args);
      } else if (name === "render_clip") {
        out = await handleRenderClip(args);
      } else {
        return res.json({ jsonrpc: "2.0", id, error: { code: -32601, message: `Unknown tool: ${name}` } });
      }
      return res.json({
        jsonrpc: "2.0",
        id,
        result: {
          content: [{ type: "text", text: JSON.stringify(out) }],
          structuredContent: out,
          isError: false,
        },
      });
    } catch (err) {
      return res.json({
        jsonrpc: "2.0",
        id,
        result: {
          content: [{ type: "text", text: JSON.stringify({ error: String(err?.message || err) }) }],
          isError: true,
        },
      });
    }
  }
  return res.json({ jsonrpc: "2.0", id, error: { code: -32601, message: `Method not found: ${method}` } });
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(`kinolab-titles (Remotion 4) listening on :${PORT}, bundle=${SERVE_URL}`);
});
