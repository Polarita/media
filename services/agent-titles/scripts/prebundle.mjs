import path from "node:path";
import { bundle } from "@remotion/bundler";

const entry = path.resolve("src/index.ts");
const outDir = path.resolve("bundle");
console.log("Bundling Remotion compositions:", entry, "->", outDir);
await bundle({
  entryPoint: entry,
  outDir,
  webpackOverride: (cfg) => cfg,
});
console.log("Remotion bundle complete.");
