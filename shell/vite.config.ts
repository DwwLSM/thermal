import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Plugin } from "vite";

function trialPhpEmbedDevPlugin(isTrial: boolean): Plugin | null {
  if (!isTrial) return null;
  const embedDist = path.resolve(__dirname, "../../../php-flow-studio/dist");
  const mime: Record<string, string> = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".wasm": "application/wasm",
    ".so": "application/octet-stream",
    ".woff2": "font/woff2",
    ".json": "application/json",
    ".svg": "image/svg+xml",
  };
  return {
    name: "thermal-trial-php-embed-dev",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const raw = (req.url || "").split("?")[0] || "";
        const marker = "/php-embed/";
        const idx = raw.indexOf(marker);
        if (idx < 0 || !fs.existsSync(embedDist)) return next();
        const sub = raw.slice(idx + marker.length) || "index.html";
        const full = path.resolve(embedDist, sub);
        if (!full.startsWith(embedDist) || !fs.existsSync(full) || fs.statSync(full).isDirectory()) {
          return next();
        }
        const ext = path.extname(full).toLowerCase();
        res.setHeader("Content-Type", mime[ext] || "application/octet-stream");
        fs.createReadStream(full).pipe(res);
      });
    },
  };
}

export default defineConfig(({ mode }) => {
  const isTrial = mode === "trial" || process.env.VITE_THERMAL_MODE === "trial";
  const base = process.env.VITE_BASE_PATH || (isTrial ? "/thermal/try/" : "/");
  const outDir = process.env.VITE_OUT_DIR || (isTrial ? "../site/try" : "dist");
  const embedPlugin = trialPhpEmbedDevPlugin(isTrial);

  return {
    base,
    plugins: embedPlugin ? [embedPlugin] : [],
    define: {
      "import.meta.env.VITE_THERMAL_MODE": JSON.stringify(isTrial ? "trial" : "desktop"),
    },
    server: {
      host: "127.0.0.1",
      port: 5173,
      proxy: isTrial
        ? undefined
        : {
            "/api": {
              target: "http://127.0.0.1:7788",
              changeOrigin: false,
            },
          },
    },
    worker: {
      format: "es",
    },
    build: {
      outDir,
      emptyOutDir: true,
      sourcemap: false,
      target: "es2022",
    },
  };
});
