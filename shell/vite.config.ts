import { defineConfig } from "vite";

export default defineConfig(({ mode }) => {
  const isTrial = mode === "trial" || process.env.VITE_THERMAL_MODE === "trial";
  const base = process.env.VITE_BASE_PATH || (isTrial ? "/thermal/try/" : "/");
  const outDir = process.env.VITE_OUT_DIR || (isTrial ? "../site/try" : "dist");

  return {
    base,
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
