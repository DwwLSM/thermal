/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_THERMAL_MODE?: string;
  readonly VITE_BASE_PATH?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
