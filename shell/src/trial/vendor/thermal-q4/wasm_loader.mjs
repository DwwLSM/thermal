// Dynamic WASM loader for Thermal-Q4:
// Selects `thermal-q4-mt.js` (-pthread + SIMD128) ONLY when `crossOriginIsolated === true`
// and SharedArrayBuffer is available; otherwise loads `thermal-q4-st.js` cleanly with zero
// requirement for coi-serviceworker on static hosts like GitHub Pages.

import createThermalQ4StModule from './wasm/thermal-q4-st.js';

export async function loadThermalQ4Wasm({ preferPthreads = true, mtUrl = null } = {}) {
  const isCoi = Boolean(
    typeof globalThis !== 'undefined' &&
    globalThis.crossOriginIsolated === true &&
    typeof SharedArrayBuffer !== 'undefined'
  );

  if (preferPthreads && isCoi) {
    try {
      const resolvedMtUrl = mtUrl || new URL('./wasm/thermal-q4-mt.js', import.meta.url).href;
      // Avoid Vite static pre-bundling errors if MT artifacts are absent or hosted separately
      const mtFactoryMod = await import(/* @vite-ignore */ resolvedMtUrl);
      const factory = mtFactoryMod.default || mtFactoryMod.createThermalQ4Module;
      if (typeof factory === 'function') {
        const mod = await factory();
        const hasPthreads = Boolean(mod._thermal_q4_has_pthreads && mod._thermal_q4_has_pthreads() === 1);
        const hasSimd128 = Boolean(mod._thermal_q4_has_simd128 && mod._thermal_q4_has_simd128() === 1);
        return {
          mod,
          variant: hasPthreads ? 'mt' : 'st',
          crossOriginIsolated: true,
          hasPthreads,
          hasSimd128,
        };
      }
    } catch {
      // Clean fallback to ST WASM + M5 prefetch when MT build is unavailable or blocked
    }
  }

  const mod = await createThermalQ4StModule();
  const hasSimd128 = Boolean(mod._thermal_q4_has_simd128 && mod._thermal_q4_has_simd128() === 1);
  return {
    mod,
    variant: 'st',
    crossOriginIsolated: isCoi,
    hasPthreads: false,
    hasSimd128,
  };
}
