(() => {
  const REPO = 'DwwLSM/thermal';
  const RELEASES_URL = `https://github.com/${REPO}/releases`;
  const API_URL = `https://api.github.com/repos/${REPO}/releases?per_page=10`;
  const FALLBACK_TAG = 'v0.1.1';

  const PLATFORMS = {
    'windows-x64': {
      label: 'Download for Windows x64',
      suffix: '-windows-x64.zip',
    },
    'macos-arm64': {
      label: 'Download for macOS (Apple Silicon)',
      suffix: '-macos-arm64.tar.gz',
    },
    'linux-x64': {
      label: 'Download for Linux x64',
      suffix: '-linux-x64.tar.gz',
    },
  };

  function detectPlatform() {
    const ua = (navigator.userAgent || '').toLowerCase();
    const plat = (navigator.platform || '').toLowerCase();
    if (ua.includes('win') || plat.includes('win')) return 'windows-x64';
    if (ua.includes('mac') || plat.includes('mac')) return 'macos-arm64';
    if (ua.includes('linux') || plat.includes('linux')) return 'linux-x64';
    return 'windows-x64';
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return '';
    if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${bytes} B`;
  }

  function applyPlatformHighlight(detected) {
    document.querySelectorAll('.dl-card').forEach((card) => {
      const target = card.getAttribute('data-platform');
      const isRec = target === detected;
      card.classList.toggle('recommended', isRec);
      const badge = card.querySelector('.dl-badge');
      if (badge && isRec) {
        badge.textContent = 'Detected';
      }
    });
  }

  function updatePrimaryCta(detected, releaseUrl, assetUrls) {
    const cta = document.getElementById('hero-download');
    if (!cta) return;
    const info = PLATFORMS[detected] || PLATFORMS['windows-x64'];
    const labelEl = cta.querySelector('[data-cta-label]');
    if (labelEl) labelEl.textContent = info.label;
    cta.setAttribute('href', assetUrls[detected] || releaseUrl || RELEASES_URL);
  }

  function applyFallback(detected) {
    const releaseUrl = `${RELEASES_URL}/tag/${FALLBACK_TAG}`;
    const versionEl = document.getElementById('release-version');
    if (versionEl) versionEl.textContent = FALLBACK_TAG;

    const statusEl = document.getElementById('release-status');
    if (statusEl) {
      statusEl.textContent = `Latest release metadata unavailable offline — links open GitHub Releases (${FALLBACK_TAG}).`;
    }

    const assetUrls = {};
    Object.entries(PLATFORMS).forEach(([key, meta]) => {
      const card = document.querySelector(`.dl-card[data-platform="${key}"]`);
      if (!card) return;
      const fileEl = card.querySelector('[data-file]');
      const linkEl = card.querySelector('[data-download-link]');
      const sizeEl = card.querySelector('[data-size]');
      if (fileEl) fileEl.textContent = `thermal-${FALLBACK_TAG}${meta.suffix}`;
      if (linkEl) linkEl.setAttribute('href', releaseUrl);
      if (sizeEl) sizeEl.textContent = 'GitHub Releases';
      assetUrls[key] = releaseUrl;
    });

    updatePrimaryCta(detected, releaseUrl, assetUrls);
  }

  async function hydrateReleases() {
    const detected = detectPlatform();
    applyPlatformHighlight(detected);

    try {
      const res = await fetch(API_URL, {
        headers: { Accept: 'application/vnd.github+json' },
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const releases = await res.json();
      if (!Array.isArray(releases)) throw new Error('Invalid release payload');

      const latest = releases.find((r) => r && !r.draft);
      if (!latest) {
        applyFallback(detected);
        return;
      }

      const tag = latest.tag_name || FALLBACK_TAG;
      const releaseUrl = latest.html_url || RELEASES_URL;
      const assets = Array.isArray(latest.assets) ? latest.assets : [];

      const versionEl = document.getElementById('release-version');
      if (versionEl) {
        versionEl.textContent = latest.prerelease ? `${tag} prerelease` : tag;
      }

      const notesLink = document.getElementById('release-notes-link');
      if (notesLink) notesLink.setAttribute('href', releaseUrl);

      const shaAsset = assets.find((a) => a.name === 'SHA256SUMS.txt');
      const shaLink = document.getElementById('sha256-link');
      if (shaLink) {
        shaLink.setAttribute('href', shaAsset ? shaAsset.browser_download_url : releaseUrl);
      }

      const assetUrls = {};
      let availableCount = 0;

      Object.entries(PLATFORMS).forEach(([key, meta]) => {
        const card = document.querySelector(`.dl-card[data-platform="${key}"]`);
        if (!card) return;
        const fileEl = card.querySelector('[data-file]');
        const linkEl = card.querySelector('[data-download-link]');
        const sizeEl = card.querySelector('[data-size]');

        const match = assets.find(
          (a) => typeof a.name === 'string' && a.name.endsWith(meta.suffix)
        );
        if (match) {
          availableCount += 1;
          assetUrls[key] = match.browser_download_url;
          if (fileEl) fileEl.textContent = match.name;
          if (linkEl) {
            linkEl.setAttribute('href', match.browser_download_url);
            linkEl.textContent = 'Download';
          }
          if (sizeEl) sizeEl.textContent = formatBytes(match.size);
        } else {
          assetUrls[key] = releaseUrl;
          if (fileEl) fileEl.textContent = `thermal-${tag}${meta.suffix}`;
          if (linkEl) {
            linkEl.setAttribute('href', releaseUrl);
            linkEl.textContent = 'View Release';
          }
          if (sizeEl) sizeEl.textContent = 'Pending CI build';
        }
      });

      const statusEl = document.getElementById('release-status');
      if (statusEl) {
        const dateStr = latest.published_at
          ? new Date(latest.published_at).toISOString().slice(0, 10)
          : '';
        statusEl.textContent = `Release ${tag}${dateStr ? ` · published ${dateStr}` : ''} · ${availableCount}/3 platform binaries attached`;
      }

      updatePrimaryCta(detected, releaseUrl, assetUrls);
    } catch (_) {
      applyFallback(detected);
    }
  }

  hydrateReleases();
})();
