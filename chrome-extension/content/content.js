(() => {
  'use strict';

  const VESTIR_INSTANCE = `${Date.now()}_${Math.random().toString(36).slice(2)}`;

  try {
    if (!chrome.runtime?.id) {
      return;
    }
    if (typeof window.__VESTIR_TEARDOWN__ === 'function') {
      window.__VESTIR_TEARDOWN__();
    }
    window.__VESTIR_ACTIVE_INSTANCE__ = VESTIR_INSTANCE;
    window.__VESTIR_CONTENT_READY__ = true;
  } catch {
    return;
  }

  function isActiveInstance() {
    return window.__VESTIR_ACTIVE_INSTANCE__ === VESTIR_INSTANCE;
  }

  const BACKEND = 'http://127.0.0.1:8011';
  const MODEL_SCAN_LIMIT = 3;
  const MODEL_SWAP_DELAY_MS = 4000;
  const MODEL_MODE_KEY = 'vestirModelModeEnabled';

  let floatBtn = null;
  let toastEl = null;
  let tryOnResult = null;
  let productImages = [];
  let modelModeEnabled = false;
  let modelModeBusy = false;
  let modelModeCache = {};
  let modelModeLastToastAt = 0;
  let modelModeRanForUrl = '';
  const MODEL_CACHE_LIMIT = 40;
  let reloadNoticeShown = false;

  function isExtensionAlive() {
    if (!isActiveInstance()) return false;
    try {
      return Boolean(chrome.runtime?.id);
    } catch {
      return false;
    }
  }

  function safeSendResponse(sendResponse, payload) {
    if (!isActiveInstance() || !isExtensionAlive()) return;
    try {
      sendResponse(payload);
    } catch (err) {
      if (!isContextInvalidatedError(err)) {
        console.warn('[Vestir] sendResponse failed:', err);
      }
    }
  }

  function notifyExtensionReloadNeeded() {
    if (reloadNoticeShown) return;
    reloadNoticeShown = true;
    showToast('Vestir was updated. Refresh this page (F5), then try again.', 'error');
  }

  function normalizeTryOnError(respBody, statusText, statusCode) {
    const detail = respBody?.detail;
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail)) return detail.map(d => d.msg || JSON.stringify(d)).join('; ');
    return statusText || `HTTP ${statusCode}`;
  }

  function shortHash(input) {
    const text = String(input || '');
    let h = 0;
    for (let i = 0; i < text.length; i += 1) {
      h = ((h << 5) - h) + text.charCodeAt(i);
      h |= 0;
    }
    return String(Math.abs(h));
  }

  function isContextInvalidatedError(err) {
    const msg = String(err?.message || err || '');
    return msg.includes('Extension context invalidated')
      || msg.includes('message port closed')
      || msg.includes('Receiving end does not exist');
  }

  function formatFetchError(err) {
    const msg = String(err?.message || err || '');
    if (msg === 'Failed to fetch' || msg.includes('NetworkError') || msg.includes('Network request failed')) {
      return 'Cannot reach Vestir backend. Run .\\start.ps1 and keep http://127.0.0.1:8011 running.';
    }
    return msg;
  }

  function runtimeMessage(message) {
    return new Promise((resolve) => {
      if (!isActiveInstance()) {
        resolve({ success: false, contextInvalid: true });
        return;
      }
      try {
        chrome.runtime.sendMessage(message, (response) => {
          const err = chrome.runtime.lastError;
          if (err) {
            if (isContextInvalidatedError(err)) {
              resolve({ success: false, contextInvalid: true });
              return;
            }
            resolve({ success: false, error: err.message || String(err) });
            return;
          }
          resolve(response || { success: true });
        });
      } catch (err) {
        if (isContextInvalidatedError(err)) {
          resolve({ success: false, contextInvalid: true });
          return;
        }
        resolve({ success: false, error: err?.message || String(err) });
      }
    });
  }

  async function storageLocalGet(keys) {
    const resp = await runtimeMessage({ type: 'VESTIR_STORAGE_GET', keys });
    if (resp.contextInvalid) {
      notifyExtensionReloadNeeded();
      return {};
    }
    if (!resp.success) {
      console.warn('[Vestir] storage get failed:', resp.error);
      return {};
    }
    return resp.data || {};
  }

  async function storageLocalSet(value) {
    const resp = await runtimeMessage({ type: 'VESTIR_STORAGE_SET', value });
    if (resp.contextInvalid) {
      notifyExtensionReloadNeeded();
      return false;
    }
    if (!resp.success) {
      console.warn('[Vestir] storage set failed:', resp.error);
      return false;
    }
    return true;
  }

  function normalizeImageSource(img) {
    return img.dataset.vestirOriginalSrc || img.currentSrc || img.src || '';
  }

  function isLikelyProductImage(img) {
    const src = normalizeImageSource(img);
    if (!src) return false;
    const lower = src.toLowerCase();
    if (lower.startsWith('data:')) return false;
    if (lower.includes('logo') || lower.includes('icon') || lower.includes('avatar')) return false;
    const rect = img.getBoundingClientRect();
    if (rect.width < 100 || rect.height < 100) return false;
    return true;
  }

  function findProductImages(limit = 5) {
    const imgs = document.querySelectorAll('img');
    const candidates = [];
    const seen = new Set();
    imgs.forEach(img => {
      const src = normalizeImageSource(img);
      if (!src || seen.has(src)) return;
      seen.add(src);
      if (!isLikelyProductImage(img)) return;
      const rect = img.getBoundingClientRect();
      candidates.push({ src, width: rect.width, height: rect.height, img, rect });
    });
    candidates.sort((a, b) => (b.width * b.height) - (a.width * a.height));
    return candidates.slice(0, limit);
  }

  function maybeToast(message, type = 'info', cooldownMs = 3000) {
    const now = Date.now();
    if ((now - modelModeLastToastAt) < cooldownMs) return;
    modelModeLastToastAt = now;
    showToast(message, type);
  }

  function createFloatButton() {
    if (floatBtn) return;
    floatBtn = document.createElement('button');
    floatBtn.id = 'vestir-float-btn';
    floatBtn.innerHTML = '✨ Add to Vestir';
    floatBtn.addEventListener('click', () => {
      void (async () => {
        if (!isActiveInstance() || !isExtensionAlive()) {
          notifyExtensionReloadNeeded();
          return;
        }
        const images = findProductImages();
        if (images.length === 0) {
          showToast('No product images found on this page', 'error');
          return;
        }
        const bestImage = images[0];
        try {
          const resp = await fetch(bestImage.src);
          const blob = await resp.blob();
          const formData = new FormData();
          formData.append('file', blob, 'product.jpg');
          const apiResp = await fetch(`${BACKEND}/api/upload/gemini`, {
            method: 'POST',
            body: formData,
          });
          const result = await apiResp.json();
          showToast(`Added to wardrobe! ${result.id ? 'Check your Vestir app.' : ''}`, 'success');
        } catch (err) {
          showToast(`Failed: ${err.message}`, 'error');
        }
      })().catch((err) => {
        if (!isContextInvalidatedError(err)) {
          console.warn('[Vestir] add-to-wardrobe failed:', err);
        }
      });
    });
    document.body.appendChild(floatBtn);
  }

  function showToast(message, type = 'info') {
    if (toastEl) toastEl.remove();
    toastEl = document.createElement('div');
    toastEl.id = 'vestir-toast';
    toastEl.className = type;
    toastEl.textContent = message;
    document.body.appendChild(toastEl);
    setTimeout(() => {
      if (toastEl) {
        toastEl.style.opacity = '0';
        toastEl.style.transition = 'opacity 0.3s';
        setTimeout(() => { if (toastEl) toastEl.remove(); }, 300);
      }
    }, 3000);
  }

  function buildStorageUrl(imagePath) {
    const normalized = String(imagePath || '').replace(/^\/+/, '');
    if (normalized.startsWith('data/storage/')) {
      return `${BACKEND}/${normalized}`;
    }
    return `${BACKEND}/data/storage/${normalized}`;
  }

  function base64ToBlob(base64, mime) {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    return new Blob([bytes], { type: mime || 'image/png' });
  }

  async function loadResultImageBlob(meta, remoteUrl) {
    if (meta?.imageBase64) {
      const blob = base64ToBlob(meta.imageBase64, meta.imageMime || 'image/png');
      if (!blob.size) {
        throw new Error('Try-on image preview was empty');
      }
      return blob;
    }

    const resp = await runtimeMessage({ type: 'VESTIR_FETCH_BYTES', url: remoteUrl });
    if (resp.contextInvalid) {
      throw new Error('Extension was updated. Refresh this page and try again.');
    }
    if (!resp.success) {
      throw new Error(formatFetchError(new Error(resp.error || meta?.preview_fetch_error || 'Could not load try-on image')));
    }
    if (!resp.imageBase64) {
      throw new Error(meta?.preview_fetch_error || 'Try-on image transfer failed');
    }
    const blob = base64ToBlob(resp.imageBase64, resp.mime || 'image/png');
    if (!blob.size) {
      throw new Error('Try-on image file was empty');
    }
    return blob;
  }

  async function fetchImageBlobUrl(meta, remoteUrl) {
    const blob = await loadResultImageBlob(meta, remoteUrl);
    return URL.createObjectURL(blob);
  }

  function formatLocalSaveHint(meta, imageUrl) {
    const rel = meta?.image_url || (meta?.id ? `tryon/${meta.id}.png` : '');
    const lines = [];
    if (rel) {
      lines.push(`Saved on disk: data/storage/${rel.replace(/^\/+/, '')}`);
    }
    if (imageUrl) {
      lines.push(`Open in browser: ${imageUrl}`);
    }
    return lines.join('\n');
  }

  function absolutizeUrl(url) {
    const value = String(url || '').trim();
    if (!value) return '';
    if (value.startsWith('//')) return `https:${value}`;
    return value;
  }

  function largestFromSrcset(srcset) {
    if (!srcset) return '';
    let bestUrl = '';
    let bestWidth = 0;
    srcset.split(',').forEach((entry) => {
      const parts = entry.trim().split(/\s+/);
      if (!parts[0]) return;
      const width = parseInt(parts[1], 10) || 0;
      if (width >= bestWidth) {
        bestWidth = width;
        bestUrl = parts[0];
      }
    });
    return absolutizeUrl(bestUrl);
  }

  function resolveBestProductUrl(img, fallbackSrc) {
    if (!img) return absolutizeUrl(fallbackSrc);
    const picture = img.closest('picture');
    if (picture) {
      const source = picture.querySelector('source[srcset], source[data-srcset]');
      const fromPicture = largestFromSrcset(
        source?.getAttribute('srcset') || source?.dataset?.srcset || '',
      );
      if (fromPicture) return fromPicture;
    }
    const fromSrcset = largestFromSrcset(img.getAttribute('srcset') || img.dataset.srcset || '');
    if (fromSrcset) return fromSrcset;
    const dataSrc = img.dataset.src
      || img.dataset.original
      || img.getAttribute('data-original')
      || img.getAttribute('data-zoom-image');
    if (dataSrc) return absolutizeUrl(dataSrc);
    return absolutizeUrl(normalizeImageSource(img) || fallbackSrc);
  }

  function isCanvasMostlyBlank(canvas) {
    const ctx = canvas.getContext('2d');
    if (!ctx) return true;
    const w = Math.min(32, canvas.width);
    const h = Math.min(32, canvas.height);
    const { data } = ctx.getImageData(0, 0, w, h);
    const r0 = data[0];
    const g0 = data[1];
    const b0 = data[2];
    for (let i = 0; i < data.length; i += 4) {
      if (data[i] !== r0 || data[i + 1] !== g0 || data[i + 2] !== b0) {
        return false;
      }
    }
    return true;
  }

  async function imageElementToBlob(img) {
    if (!img?.complete || !img.naturalWidth || !img.naturalHeight) {
      await new Promise((resolve, reject) => {
        const done = () => resolve();
        img.addEventListener('load', done, { once: true });
        img.addEventListener('error', () => reject(new Error('Image failed to load')), { once: true });
        if (img.complete) done();
      });
    }
    const canvas = document.createElement('canvas');
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Could not read image from page');
    ctx.drawImage(img, 0, 0);
    if (isCanvasMostlyBlank(canvas)) {
      throw new Error('Could not read product image from page (blocked by site security)');
    }
    const blob = await new Promise((resolve, reject) => {
      canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('Could not capture image'))), 'image/jpeg', 0.92);
    });
    return blob;
  }

  async function resolveProductImagePayload(imageSrc) {
    const imgEl = Array.from(document.querySelectorAll('img')).find((img) => {
      const src = normalizeImageSource(img);
      const current = absolutizeUrl(img.currentSrc || img.src || '');
      const target = absolutizeUrl(imageSrc);
      return src === imageSrc || current === target || absolutizeUrl(src) === target;
    });

    const bestUrl = resolveBestProductUrl(imgEl, imageSrc);
    const payload = {
      productImageUrl: bestUrl,
      pageUrl: location.href,
    };

    if (imgEl) {
      try {
        const blob = await imageElementToBlob(imgEl);
        if (blob.size >= 2048) {
          payload.productBuffer = await blob.arrayBuffer();
          payload.productMime = blob.type || 'image/jpeg';
        }
      } catch {
        // Background will fetch productImageUrl directly.
      }
    }

    return payload;
  }

  async function requestEcommerceTryOn(imageSrc, identity) {
    const payload = await resolveProductImagePayload(imageSrc);
    const resp = await runtimeMessage({
      type: 'VESTIR_TRYON_ECOMMERCE',
      ...payload,
      userPhotos: identity.userPhotos || {},
      userAvatar: identity.userAvatar || null,
    });
    if (resp.contextInvalid) {
      notifyExtensionReloadNeeded();
      throw new Error('Extension was updated. Refresh this page and try again.');
    }
    if (!resp.success) {
      throw new Error(formatFetchError(new Error(resp.error || 'Try-on request failed')));
    }
    return resp.data;
  }

  function cleanupTryOnOverlay() {
    if (!tryOnResult) return;
    const img = tryOnResult.querySelector('img[data-vestir-blob-url]');
    if (img?.dataset.vestirBlobUrl) {
      URL.revokeObjectURL(img.dataset.vestirBlobUrl);
    }
    tryOnResult.remove();
    tryOnResult = null;
  }

  function tryOnResultHint(meta) {
    if (!meta) return 'How this garment looks on you';
    if (meta.tryon_mode === 'identity-swap' || meta.identity_applied) {
      return meta.gemini_note || 'You in the store photo — background, pose, and garment preserved from the product image.';
    }
    if (meta.tryon_mode === 'ecommerce-fallback') {
      return 'Fallback mode: garment composited onto your selfie (background may differ from the product page).';
    }
    if (meta.garment_extraction?.source_model) {
      const extraction = meta.garment_extraction.source_model;
      if (!meta.offline) {
        return `You as the model. Garment extracted with ${extraction} and rendered with AI try-on.`;
      }
      return `Preview mode. Garment extracted with ${extraction}; generation used offline fallback.`;
    }
    if (meta.gemini_used) {
      return 'Photorealistic try-on generated with Gemini AI.';
    }
    if (meta.preview_only) {
      return meta.gemini_note || 'Preview only (OpenCV). Set ALLOW_OPENCV_TRYON_FALLBACK=0 and fix Gemini quota for real try-on.';
    }
    if (meta.gemini_note) {
      return meta.gemini_note;
    }
    if (meta.swap_quality === 'opencv' || meta.offline) {
      return 'Preview: local face blend — enable Gemini image quota for photorealistic results.';
    }
    return 'How this garment looks on you';
  }

  async function createTryOnResultOverlay(imageUrl, meta) {
    cleanupTryOnOverlay();
    tryOnResult = document.createElement('div');
    tryOnResult.id = 'vestir-tryon-result';
    tryOnResult.innerHTML = `
      <div class="vestir-tryon-backdrop"></div>
      <div class="vestir-tryon-card">
        <button class="vestir-tryon-close">&times;</button>
        <h3>AI Try-On Result</h3>
        <div class="vestir-tryon-spinner"></div>
        <p class="vestir-tryon-hint">Loading preview...</p>
        <button class="vestir-tryon-close-btn">Close</button>
      </div>
    `;
    document.body.appendChild(tryOnResult);

    const close = () => cleanupTryOnOverlay();
    tryOnResult.querySelectorAll('.vestir-tryon-close, .vestir-tryon-close-btn, .vestir-tryon-backdrop').forEach(el => {
      el.addEventListener('click', close);
    });

    const card = tryOnResult.querySelector('.vestir-tryon-card');
    const loading = tryOnResult.querySelector('.vestir-tryon-spinner');
    const status = tryOnResult.querySelector('.vestir-tryon-hint');

    try {
      const displayUrl = await fetchImageBlobUrl(meta, imageUrl);
      if (!tryOnResult) {
        URL.revokeObjectURL(displayUrl);
        return;
      }
      if (loading) loading.remove();
      const img = document.createElement('img');
      img.alt = 'Try-on result';
      img.src = displayUrl;
      img.dataset.vestirBlobUrl = displayUrl;
      img.addEventListener('error', () => {
        status.textContent = `Preview failed to render. ${formatLocalSaveHint(meta, imageUrl)}`;
        status.classList.add('error');
      });
      status.innerHTML = `
        <span>${tryOnResultHint(meta)}</span>
        <span class="vestir-tryon-path">${formatLocalSaveHint(meta, imageUrl).replace(/\n/g, '<br/>')}</span>
      `;
      card.insertBefore(img, status);
    } catch (err) {
      if (loading) loading.remove();
      status.textContent = `Could not display try-on image: ${err.message || String(err)}`;
      status.classList.add('error');
    }
  }

  function showTryOnLoading() {
    cleanupTryOnOverlay();
    tryOnResult = document.createElement('div');
    tryOnResult.id = 'vestir-tryon-result';
    tryOnResult.innerHTML = `
      <div class="vestir-tryon-backdrop"></div>
      <div class="vestir-tryon-card">
        <h3>Generating Try-On...</h3>
        <div class="vestir-tryon-spinner"></div>
        <p>AI is creating your virtual try-on image. This may take a moment.</p>
      </div>
    `;
    document.body.appendChild(tryOnResult);
  }

  function runTryOn(imageSrc) {
    if (!isActiveInstance() || !isExtensionAlive()) {
      notifyExtensionReloadNeeded();
      return;
    }
    void handleTryOnImage(imageSrc).catch((err) => {
      if (!isContextInvalidatedError(err)) {
        console.warn('[Vestir] try-on failed:', err);
      }
    });
  }

  async function handleTryOnImage(imageSrc) {
    if (!isExtensionAlive()) {
      notifyExtensionReloadNeeded();
      return false;
    }

    let identity;
    try {
      identity = await getIdentityInputs();
    } catch (err) {
      if (isContextInvalidatedError(err)) {
        notifyExtensionReloadNeeded();
      }
      return false;
    }
    if (!identity) {
      showToast('Upload your photos first in the Vestir popup!', 'error');
      return false;
    }

    showTryOnLoading();

    try {
      const result = await requestEcommerceTryOn(imageSrc, identity);
      if (result.image_url) {
        const fullUrl = buildStorageUrl(result.image_url);
        await createTryOnResultOverlay(fullUrl, result);
        await storageLocalSet({
          lastTryOnResult: {
            imageUrl: fullUrl,
            imagePath: result.image_url,
            id: result.id,
            timestamp: Date.now(),
            offline: result.offline,
            source_model: result.source_model,
            garment_extraction: result.garment_extraction,
          },
        });
        return true;
      } else {
        showToast('Try-on failed: no result image', 'error');
        cleanupTryOnOverlay();
        return false;
      }
    } catch (err) {
      console.error('[Vestir] handleTryOnImage error:', err);
      showToast(`Try-on failed: ${formatFetchError(err)}`, 'error');
      cleanupTryOnOverlay();
      return false;
    }
  }

  let tryOnBadge = null;
  let badgeHideTimer = null;

  async function loadModelCache() {
    const { vestirModelTryOnCache } = await storageLocalGet('vestirModelTryOnCache');
    modelModeCache = vestirModelTryOnCache || {};
  }

  async function saveModelCache() {
    try {
      const entries = Object.entries(modelModeCache);
      if (entries.length > MODEL_CACHE_LIMIT) {
        modelModeCache = Object.fromEntries(entries.slice(entries.length - MODEL_CACHE_LIMIT));
      }
      await storageLocalSet({ vestirModelTryOnCache: modelModeCache });
    } catch (err) {
      // Don't block try-on flow if storage quota is hit.
      console.warn('[Vestir] Could not persist try-on cache:', err);
    }
  }

  async function getIdentityInputs() {
    const { userPhotos, userAvatar } = await storageLocalGet(['userPhotos', 'userAvatar']);
    const hasPhotos = userPhotos && Object.values(userPhotos).some(Boolean);
    if (!hasPhotos && !userAvatar) return null;
    return { userPhotos: userPhotos || {}, userAvatar };
  }

  async function appendIdentityToTryOnFormData(formData, identity) {
    const slots = ['front', 'side', 'back'];
    const slotBlobs = [];
    let primaryBlob = null;
    let primaryName = 'user.jpg';

    for (const slot of slots) {
      const slotData = identity.userPhotos?.[slot];
      if (!slotData) continue;
      const blob = await (await fetch(slotData)).blob();
      slotBlobs.push({ slot, blob });
    }

    if (slotBlobs.length > 0) {
      primaryBlob = slotBlobs[0].blob;
      primaryName = `${slotBlobs[0].slot}.jpg`;
      formData.append('user_photo', primaryBlob, primaryName);
      slotBlobs.forEach(({ slot, blob }) => {
        formData.append('user_photos', blob, `${slot}.jpg`);
      });
      return;
    }

    if (identity.userAvatar) {
      primaryBlob = await (await fetch(identity.userAvatar)).blob();
      formData.append('user_photo', primaryBlob, 'avatar.jpg');
      return;
    }

    throw new Error('No identity photos available');
  }

  function identityCacheKey(identity) {
    const parts = [];
    if (identity.userAvatar) parts.push(`avatar:${shortHash(identity.userAvatar)}`);
    ['front', 'side', 'back'].forEach((slot) => {
      const data = identity.userPhotos?.[slot];
      if (data) parts.push(`${slot}:${shortHash(data)}`);
    });
    return parts.join('|') || 'identity:none';
  }

  async function buildTryOnImageUrl(productSrc, identity) {
    const result = await requestEcommerceTryOn(productSrc, identity);
    if (!result.image_url) throw new Error('No image returned');
    return buildStorageUrl(result.image_url);
  }

  function markAsModeledImage(img) {
    img.classList.add('vestir-model-generated');
    if (!img.dataset.vestirModelBadge) {
      const wrap = img.parentElement;
      if (wrap) {
        if (getComputedStyle(wrap).position === 'static') {
          wrap.style.position = 'relative';
        }
        const badge = document.createElement('span');
        badge.className = 'vestir-model-badge';
        badge.textContent = 'You';
        wrap.appendChild(badge);
        img.dataset.vestirModelBadge = '1';
      }
    }
  }

  async function swapImageWithTryOn(img, identity) {
    if (!isLikelyProductImage(img)) return false;
    if (img.dataset.vestirModelStatus === 'done') return false;
    const source = normalizeImageSource(img);
    if (!source) return false;
    if (!img.dataset.vestirOriginalSrc) {
      img.dataset.vestirOriginalSrc = source;
    }

    img.dataset.vestirModelStatus = 'running';
    img.classList.add('vestir-model-loading');
    try {
      const cacheKey = `${source}|${identityCacheKey(identity)}`;
      const cached = modelModeCache[cacheKey];
      const modeledUrl = cached || await buildTryOnImageUrl(source, identity);
      if (!cached) {
        modelModeCache[cacheKey] = modeledUrl;
        await saveModelCache();
      }
      const displayUrl = await fetchImageBlobUrl(null, modeledUrl);
      img.src = displayUrl;
      img.dataset.vestirDisplayUrl = displayUrl;
      img.dataset.vestirModelStatus = 'done';
      markAsModeledImage(img);
      return true;
    } catch (err) {
      img.dataset.vestirModelStatus = 'failed';
      return false;
    } finally {
      img.classList.remove('vestir-model-loading');
    }
  }

  async function runModelModeOnPage() {
    if (modelModeBusy) return;
    modelModeBusy = true;
    try {
      const identity = await getIdentityInputs();
      if (!identity) {
        maybeToast('Upload your photos in the Vestir popup first.', 'error', 2500);
        return;
      }
      const images = findProductImages(MODEL_SCAN_LIMIT);
      if (images.length === 0) {
        maybeToast('No product images found on this page.', 'error');
        return;
      }
      let modeledCount = 0;
      for (let i = 0; i < images.length; i += 1) {
        const ok = await swapImageWithTryOn(images[i].img, identity);
        if (ok) modeledCount += 1;
        if (i < images.length - 1) {
          await new Promise((r) => setTimeout(r, MODEL_SWAP_DELAY_MS));
        }
      }
      if (modeledCount > 0) {
        maybeToast(`Model mode applied to ${modeledCount} image${modeledCount > 1 ? 's' : ''}.`, 'success', 1500);
      }
    } finally {
      modelModeBusy = false;
    }
  }

  async function enableModelMode() {
    const identity = await getIdentityInputs();
    if (!identity) {
      showToast('Upload at least one selfie in the Vestir popup first.', 'error');
      return false;
    }
    modelModeEnabled = true;
    modelModeRanForUrl = '';
    await storageLocalSet({ [MODEL_MODE_KEY]: true });
    showToast('Model mode is ON for this page. Generating try-ons...', 'info');
    maybeRunModelModeOnce();
    return true;
  }

  function addTryOnHoverBehavior() {
    document.querySelectorAll('img').forEach(img => {
      if (img.dataset.vestirHooked) return;
      if (!isLikelyProductImage(img)) return;
      img.dataset.vestirHooked = 'true';
      img.style.cursor = 'pointer';
    });
  }

  document.addEventListener('mouseover', (e) => {
    const img = e.target.closest('img');
    if (!img || !img.dataset.vestirHooked) {
      if (tryOnBadge) { clearTimeout(badgeHideTimer); badgeHideTimer = setTimeout(hideTryOnBadge, 200); }
      return;
    }
    clearTimeout(badgeHideTimer);
    const r = img.getBoundingClientRect();
    const src = normalizeImageSource(img);
    if (!tryOnBadge) {
      tryOnBadge = document.createElement('div');
      tryOnBadge.id = 'vestir-tryon-badge';
      tryOnBadge.textContent = '👕 Try On';
      tryOnBadge.style.cssText = `
        position: fixed; z-index: 2147483647; cursor: pointer;
        background: rgba(34, 197, 94, 0.9); color: #000; border: none;
        border-radius: 8px; padding: 4px 10px; font-size: 12px; font-weight: 600;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        pointer-events: auto; box-shadow: 0 2px 8px rgba(0,0,0,0.3);
      `;
      tryOnBadge.addEventListener('click', (e) => {
        e.stopPropagation();
        e.preventDefault();
        hideTryOnBadge();
        const selectedSrc = tryOnBadge?.dataset?.src || src;
        runTryOn(selectedSrc);
      });
      tryOnBadge.addEventListener('mouseenter', () => clearTimeout(badgeHideTimer));
      tryOnBadge.addEventListener('mouseleave', () => { badgeHideTimer = setTimeout(hideTryOnBadge, 200); });
      document.body.appendChild(tryOnBadge);
    }
    tryOnBadge.style.top = `${r.top + 8}px`;
    tryOnBadge.style.left = `${r.left + 8}px`;
    tryOnBadge.dataset.src = src;
  });

  function hideTryOnBadge() {
    if (tryOnBadge) { tryOnBadge.remove(); tryOnBadge = null; }
  }

  function maybeRunModelModeOnce() {
    if (!modelModeEnabled || !isExtensionAlive() || modelModeBusy) return;
    const pageKey = location.href;
    if (modelModeRanForUrl === pageKey) return;
    modelModeRanForUrl = pageKey;
    void runModelModeOnPage().catch((err) => {
      if (!isContextInvalidatedError(err)) {
        console.warn('[Vestir] model mode failed:', err);
      }
    });
  }

  function detectAndShowButton() {
    if (!isActiveInstance() || !isExtensionAlive()) return;
    const images = findProductImages();
    if (images.length >= 1) {
      createFloatButton();
      productImages = images;
    } else if (floatBtn) {
      floatBtn.remove();
      floatBtn = null;
    }
    addTryOnHoverBehavior();
    maybeRunModelModeOnce();
  }

  try {
    chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
      if (!isActiveInstance() || !isExtensionAlive()) return;

      switch (message.type) {
        case 'VESTIR_TRYON_PAGE':
          (async () => {
            const images = findProductImages();
            if (images.length === 0) {
              showToast('No product images found on this page', 'error');
              safeSendResponse(sendResponse, { success: false, imageCount: 0, error: 'No product images found' });
              return;
            }
            showToast(`Found ${images.length} product images. Trying the best match now...`, 'info');
            try {
              const ok = await handleTryOnImage(images[0].src);
              if (ok) {
                safeSendResponse(sendResponse, { success: true, imageCount: images.length, autoStarted: true });
              } else {
                safeSendResponse(sendResponse, {
                  success: false,
                  imageCount: images.length,
                  error: 'Try-on could not complete for this image.',
                });
              }
            } catch (err) {
              safeSendResponse(sendResponse, {
                success: false,
                imageCount: images.length,
                error: err?.message || String(err),
              });
            }
          })();
          return true;
        case 'VESTIR_MODEL_MODE_PAGE':
          (async () => {
            try {
              const success = await enableModelMode();
              safeSendResponse(sendResponse, { success });
            } catch (err) {
              safeSendResponse(sendResponse, {
                success: false,
                error: isContextInvalidatedError(err)
                  ? 'Extension was updated. Refresh this page and try again.'
                  : (err?.message || String(err)),
              });
            }
          })();
          return true;
        case 'VESTIR_ADD_PAGE_PRODUCT':
          {
            const imgs = findProductImages();
            if (imgs.length > 0) {
              void (async () => {
                try {
                  const resp = await fetch(imgs[0].src);
                  const blob = await resp.blob();
                  const formData = new FormData();
                  formData.append('file', blob, 'product.jpg');
                  const apiResp = await fetch(`${BACKEND}/api/upload/gemini`, {
                    method: 'POST',
                    body: formData,
                  });
                  await apiResp.json();
                  showToast('Product added to wardrobe!', 'success');
                } catch (err) {
                  showToast(`Failed: ${err.message}`, 'error');
                }
              })();
            }
            safeSendResponse(sendResponse, { success: true });
          }
          break;
        case 'VESTIR_INGEST_COMPLETE':
          showToast('Image added to your Vestir wardrobe!', 'success');
          safeSendResponse(sendResponse, { success: true });
          break;
        case 'VESTIR_EXTENSION_RELOADED':
          reloadNoticeShown = false;
          notifyExtensionReloadNeeded();
          safeSendResponse(sendResponse, { success: true });
          break;
      }
    });
  } catch (err) {
    console.warn('[Vestir] Could not register message listener:', err);
  }

  void (async () => {
    try {
      await loadModelCache();
      const { [MODEL_MODE_KEY]: storedMode } = await storageLocalGet(MODEL_MODE_KEY);
      modelModeEnabled = Boolean(storedMode);
    } catch (err) {
      if (!isContextInvalidatedError(err)) {
        console.warn('[Vestir] init warning:', err);
      }
      modelModeEnabled = false;
    }
    setTimeout(() => {
      try {
        detectAndShowButton();
      } catch (err) {
        if (!isContextInvalidatedError(err)) {
          console.warn('[Vestir] detect warning:', err);
        }
      }
    }, 1500);
  })().catch((err) => {
    if (!isContextInvalidatedError(err)) {
      console.warn('[Vestir] init failed:', err);
    }
  });
  window.__VESTIR_DETECT_TIMER__ = setInterval(() => {
    if (!isExtensionAlive()) {
      clearInterval(window.__VESTIR_DETECT_TIMER__);
      window.__VESTIR_DETECT_TIMER__ = null;
      return;
    }
    try {
      detectAndShowButton();
    } catch (err) {
      if (!isContextInvalidatedError(err)) {
        console.warn('[Vestir] periodic detect warning:', err);
      }
    }
  }, 5000);

  const onPageNavigated = () => {
    modelModeRanForUrl = '';
    if (modelModeEnabled) {
      maybeRunModelModeOnce();
    }
  };
  window.addEventListener('popstate', onPageNavigated);
  window.addEventListener('hashchange', onPageNavigated);

  window.__VESTIR_TEARDOWN__ = () => {
    if (window.__VESTIR_DETECT_TIMER__) {
      clearInterval(window.__VESTIR_DETECT_TIMER__);
      window.__VESTIR_DETECT_TIMER__ = null;
    }
    window.removeEventListener('popstate', onPageNavigated);
    window.removeEventListener('hashchange', onPageNavigated);
    cleanupTryOnOverlay();
    hideTryOnBadge();
    if (floatBtn) {
      floatBtn.remove();
      floatBtn = null;
    }
  };

  window.addEventListener('unhandledrejection', (event) => {
    if (isContextInvalidatedError(event.reason)) {
      event.preventDefault();
      notifyExtensionReloadNeeded();
    }
  });
})();
