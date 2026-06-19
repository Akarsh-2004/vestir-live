document.addEventListener('DOMContentLoaded', async () => {
  const statusEl = document.getElementById('connectionStatus');
  const searchInput = document.getElementById('searchInput');
  const searchBtn = document.getElementById('searchBtn');
  const searchResults = document.getElementById('searchResults');
  const recentItems = document.getElementById('recentItems');
  const tryOnPageBtn = document.getElementById('tryOnPageBtn');
  const modelPageBtn = document.getElementById('modelPageBtn');
  const openSidePanelBtn = document.getElementById('openSidePanelBtn');
  const addCurrentPageBtn = document.getElementById('addCurrentPageBtn');
  modelPageBtn.addEventListener('click', async () => {
    try {
      const stored = await storageLocalGet(['userPhotos', 'userAvatar']);
      const hasPhotos = stored.userPhotos && Object.values(stored.userPhotos).some(Boolean);
      if (!hasPhotos && !stored.userAvatar) {
        showPopupError('Upload at least one photo first to become the model.');
        return;
      }
      const tab = await getActiveTab();
      chrome.tabs.sendMessage(tab.id, { type: 'VESTIR_MODEL_MODE_PAGE' });
      window.close();
    } catch (err) {
      const msg = isContextInvalidatedError(err)
        ? 'Extension was reloaded. Close and reopen popup.'
        : (err?.message || 'Could not trigger model mode.');
      showPopupError(msg);
    }
  });


  // Identity / Multi-photo profile
  const SLOTS = ['front', 'side', 'back'];
  const profileInput = document.getElementById('profileInput');
  const generateAvatarBtn = document.getElementById('generateAvatarBtn');
  const clearPhotosBtn = document.getElementById('clearPhotosBtn');
  const avatarStatus = document.getElementById('avatarStatus');
  let activeSlot = 'front';
  let userPhotos = {};

  function isContextInvalidatedError(err) {
    const msg = String(err?.message || err || '');
    return msg.includes('Extension context invalidated');
  }

  function showPopupError(message) {
    avatarStatus.className = 'avatar-status error';
    avatarStatus.textContent = `❌ ${message}`;
    avatarStatus.classList.remove('hidden');
  }

  async function storageLocalGet(keys) {
    return chrome.storage.local.get(keys);
  }

  async function storageLocalSet(value) {
    return chrome.storage.local.set(value);
  }

  async function storageLocalRemove(keys) {
    return chrome.storage.local.remove(keys);
  }

  async function runtimeSendMessage(message) {
    return chrome.runtime.sendMessage(message);
  }

  async function getActiveTab() {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id) throw new Error('No active tab found');
    return tab;
  }

  function bindImageFallbacks(container) {
    container.querySelectorAll('img').forEach((img) => {
      if (img.dataset.vestirErrBound) return;
      img.dataset.vestirErrBound = '1';
      img.addEventListener('error', () => {
        img.style.display = 'none';
      });
    });
  }

  async function fileToOptimizedDataUrl(file) {
    const bitmap = await createImageBitmap(file);
    const maxW = 720;
    const maxH = 960;
    const scale = Math.min(maxW / bitmap.width, maxH / bitmap.height, 1);
    const outW = Math.max(1, Math.round(bitmap.width * scale));
    const outH = Math.max(1, Math.round(bitmap.height * scale));

    const canvas = document.createElement('canvas');
    canvas.width = outW;
    canvas.height = outH;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(bitmap, 0, 0, outW, outH);
    bitmap.close();
    return canvas.toDataURL('image/jpeg', 0.82);
  }

  async function loadIdentity() {
    const stored = await storageLocalGet('userPhotos');
    userPhotos = stored.userPhotos || {};
    SLOTS.forEach(slot => {
      const preview = document.getElementById(`${slot}Preview`);
      if (userPhotos[slot]) {
        preview.innerHTML = `<img src="${userPhotos[slot]}" alt="${slot}" />`;
        preview.classList.add('has-image');
      } else {
        preview.innerHTML = '<span>📷</span>';
        preview.classList.remove('has-image');
      }
    });
    const hasAny = SLOTS.some(s => userPhotos[s]);
    const hasFront = Boolean(userPhotos.front);
    generateAvatarBtn.disabled = !hasAny;
    clearPhotosBtn.classList.toggle('hidden', !hasAny);
    const { userAvatar } = await storageLocalGet('userAvatar');
    if (userAvatar) {
      avatarStatus.innerHTML = `<div class="avatar-status success">✅ Reference ready<img src="${userAvatar}" /></div>`;
      avatarStatus.classList.remove('hidden');
    } else if (hasFront) {
      avatarStatus.className = 'avatar-status success';
      avatarStatus.textContent = '✅ Front photo saved — you can try on now (studio avatar is optional).';
      avatarStatus.classList.remove('hidden');
    } else {
      avatarStatus.classList.add('hidden');
    }
  }

  function apiErrorMessage(result, fallback) {
    const d = result?.detail;
    if (typeof d === 'string') return d;
    if (Array.isArray(d)) return d.map((x) => x.msg || JSON.stringify(x)).join('; ');
    return fallback;
  }

  document.querySelectorAll('.photo-upload-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      activeSlot = btn.dataset.slot;
      profileInput.click();
    });
  });

  profileInput.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      const optimized = await fileToOptimizedDataUrl(file);
      userPhotos[activeSlot] = optimized;
      await storageLocalSet({ userPhotos });
      await loadIdentity();
    } catch (err) {
      avatarStatus.className = 'avatar-status error';
      avatarStatus.textContent = `❌ Upload failed: ${err.message || err}`;
      avatarStatus.classList.remove('hidden');
    } finally {
      // Allow selecting the same file again.
      profileInput.value = '';
    }
  });

  clearPhotosBtn.addEventListener('click', async () => {
    await storageLocalRemove(['userPhotos', 'userAvatar']);
    userPhotos = {};
    avatarStatus.classList.add('hidden');
    await loadIdentity();
  });

  generateAvatarBtn.addEventListener('click', async () => {
    generateAvatarBtn.disabled = true;
    generateAvatarBtn.textContent = 'Generating...';
    avatarStatus.className = 'avatar-status';
    avatarStatus.textContent = 'Creating your AI avatar...';
    avatarStatus.classList.remove('hidden');

    try {
      // Upload all photos to backend for avatar generation
      const formData = new FormData();
      let count = 0;
      for (const slot of SLOTS) {
        if (userPhotos[slot]) {
          const blob = await (await fetch(userPhotos[slot])).blob();
          formData.append('photos', blob, `${slot}.jpg`);
          count++;
        }
      }
      if (count === 0) throw new Error('No photos to upload');

      const resp = await fetch('http://127.0.0.1:8011/api/tryon/avatar', {
        method: 'POST',
        body: formData,
      });
      const result = await resp.json();
      if (!resp.ok) throw new Error(apiErrorMessage(result, 'Avatar generation failed'));

      const avatarUrl = `http://127.0.0.1:8011/data/storage/${result.image_url}`;
      await storageLocalSet({ userAvatar: avatarUrl });
      if (result.synthesized) {
        avatarStatus.className = 'avatar-status success';
        avatarStatus.innerHTML = `✅ AI studio avatar ready<img src="${avatarUrl}" />`;
      } else {
        avatarStatus.className = 'avatar-status success';
        avatarStatus.innerHTML = `⚠️ ${result.gemini_note || 'Using prepared front photo (Gemini quota full).'}<img src="${avatarUrl}" />`;
      }
    } catch (err) {
      avatarStatus.className = 'avatar-status error';
      avatarStatus.textContent = `❌ ${err.message}`;
    } finally {
      generateAvatarBtn.disabled = false;
      generateAvatarBtn.textContent = '✨ Studio Avatar (optional)';
    }
  });

  async function checkConnection() {
    try {
      const resp = await runtimeSendMessage({ type: 'VESTIR_API_CALL', path: '/health' });
      if (resp.success) {
        statusEl.textContent = 'Connected';
        statusEl.className = 'status-badge connected';
      } else {
        statusEl.textContent = 'Disconnected';
        statusEl.className = 'status-badge disconnected';
      }
    } catch {
      statusEl.textContent = 'Disconnected';
      statusEl.className = 'status-badge disconnected';
    }
  }

  async function sendTabMessage(tabId, message) {
    return new Promise((resolve, reject) => {
      chrome.tabs.sendMessage(tabId, message, (response) => {
        const err = chrome.runtime.lastError;
        if (err) {
          reject(new Error(err.message || 'Could not reach page script'));
          return;
        }
        resolve(response || {});
      });
    });
  }

  async function ensureContentScript(tabId) {
    try {
      await chrome.scripting.insertCSS({
        target: { tabId },
        files: ['content/content.css'],
      });
    } catch {
      // CSS may already be present or host may block it; JS injection can still succeed.
    }
    await chrome.scripting.executeScript({
      target: { tabId },
      files: ['content/content.js'],
    });
  }

  async function sendToActiveTab(message) {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id) {
      throw new Error('No active tab found');
    }
    try {
      return await sendTabMessage(tab.id, message);
    } catch (err) {
      const msg = err?.message || '';
      if (!msg.includes('Receiving end does not exist')) {
        throw err;
      }
      await ensureContentScript(tab.id);
      return sendTabMessage(tab.id, message);
    }
  }

  function showRecent(items) {
    if (!items || items.length === 0) {
      recentItems.textContent = 'No items yet. Browse products and right-click images to add.';
      return;
    }
    const html = items.slice(0, 3).map(item => {
      const name = `${item.brand || ''} ${item.subtype || item.garment_type || 'item'}`.trim();
      return `<div class="search-result-item">
        <img src="http://127.0.0.1:8011/data/storage/${item.image_path || ''}" alt="${name}" />
        <div class="item-info">
          <div class="item-name">${name}</div>
          <div class="item-score">${item.style || ''}</div>
        </div>
      </div>`;
    }).join('');
    recentItems.innerHTML = html;
    bindImageFallbacks(recentItems);
  }

  async function loadRecent() {
    const resp = await runtimeSendMessage({
      type: 'VESTIR_API_CALL',
      path: '/api/wardrobe?limit=5&sort=newest',
    });
    if (resp.success && resp.data?.items) {
      showRecent(resp.data.items);
      storageLocalSet({ lastWardrobeItems: resp.data.items.slice(0, 3) });
    } else {
      const cached = await storageLocalGet('lastWardrobeItems');
      showRecent(cached.lastWardrobeItems);
    }
  }

  searchBtn.addEventListener('click', async () => {
    const query = searchInput.value.trim();
    if (!query) return;
    searchResults.innerHTML = '<div class="loading">Searching</div>';
    const resp = await runtimeSendMessage({
      type: 'VESTIR_SEARCH',
      query,
      top_k: 6,
    });
    if (resp.success && resp.data?.results) {
      const items = resp.data.results;
      if (items.length === 0) {
        searchResults.innerHTML = '<div style="padding: 8px; color: #888;">No results found</div>';
        return;
      }
      searchResults.innerHTML = items.map(r => {
        const item = r.item;
        const name = `${item.brand || ''} ${item.subtype || item.garment_type || 'item'}`.trim();
        return `<div class="search-result-item">
          <img src="http://127.0.0.1:8011/data/storage/${item.image_path || ''}" alt="${name}" />
          <div class="item-info">
            <div class="item-name">${name}</div>
            <div class="item-score">Match: ${(r.score * 100).toFixed(0)}%</div>
          </div>
        </div>`;
      }).join('');
      bindImageFallbacks(searchResults);
    } else {
      searchResults.innerHTML = '<div style="padding: 8px; color: #f87171;">Search failed</div>';
    }
  });

  searchInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') searchBtn.click();
  });

  tryOnPageBtn.addEventListener('click', async () => {
    try {
      const resp = await sendToActiveTab({ type: 'VESTIR_TRYON_PAGE' });
      if (resp?.success) {
        window.close();
        return;
      }
      avatarStatus.className = 'avatar-status error';
      avatarStatus.textContent = `❌ ${resp?.error || 'Try-on could not start on this page.'}`;
      avatarStatus.classList.remove('hidden');
    } catch (err) {
      avatarStatus.className = 'avatar-status error';
      avatarStatus.textContent =
        `❌ ${err?.message || 'Try-on failed to start. Reload the page and try again.'}`;
      avatarStatus.classList.remove('hidden');
    }
  });

  openSidePanelBtn.addEventListener('click', async () => {
    try {
      const tab = await getActiveTab();
      await runtimeSendMessage({
        type: 'VESTIR_OPEN_SIDEPANEL',
        windowId: tab.windowId,
      });
      window.close();
    } catch (err) {
      const msg = isContextInvalidatedError(err)
        ? 'Extension was reloaded. Close and reopen popup.'
        : (err?.message || 'Could not open side panel.');
      showPopupError(msg);
    }
  });

  addCurrentPageBtn.addEventListener('click', async () => {
    try {
      const tab = await getActiveTab();
      chrome.tabs.sendMessage(tab.id, { type: 'VESTIR_ADD_PAGE_PRODUCT' });
      window.close();
    } catch (err) {
      const msg = isContextInvalidatedError(err)
        ? 'Extension was reloaded. Close and reopen popup.'
        : (err?.message || 'Could not add product from this page.');
      showPopupError(msg);
    }
  });

  const tryonResultSection = document.getElementById('tryonResultSection');
  const tryonResultImg = document.getElementById('tryonResultImg');
  const clearTryonBtn = document.getElementById('clearTryonBtn');

  async function loadTryOnResult() {
    const { lastTryOnResult } = await storageLocalGet('lastTryOnResult');
    if (lastTryOnResult && lastTryOnResult.imageUrl) {
      tryonResultImg.src = lastTryOnResult.imageUrl;
      tryonResultSection.classList.remove('hidden');
    } else {
      tryonResultSection.classList.add('hidden');
    }
  }

  clearTryonBtn.addEventListener('click', async () => {
    await storageLocalRemove('lastTryOnResult');
    tryonResultSection.classList.add('hidden');
  });

  try {
    await loadIdentity();
    await checkConnection();
    await loadRecent();
    await loadTryOnResult();
  } catch (err) {
    const msg = isContextInvalidatedError(err)
      ? 'Extension was reloaded. Close and reopen popup.'
      : (err?.message || 'Popup initialization failed.');
    showPopupError(msg);
  }
});
