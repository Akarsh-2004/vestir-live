const DEFAULT_BACKEND = 'http://127.0.0.1:8011';
let backendUrl = DEFAULT_BACKEND;

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  let binary = '';
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

function buildStorageHttpUrl(backend, imagePath) {
  const rel = String(imagePath || '').replace(/^\/+/, '');
  if (!rel) return '';
  if (rel.startsWith('data/storage/')) {
    return `${backend}/${rel}`;
  }
  return `${backend}/data/storage/${rel}`;
}

async function attachImagePreview(backend, data) {
  if (!data?.image_url) return data;
  const imageUrl = buildStorageHttpUrl(backend, data.image_url);
  try {
    const imgResp = await fetch(imageUrl);
    if (!imgResp.ok) {
      return { ...data, previewUrl: imageUrl, preview_fetch_error: `HTTP ${imgResp.status}` };
    }
    const blob = await imgResp.blob();
    if (!blob.size) {
      return { ...data, previewUrl: imageUrl, preview_fetch_error: 'Empty image file' };
    }
    return {
      ...data,
      previewUrl: imageUrl,
      imageBase64: arrayBufferToBase64(await blob.arrayBuffer()),
      imageMime: blob.type || 'image/png',
    };
  } catch (err) {
    return { ...data, previewUrl: imageUrl, preview_fetch_error: err.message };
  }
}

async function getBackendUrl() {
  const { vestirBackend } = await chrome.storage.sync.get('vestirBackend');
  backendUrl = vestirBackend || DEFAULT_BACKEND;
  return backendUrl;
}

async function callBackend(path, options = {}) {
  const url = await getBackendUrl();
  const fullUrl = `${url}${path}`;
  const { method = 'GET', body, headers = {} } = options;
  const fetchOpts = {
    method,
    headers: { 'Content-Type': 'application/json', ...headers },
  };
  if (body) fetchOpts.body = typeof body === 'string' ? body : JSON.stringify(body);
  const resp = await fetch(fullUrl, fetchOpts);
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`Vestir API error ${resp.status}: ${text.slice(0, 200)}`);
  }
  return resp.json();
}

async function reactivateOpenTabs(reason) {
  try {
    const tabs = await chrome.tabs.query({});
    await Promise.all(tabs.map(async (tab) => {
      if (!tab.id || !tab.url) return;
      if (tab.url.startsWith('chrome://') || tab.url.startsWith('chrome-extension://')) return;
      try {
        try {
          await chrome.scripting.insertCSS({
            target: { tabId: tab.id },
            files: ['content/content.css'],
          });
        } catch {
          // CSS may already be present.
        }
        await chrome.scripting.executeScript({
          target: { tabId: tab.id },
          files: ['content/content.js'],
        });
        await chrome.tabs.sendMessage(tab.id, { type: 'VESTIR_EXTENSION_RELOADED', reason });
      } catch {
        // Tab may block injection (restricted pages, PDF viewer, etc.).
      }
    }));
  } catch (err) {
    console.warn('[Vestir] Could not reactivate open tabs after extension reload:', err);
  }
}

chrome.runtime.onInstalled.addListener(async () => {
  await chrome.storage.sync.set({ vestirBackend: DEFAULT_BACKEND });
  try {
    await chrome.contextMenus.create({
      id: 'vestir-add-to-wardrobe',
      title: 'Add image to Vestir Wardrobe',
      contexts: ['image'],
    });
  } catch {
    // Menu may already exist on update.
  }
  await reactivateOpenTabs('installed');
  console.log('[Vestir] Extension installed. Backend:', DEFAULT_BACKEND);
});

chrome.runtime.onStartup.addListener(() => {
  reactivateOpenTabs('startup');
});

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId === 'vestir-add-to-wardrobe' && info.srcUrl) {
    try {
      const resp = await fetch(info.srcUrl);
      const blob = await resp.blob();
      const formData = new FormData();
      formData.append('file', blob, 'product.jpg');
      const url = await getBackendUrl();
      const apiResp = await fetch(`${url}/api/upload/gemini`, {
        method: 'POST',
        body: formData,
      });
      const result = await apiResp.json();
      await chrome.storage.local.set({ lastIngestResult: result });
      console.log('[Vestir] Added to wardrobe:', result);
      if (tab?.id) {
        chrome.tabs.sendMessage(tab.id, {
          type: 'VESTIR_INGEST_COMPLETE',
          result,
        });
      }
    } catch (err) {
      console.error('[Vestir] Failed to add image:', err);
    }
  }
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  switch (message.type) {
    case 'VESTIR_PING':
      sendResponse({ success: true });
      break;
    case 'VESTIR_STORAGE_GET':
      chrome.storage.local.get(message.keys)
        .then((data) => sendResponse({ success: true, data }))
        .catch((err) => sendResponse({ success: false, error: err.message }));
      return true;
    case 'VESTIR_STORAGE_SET':
      chrome.storage.local.set(message.value)
        .then(() => sendResponse({ success: true }))
        .catch((err) => sendResponse({ success: false, error: err.message }));
      return true;
    case 'VESTIR_GET_BACKEND':
      sendResponse({ backendUrl });
      break;
    case 'VESTIR_API_CALL':
      callBackend(message.path, message.options)
        .then(data => sendResponse({ success: true, data }))
        .catch(err => sendResponse({ success: false, error: err.message }));
      return true;
    case 'VESTIR_SEARCH':
      callBackend('/api/matching/search/text', {
        method: 'POST',
        body: { query: message.query, top_k: message.top_k || 8 },
      })
        .then(data => sendResponse({ success: true, data }))
        .catch(err => sendResponse({ success: false, error: err.message }));
      return true;
    case 'VESTIR_TRYON':
      (async () => {
        try {
          const url = await getBackendUrl();
          const formData = new FormData();
          formData.append('user_photo', message.userBlob, 'user.jpg');
          formData.append('garment_id', message.garmentId);
          const resp = await fetch(`${url}/api/tryon/composite`, {
            method: 'POST',
            body: formData,
          });
          const data = await resp.json();
          sendResponse({ success: true, data });
        } catch (err) {
          sendResponse({ success: false, error: err.message });
        }
      })();
      return true;
    case 'VESTIR_FETCH_BYTES':
      (async () => {
        try {
          const resp = await fetch(message.url);
          if (!resp.ok) {
            sendResponse({ success: false, error: `HTTP ${resp.status}` });
            return;
          }
          const blob = await resp.blob();
          if (!blob.size) {
            sendResponse({ success: false, error: 'Empty response' });
            return;
          }
          sendResponse({
            success: true,
            imageBase64: arrayBufferToBase64(await blob.arrayBuffer()),
            mime: blob.type || 'application/octet-stream',
          });
        } catch (err) {
          sendResponse({ success: false, error: err.message });
        }
      })();
      return true;
    case 'VESTIR_TRYON_ECOMMERCE':
      (async () => {
        try {
          const backend = await getBackendUrl();

          const fetchHeaders = { Accept: 'image/*,*/*' };
          if (message.pageUrl) {
            fetchHeaders.Referer = message.pageUrl;
          }

          let productBlob = null;
          if (message.productImageUrl) {
            try {
              const productResp = await fetch(message.productImageUrl, { headers: fetchHeaders });
              if (productResp.ok) {
                const candidate = await productResp.blob();
                if (candidate.size >= 2048) {
                  productBlob = candidate;
                }
              }
            } catch {
              // Fall through to canvas buffer.
            }
          }
          if ((!productBlob || productBlob.size < 2048) && message.productBuffer) {
            const buffer = message.productBuffer;
            const bytes = buffer instanceof ArrayBuffer ? buffer : buffer?.buffer || buffer;
            productBlob = new Blob([bytes], {
              type: message.productMime || 'image/jpeg',
            });
          }
          if (!productBlob || productBlob.size < 1024) {
            sendResponse({
              success: false,
              error: 'Product image was empty or too small. Click the main product photo, then try again.',
            });
            return;
          }
          const slots = ['front', 'side', 'back'];
          let userBlob = null;
          for (const slot of slots) {
            const dataUrl = message.userPhotos?.[slot];
            if (!dataUrl) continue;
            const slotResp = await fetch(dataUrl);
            userBlob = await slotResp.blob();
            break;
          }
          if (!userBlob && message.userAvatar) {
            const avatarResp = await fetch(message.userAvatar);
            userBlob = await avatarResp.blob();
          }
          if (!userBlob) {
            sendResponse({ success: false, error: 'No user photos available' });
            return;
          }

          const parseApiError = (data, statusText, status) => {
            const detail = data?.detail;
            if (typeof detail === 'string') return detail;
            if (Array.isArray(detail)) {
              return detail.map((d) => d.msg || JSON.stringify(d)).join('; ');
            }
            return statusText || `HTTP ${status}`;
          };

          // Primary: identity-swap keeps the store photo background/pose/garment.
          const swapForm = new FormData();
          swapForm.append('model_image', productBlob, 'product.jpg');
          swapForm.append('user_photo', userBlob, 'user.jpg');
          const swapResp = await fetch(`${backend}/api/tryon/identity-swap`, {
            method: 'POST',
            body: swapForm,
          });
          const swapData = await swapResp.json().catch(() => ({}));
          if (swapResp.ok) {
            const previewData = await attachImagePreview(backend, { ...swapData, tryon_mode: 'identity-swap' });
            sendResponse({ success: true, data: previewData });
            return;
          }

          // Fallback: garment extract + composite onto user selfie.
          const ecomForm = new FormData();
          ecomForm.append('product_image', productBlob, 'product.jpg');
          ecomForm.append('user_photo', userBlob, 'user.jpg');
          const apiResp = await fetch(`${backend}/api/tryon/ecommerce`, {
            method: 'POST',
            body: ecomForm,
          });
          const data = await apiResp.json().catch(() => ({}));
          if (!apiResp.ok) {
            const swapErr = parseApiError(swapData, swapResp.statusText, swapResp.status);
            const ecomErr = parseApiError(data, apiResp.statusText, apiResp.status);
            sendResponse({
              success: false,
              error: `Identity swap failed: ${swapErr}. Fallback failed: ${ecomErr}`,
              status: apiResp.status,
            });
            return;
          }
          const previewData = await attachImagePreview(backend, { ...data, tryon_mode: 'ecommerce-fallback' });
          sendResponse({ success: true, data: previewData });
        } catch (err) {
          sendResponse({ success: false, error: err.message });
        }
      })();
      return true;
    case 'VESTIR_SET_BACKEND':
      chrome.storage.sync.set({ vestirBackend: message.url });
      backendUrl = message.url;
      sendResponse({ success: true });
      break;
    case 'VESTIR_OPEN_SIDEPANEL':
      chrome.sidePanel.open({ windowId: message.windowId });
      sendResponse({ success: true });
      break;
  }
});
