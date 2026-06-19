const BACKEND = 'http://127.0.0.1:8011';
let userPhotoBlob = null;
let selectedGarmentId = null;
let lockedItemId = null;
let wardrobeItems = [];

async function api(path, options = {}) {
  const resp = await fetch(`${BACKEND}${path}`, options);
  if (!resp.ok) throw new Error(`API error ${resp.status}: ${await resp.text()}`);
  return resp.json();
}

async function checkConnection() {
  try {
    await api('/health');
    document.getElementById('connectionStatus').className = 'status-dot connected';
  } catch {
    document.getElementById('connectionStatus').className = 'status-dot disconnected';
  }
}

// Tab switching
document.querySelectorAll('.tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    tab.classList.add('active');
    document.querySelectorAll('.tab-content').forEach(tc => tc.classList.remove('active'));
    document.getElementById(`${tab.dataset.tab}Tab`).classList.add('active');
  });
});

// Photo upload
const dropzone = document.getElementById('photoDropzone');
const photoInput = document.getElementById('photoInput');
const photoPreview = document.getElementById('photoPreview');
const userPhotoImg = document.getElementById('userPhotoImg');

dropzone.addEventListener('click', () => photoInput.click());
dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.style.borderColor = '#22c55e'; });
dropzone.addEventListener('dragleave', () => { dropzone.style.borderColor = '#333'; });
dropzone.addEventListener('drop', e => {
  e.preventDefault(); dropzone.style.borderColor = '#333';
  const file = e.dataTransfer.files[0];
  if (file) handlePhoto(file);
});
photoInput.addEventListener('change', e => {
  if (e.target.files[0]) handlePhoto(e.target.files[0]);
});

function handlePhoto(file) {
  userPhotoBlob = file;
  const reader = new FileReader();
  reader.onload = e => {
    userPhotoImg.src = e.target.result;
    dropzone.classList.add('hidden');
    photoPreview.classList.remove('hidden');
    checkTryonReady();
  };
  reader.readAsDataURL(file);
}

document.getElementById('changePhotoBtn').addEventListener('click', () => {
  userPhotoBlob = null;
  dropzone.classList.remove('hidden');
  photoPreview.classList.add('hidden');
  checkTryonReady();
});

// Garment search and filter
const garmentSearch = document.getElementById('garmentSearch');
const garmentSearchBtn = document.getElementById('garmentSearchBtn');
const garmentList = document.getElementById('garmentList');
let currentFilter = 'all';

async function loadGarments(query = '') {
  try {
    let items;
    if (query) {
      const resp = await api('/api/matching/search/text', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, top_k: 20 }),
      });
      items = (resp.results || []).map(r => r.item);
    } else {
      const resp = await api('/api/wardrobe');
      items = resp.items || [];
    }
    wardrobeItems = items;
    renderGarments(items);
  } catch (err) {
    garmentList.innerHTML = `<div style="color:#f87171;padding:8px;">Failed to load: ${err.message}</div>`;
  }
}

function renderGarments(items) {
  const filtered = currentFilter === 'all' ? items : items.filter(i =>
    (i.garment_type || '').toLowerCase() === currentFilter
  );
  if (filtered.length === 0) {
    garmentList.innerHTML = '<div style="color:#888;padding:8px;">No items found</div>';
    return;
  }
  garmentList.innerHTML = filtered.map(item => {
    const name = `${item.brand || ''} ${item.subtype || item.garment_type || 'item'}`.trim();
    const imgUrl = item.image_path ? `${BACKEND}/data/storage/${item.image_path}` : '';
    return `<div class="garment-card ${selectedGarmentId === item.id ? 'selected' : ''}" data-id="${item.id}">
      <img src="${imgUrl}" alt="${name}" onerror="this.style.display='none'" />
      <div class="name">${name}</div>
    </div>`;
  }).join('');

  document.querySelectorAll('.garment-card').forEach(card => {
    card.addEventListener('click', () => {
      selectedGarmentId = card.dataset.id;
      document.querySelectorAll('.garment-card').forEach(c => c.classList.remove('selected'));
      card.classList.add('selected');
      checkTryonReady();
    });
  });
}

garmentSearchBtn.addEventListener('click', () => loadGarments(garmentSearch.value.trim()));
garmentSearch.addEventListener('keydown', e => { if (e.key === 'Enter') garmentSearchBtn.click(); });

document.querySelectorAll('.filter-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentFilter = btn.dataset.cat;
    renderGarments(wardrobeItems);
  });
});

// Try-on
const tryonBtn = document.getElementById('tryonBtn');
const tryonResult = document.getElementById('tryonResult');
const tryonResultImg = document.getElementById('tryonResultImg');

function checkTryonReady() {
  tryonBtn.disabled = !(userPhotoBlob && selectedGarmentId);
}

tryonBtn.addEventListener('click', async () => {
  if (!userPhotoBlob || !selectedGarmentId) return;
  tryonBtn.disabled = true;
  tryonBtn.textContent = 'Generating...';
  try {
    const formData = new FormData();
    formData.append('user_photo', userPhotoBlob, 'user.jpg');
    formData.append('garment_id', selectedGarmentId);
    const resp = await fetch(`${BACKEND}/api/tryon/composite`, {
      method: 'POST',
      body: formData,
    });
    const result = await resp.json();
    if (result.image_url) {
      tryonResultImg.src = `${BACKEND}/data/storage/${result.image_url}`;
      tryonResult.classList.remove('hidden');
    }
  } catch (err) {
    alert(`Try-on failed: ${err.message}`);
  } finally {
    tryonBtn.disabled = false;
    tryonBtn.textContent = 'Try On';
  }
});

// Wardrobe tab
const wardrobeSearch = document.getElementById('wardrobeSearch');
const wardrobeSearchBtn = document.getElementById('wardrobeSearchBtn');
const wardrobeGrid = document.getElementById('wardrobeGrid');

async function loadWardrobe(query = '') {
  try {
    let items;
    if (query) {
      const resp = await api('/api/matching/search/text', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, top_k: 20 }),
      });
      items = (resp.results || []).map(r => r.item);
    } else {
      const resp = await api('/api/wardrobe');
      items = resp.items || [];
    }
    if (items.length === 0) {
      wardrobeGrid.innerHTML = '<div style="color:#888;padding:8px;">Wardrobe is empty</div>';
      return;
    }
    wardrobeGrid.innerHTML = items.map(item => {
      const name = `${item.brand || ''} ${item.subtype || item.garment_type || 'item'}`.trim();
      const imgUrl = item.image_path ? `${BACKEND}/data/storage/${item.image_path}` : '';
      return `<div class="garment-card">
        <img src="${imgUrl}" alt="${name}" onerror="this.style.display='none'" />
        <div class="name">${name}</div>
      </div>`;
    }).join('');
  } catch (err) {
    wardrobeGrid.innerHTML = `<div style="color:#f87171;padding:8px;">${err.message}</div>`;
  }
}

wardrobeSearchBtn.addEventListener('click', () => loadWardrobe(wardrobeSearch.value.trim()));
wardrobeSearch.addEventListener('keydown', e => { if (e.key === 'Enter') wardrobeSearchBtn.click(); });

// Finish My Fit tab
const finishSearch = document.getElementById('finishSearch');
const finishSearchBtn = document.getElementById('finishSearchBtn');
const finishLockList = document.getElementById('finishLockList');
const finishSuggestions = document.getElementById('finishSuggestions');

async function loadFinishItems(query = '') {
  try {
    let items;
    if (query) {
      const resp = await api('/api/matching/search/text', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, top_k: 10 }),
      });
      items = (resp.results || []).map(r => r.item);
    } else {
      const resp = await api('/api/wardrobe');
      items = resp.items || [];
    }
    finishLockList.innerHTML = items.map(item => {
      const name = `${item.brand || ''} ${item.subtype || item.garment_type || 'item'}`.trim();
      const imgUrl = item.image_path ? `${BACKEND}/data/storage/${item.image_path}` : '';
      return `<div class="garment-card ${lockedItemId === item.id ? 'selected' : ''}" data-id="${item.id}">
        <img src="${imgUrl}" alt="${name}" onerror="this.style.display='none'" />
        <div class="name">${name} 🔒</div>
      </div>`;
    }).join('');
    document.querySelectorAll('#finishLockList .garment-card').forEach(card => {
      card.addEventListener('click', async () => {
        lockedItemId = card.dataset.id;
        document.querySelectorAll('#finishLockList .garment-card').forEach(c => c.classList.remove('selected'));
        card.classList.add('selected');
        await loadFinishSuggestions(lockedItemId);
      });
    });
  } catch (err) {
    finishLockList.innerHTML = `<div style="color:#f87171;padding:8px;">${err.message}</div>`;
  }
}

async function loadFinishSuggestions(itemId) {
  try {
    const result = await api(`/api/matching/finish-fit/${itemId}`);
    const suggestions = result.suggestions || {};
    const styleName = result.style_name || 'Outfit';
    const explanation = result.explanation || '';
    let html = `<h3>${styleName}</h3>`;
    if (explanation) html += `<p style="font-size:12px;color:#888;margin-bottom:8px;">${explanation}</p>`;
    for (const [cat, items] of Object.entries(suggestions)) {
      if (items.length === 0) continue;
      html += `<div class="suggestion-section"><h3>${cat}</h3><div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">`;
      items.forEach(s => {
        const item = s.item;
        const name = `${item.brand || ''} ${item.subtype || item.garment_type || ''}`.trim();
        const imgUrl = item.image_path ? `${BACKEND}/data/storage/${item.image_path}` : '';
        html += `<div class="garment-card">
          <img src="${imgUrl}" alt="${name}" onerror="this.style.display='none'" />
          <div class="name">${name}</div>
          <div style="font-size:10px;color:#888;">Score: ${(s.score * 100).toFixed(0)}%</div>
        </div>`;
      });
      html += '</div></div>';
    }
    finishSuggestions.innerHTML = html;
  } catch (err) {
    finishSuggestions.innerHTML = `<div style="color:#f87171;">${err.message}</div>`;
  }
}

finishSearchBtn.addEventListener('click', () => loadFinishItems(finishSearch.value.trim()));
finishSearch.addEventListener('keydown', e => { if (e.key === 'Enter') finishSearchBtn.click(); });

// Init
(async () => {
  await checkConnection();
  await loadGarments();
  await loadWardrobe();
  await loadFinishItems();
})();
