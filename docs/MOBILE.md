# Vestir — Mobile & iOS

> **Full guide:** [MOBILE_STORE_DEPLOY.md](./MOBILE_STORE_DEPLOY.md) — iOS/Android run, TestFlight, App Store, Google Play, RevenueCat, and Render backend.

Vestir’s UI is a React + Vite app with mobile-first CSS. You can ship it as:

1. **Capacitor native app** (iOS / Android) — recommended for App Store / Play Store
2. **Installable PWA** — add to home screen from Safari/Chrome (no store)
3. **LAN dev** — phone browser against your PC backend

The ML pipeline still runs on a **Python FastAPI backend**. Phones run the shell UI; heavy inference stays on a server (your PC, LAN, or cloud).

## Quick start (Capacitor)

From `sandbox_vestir_new_pipeline 2/frontend/`:

```bash
npm install
npm run build:mobile
npx cap add ios      # macOS + Xcode only
npx cap add android  # Android Studio
npx cap sync
```

| Script | Purpose |
|--------|---------|
| `npm run build:mobile` | Production build with `base: ./` for native WebView |
| `npm run cap:sync` | Build + copy `dist/` into native projects |
| `npm run cap:open:ios` | Open Xcode (Mac) |
| `npm run cap:open:android` | Open Android Studio |

Windows can build **Android**; **iOS** requires a Mac with Xcode.

## Backend for phones

`127.0.0.1` on the phone is the phone itself, not your PC.

1. Start the API on all interfaces (LAN):

   ```powershell
   # From repo root
   .\sandbox_vestir_new_pipeline 2\start-mobile.ps1
   ```

   Or manually:

   ```bash
   uvicorn pipeline_next.main:app --host 0.0.0.0 --port 8011
   ```

2. Find your PC’s LAN IP (e.g. `192.168.1.42`).

3. In the app: **Settings → API → Backend URL** → `http://192.168.1.42:8011`

4. Phone and PC must be on the same Wi‑Fi. Allow port **8011** in the Windows firewall if needed.

For production, deploy the backend to HTTPS and set `VITE_BACKEND_URL` at build time (see below).

## Build-time API URL

```bash
# Bake default backend into the mobile bundle (optional)
VITE_BACKEND_URL=http://192.168.1.42:8011 npm run build:mobile
```

Users can still override via Settings (stored in `localStorage`).

## PWA (no store)

```bash
npm run build
npm run preview -- --host 0.0.0.0 --port 5188
```

Open `http://<your-lan-ip>:5188` on the phone → browser menu → **Add to Home Screen**.

Requires the backend on `0.0.0.0:8011` and the same backend URL in Settings when not using localhost.

## Architecture

```mermaid
flowchart LR
  subgraph device [Phone / Tablet]
    UI[React UI in WebView or PWA]
  end
  subgraph server [Backend host]
    API[FastAPI :8011]
    ML[YOLO / SCHP / Gemini]
    DB[(SQLite + assets)]
  end
  UI -->|HTTPS or HTTP LAN| API
  API --> ML
  API --> DB
```

## iOS App Store notes

- Apple Developer account + Xcode signing
- **App Transport Security**: use HTTPS in production or document LAN-only dev
- Camera/photo library: current flow uses `<input type="file">`; for native pickers later, add `@capacitor/camera`
- Privacy manifest: declare photo usage when submitting

## Android notes

- Cleartext HTTP to LAN is enabled in the generated `AndroidManifest` via Capacitor `allowMixedContent` for dev; prefer HTTPS for release builds
- Min SDK follows Capacitor defaults (see Android Studio)

## Files added for mobile

| Path | Role |
|------|------|
| `frontend/src/lib/api.ts` | `apiFetch`, `resolveAssetUrl`, backend URL from settings |
| `frontend/capacitor.config.ts` | App id, `webDir`, schemes |
| `frontend/public/manifest.json` | PWA manifest |
| `frontend/start-mobile.ps1` | Backend on `0.0.0.0` for device testing |

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| Network error on upload | Backend URL wrong; use LAN IP, not `127.0.0.1` |
| Images broken | Set backend URL; assets load from `{backend}/data/storage/...` |
| iOS build missing | Run `npx cap add ios` on macOS |
| CORS errors | Backend already allows `*` origins in `pipeline_next/main.py` |
