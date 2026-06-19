# Deploy Vestir — Render (API) + Supabase (Auth & Storage)

## Architecture

```mermaid
flowchart LR
  App[Capacitor / Web app] -->|HTTPS + JWT| Render[Render Web Service]
  App -->|Sign in| SBAuth[Supabase Auth]
  Render -->|Verify JWT| SBAuth
  Render --> Disk[(Render persistent disk)]
  Render --> Gemini[Gemini API]
  App -->|Optional public assets| SBStorage[Supabase Storage]
```

| Service | Role |
|---------|------|
| **Render** | Hosts FastAPI + ML pipeline (Docker) |
| **Render disk** | SQLite (`wardrobe.db`) + `data/storage/` crops/images |
| **Supabase Auth** | User sign-in (email, Google, Apple) |
| **Supabase Storage** | Optional cloud image bucket (phase 2) |
| **Supabase Postgres** | Optional replacement for SQLite (phase 2) |

---

## Part 1 — Supabase project

1. Create a project at [supabase.com](https://supabase.com).
2. **Authentication** → enable Email and Google (and Apple for iOS later).
3. **Storage** → create bucket `wardrobe` (public read for crops, or private + signed URLs later).
4. Copy from **Project Settings → API**:
   - Project URL → `SUPABASE_URL` / `VITE_SUPABASE_URL`
   - `anon` public key → `VITE_SUPABASE_ANON_KEY`
   - `service_role` secret → `SUPABASE_SERVICE_ROLE_KEY` (Render only, never in frontend)
   - JWT Secret → `SUPABASE_JWT_SECRET` (Render only)

---

## Part 2 — Deploy API to Render

### Option A — Blueprint (recommended)

1. Push this repo to GitHub.
2. Render Dashboard → **New** → **Blueprint** → connect repo.
3. Render reads `render.yaml` and creates `vestir-api` with a **10 GB disk** at `/var/data`.
4. Set secret env vars in the Render dashboard:

```env
GEMINI_API_KEY=...
CORS_ALLOW_ORIGINS=https://your-app-domain.com,capacitor://localhost
FRONTEND_URL=https://your-app-domain.com
SUPABASE_URL=https://xxxx.supabase.co
SUPABASE_SERVICE_ROLE_KEY=eyJ...
SUPABASE_JWT_SECRET=your-jwt-secret
```

5. Wait for build (~10–15 min first time; torch is large).
6. Health check: `https://vestir-api.onrender.com/health`

### Option B — Manual Docker deploy

1. Render → **New Web Service** → Docker.
2. Dockerfile path: `./Dockerfile`
3. Attach persistent disk: mount `/var/data`, set `DATA_DIR=/var/data`.
4. Plan: **Standard** (2 GB RAM minimum; **Pro** if uploads are slow).

### Local Docker test

```powershell
cd vestir_final
docker build -t vestir-api .
docker run -p 10000:10000 -e DATA_DIR=/tmp/vestir-data -e GEMINI_API_KEY=... vestir-api
curl http://127.0.0.1:10000/health
```

---

## Part 3 — Frontend / mobile env

`sandbox_vestir_new_pipeline 2/frontend/.env`:

```env
VITE_BACKEND_URL=https://vestir-api.onrender.com
VITE_SUPABASE_URL=https://xxxx.supabase.co
VITE_SUPABASE_ANON_KEY=eyJ...
VITE_SUPABASE_STORAGE_BUCKET=wardrobe
VITE_REVENUECAT_IOS_KEY=appl_...
VITE_REVENUECAT_ANDROID_KEY=goog_...
VITE_REVENUECAT_WEB_KEY=rcb_...
VITE_REVENUECAT_ENTITLEMENT_ID=Vestir Pro
```

Rebuild mobile:

```powershell
cd "sandbox_vestir_new_pipeline 2\frontend"
npm install
npm run cap:sync
```

---

## Part 4 — Auth flow (wired in code)

| File | Purpose |
|------|---------|
| `frontend/src/lib/supabase.ts` | Supabase client |
| `frontend/src/hooks/useAuth.ts` | Sign in / sign out |
| `frontend/src/lib/api.ts` | Sends `Authorization: Bearer <token>` on API calls |
| `pipeline_next/middleware/supabase_auth.py` | Optional JWT gate on API |
| `pipeline_next/services/supabase_client.py` | JWT verify + Storage helpers |

**Dev (no auth):** leave `SUPABASE_AUTH_REQUIRED` unset — API works like today.

**Production:** set on Render:

```env
SUPABASE_AUTH_REQUIRED=1
```

Then all `/api/*` routes (except `/health`, `/api/billing/config`, static crops) require a valid Supabase session.

Link RevenueCat to Supabase user id:

```typescript
import { Purchases } from '@revenuecat/purchases-capacitor';
// After sign-in:
await Purchases.logIn({ appUserID: user.id });
```

---

## Part 5 — Environment reference

### Render (backend)

| Variable | Required | Notes |
|----------|----------|-------|
| `DATA_DIR` | Yes | `/var/data` (persistent disk) |
| `GEMINI_API_KEY` | Yes | Image/metadata AI |
| `DEBUG` | Yes | `false` in production |
| `CORS_ALLOW_ORIGINS` | Yes | Your app origin(s), comma-separated |
| `SUPABASE_URL` | Yes | Supabase project URL |
| `SUPABASE_SERVICE_ROLE_KEY` | Yes | Server-side only |
| `SUPABASE_JWT_SECRET` | Yes | Verify tokens |
| `SUPABASE_AUTH_REQUIRED` | No | `1` to enforce auth |
| `EXPOSE_API_DOCS` | No | Keep `0` |

### Supabase (dashboard)

| Item | Setting |
|------|---------|
| Auth redirect URLs | `http://127.0.0.1:5188`, your production URL |
| Storage bucket `wardrobe` | Public read for crops (or private + signed URLs) |
| RLS policies | Enable when you add `user_id` to wardrobe rows |

---

## Phase 2 (later)

1. **Postgres** — migrate `wardrobe_items` / `jobs` from SQLite to Supabase Postgres (`DATABASE_URL` from Supabase).
2. **Storage** — upload crops to Supabase Storage instead of Render disk (multi-instance safe).
3. **RLS** — row-level security so users only see their own wardrobe.

Phase 1 (this doc) keeps SQLite + disk on Render — simplest path to production.

---

## Cost estimate (rough)

| Service | Tier | ~Cost |
|---------|------|-------|
| Render Standard + 10GB disk | Always-on | ~$25–35/mo |
| Supabase Free | Auth + small storage | $0 |
| Supabase Pro | If you need more storage/MAU | ~$25/mo |

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Build timeout on Render | Upgrade plan; torch install is slow |
| OOM on upload | Use Standard (2GB) or Pro (4GB) |
| Data lost after deploy | Confirm disk mounted at `/var/data` and `DATA_DIR` set |
| 401 on API | Sign in via Supabase; check `SUPABASE_JWT_SECRET` matches dashboard |
| CORS error | Add your frontend URL to `CORS_ALLOW_ORIGINS` |
| Slow inference | Expected on CPU; add GPU worker later (Modal/RunPod) |
