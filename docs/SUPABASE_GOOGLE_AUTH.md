# Google Sign-In — Supabase + Vestir

Your Supabase project: `https://lpmmverqtixejgbgcvkk.supabase.co`

The app already has a **Continue with Google** button in **Settings → Account**.

---

## Part 1 — Google Cloud Console (15 min)

### 1. Create a Google Cloud project

1. Go to [console.cloud.google.com](https://console.cloud.google.com)
2. Top bar → **Select a project** → **New Project**
3. Name: `Vestir` → **Create**

### 2. Configure OAuth consent screen

1. Left menu → **APIs & Services** → **OAuth consent screen**
2. User type: **External** → **Create**
3. Fill in:
   - App name: `Vestir`
   - User support email: `tryvestir@gmail.com`
   - Developer contact: `tryvestir@gmail.com`
4. **Save and Continue**
5. **Scopes** → Add scopes:
   - `.../auth/userinfo.email`
   - `.../auth/userinfo.profile`
   - `openid`
6. **Save and Continue** through Test users (add `tryvestir@gmail.com` while in Testing mode)
7. **Back to Dashboard**

### 3. Create OAuth credentials

1. **APIs & Services** → **Credentials**
2. **+ Create Credentials** → **OAuth client ID**
3. Application type: **Web application**
4. Name: `Vestir Web`
5. **Authorized JavaScript origins** — add:
   ```
   http://127.0.0.1:5188
   http://localhost:5188
   https://lpmmverqtixejgbgcvkk.supabase.co
   ```
6. **Authorized redirect URIs** — add **exactly** (copy from Supabase in Part 2):
   ```
   https://lpmmverqtixejgbgcvkk.supabase.co/auth/v1/callback
   ```
7. **Create**
8. Copy **Client ID** and **Client Secret** — you need both for Supabase

### 4. (Later) Android OAuth client

When you ship the Capacitor Android app:

1. Create another OAuth client → type **Android**
2. Package name: `com.vestir.app`
3. SHA-1 from your signing keystore

---

## Part 2 — Supabase dashboard (5 min)

### 1. Enable Google provider

1. [supabase.com/dashboard](https://supabase.com/dashboard) → your project
2. **Authentication** → **Providers** → **Google**
3. Toggle **Enable**
4. Paste:
   - **Client ID** (from Google Cloud)
   - **Client Secret** (from Google Cloud)
5. **Save**

Supabase shows the **Callback URL** on that page — it must match what you added in Google:

```
https://lpmmverqtixejgbgcvkk.supabase.co/auth/v1/callback
```

### 2. URL configuration

1. **Authentication** → **URL Configuration**
2. **Site URL:**
   ```
   http://127.0.0.1:5188
   ```
3. **Redirect URLs** — add all that apply:
   ```
   http://127.0.0.1:5188
   http://127.0.0.1:5188/**
   http://localhost:5188
   capacitor://localhost
   ```
4. **Save**

### 3. Publish OAuth app (when ready for public)

While Google consent screen is in **Testing**, only emails you added as test users can sign in.

Before launch: **OAuth consent screen** → **Publish App**.

---

## Part 3 — Test in Vestir

```powershell
cd vestir_final
.\stop-ports.ps1 -Aggressive
.\start.ps1
```

1. Open `http://127.0.0.1:5188`
2. **Settings** → **Account**
3. Click **Continue with Google**
4. Pick your Google account
5. You should land back in the app, signed in

Verify in Supabase: **Authentication** → **Users** — your Google account should appear.

---

## Troubleshooting

| Error | Fix |
|-------|-----|
| `redirect_uri_mismatch` | Redirect URI in Google must exactly match `https://lpmmverqtixejgbgcvkk.supabase.co/auth/v1/callback` |
| `Access blocked: app not verified` | Add your email as a **Test user** in Google OAuth consent screen |
| Returns to app but not signed in | Add `http://127.0.0.1:5188` to Supabase **Redirect URLs** |
| Google button does nothing | Check browser popup blocker; try a normal window (not private) |
| `provider is not enabled` | Enable Google in Supabase → Providers |

---

## Production (Render + custom domain)

When you deploy:

1. Google **Authorized JavaScript origins** — add your production URL
2. Supabase **Redirect URLs** — add `https://your-app.com`
3. `frontend/.env`:
   ```env
   VITE_AUTH_REDIRECT_URL=https://your-app.com
   ```

Redirect URI stays the same Supabase callback — you do **not** change it per environment.

---

## Code reference

| File | Role |
|------|------|
| `frontend/src/features/settings/AuthPanel.tsx` | Google button UI |
| `frontend/src/hooks/useAuth.ts` | `signInWithGoogle()` |
| `frontend/src/lib/supabase.ts` | Client + `getAuthRedirectUrl()` |
