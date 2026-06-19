# RevenueCat integration (Vestir Pro — $9.99/mo)

Vestir uses **RevenueCat** on mobile (Capacitor) and optionally on web. The existing **Stripe** flow remains as fallback when RevenueCat keys are not set.

## Architecture

| Platform | SDK | Store |
|----------|-----|-------|
| iOS app | `@revenuecat/purchases-capacitor` | App Store (monthly subscription) |
| Android app | `@revenuecat/purchases-capacitor` | Google Play (monthly subscription) |
| Browser (5188) | `@revenuecat/purchases-js` | RevenueCat Web Billing (Stripe) |
| Dev / no keys | Backend `/api/billing/*` | Stripe Checkout or dev unlock |

| RC field | Value |
|----------|-------|
| Product id | `monthly` |
| Entitlement id | `Vestir Pro` |
| Price | $9.99/month |
| Offering | `default` |

Gated features (same as before): Add items, Finish My Fit, Quick Finish My Fit.

---

## 1. RevenueCat dashboard setup

1. Create a project at [app.revenuecat.com](https://app.revenuecat.com).
2. **Entitlements** → New → identifier: `Vestir Pro`
3. **Products** (per store):
   - **iOS**: App Store Connect → auto-renewable subscription, id `monthly` @ $9.99/mo
   - **Android**: Play Console → subscription, id `monthly` @ $9.99/mo
   - **Web** (optional): RevenueCat → Web Billing → connect Stripe, create monthly product
4. Attach each product to entitlement **`Vestir Pro`**.
5. **Offerings** → default offering → add a **Monthly** package pointing at product `monthly`.
6. **Paywalls** (optional): design paywall in RC → linked to default offering.
7. **API keys** (Project → API keys):
   - Public **iOS** key (`appl_...`)
   - Public **Android** key (`goog_...`)
   - Public **Web** key (`rcb_...` or Web Billing key)

---

## 2. Environment variables

### Frontend (`sandbox_vestir_new_pipeline 2/frontend/.env`)

```env
VITE_REVENUECAT_IOS_KEY=appl_xxxxxxxx
VITE_REVENUECAT_ANDROID_KEY=goog_xxxxxxxx
VITE_REVENUECAT_WEB_KEY=rcb_xxxxxxxx
VITE_REVENUECAT_ENTITLEMENT_ID=Vestir Pro
```

Only set keys for platforms you ship. Web key is used when running in the browser.

### Backend (optional — Stripe fallback / webhooks)

```env
PAYWALL_ENABLED=1
STRIPE_SECRET_KEY=sk_test_...        # fallback web checkout
FRONTEND_URL=http://127.0.0.1:5188
REVENUECAT_ENTITLEMENT_ID=Vestir Pro
PAYWALL_PRICE_CENTS=999
PAYWALL_BILLING_TYPE=subscription
REVENUECAT_WEBHOOK_SECRET=...        # from RC dashboard → Webhooks
REVENUECAT_SECRET_API_KEY=...        # optional server-side subscriber verify
```

---

## 3. Install SDKs (mobile)

From `sandbox_vestir_new_pipeline 2/frontend`:

```powershell
npm install @revenuecat/purchases-capacitor @revenuecat/purchases-capacitor-ui @revenuecat/purchases-js
npm run cap:sync
```

### iOS (Mac)

- Xcode → target → **Signing & Capabilities** → add **In-App Purchase**
- Use a real device or StoreKit sandbox tester (simulator limited)

### Android

- `AndroidManifest.xml`: activity `launchMode` should be `singleTop` or `standard` (RevenueCat requirement for bank-app redirects)
- Upload signed build to internal testing track for Play Billing

---

## 4. How the app behaves

`usePaywall` (`frontend/src/hooks/usePaywall.ts`):

1. If RevenueCat key exists for current platform → configure SDK, check `Vestir Pro` entitlement.
2. On **Unlock** → native uses `RevenueCatUI.presentPaywall()` (or package purchase); web uses `purchases-js`.
3. If no RC keys → falls back to Stripe `/api/billing/checkout` (or dev unlock when `DEBUG=true`).

---

## 5. Testing

### iOS sandbox

1. App Store Connect → Users and Access → Sandbox testers
2. Sign out of App Store on device, run app, purchase with sandbox Apple ID

### Android

1. Play Console → license testers
2. Install from internal testing

### Web

1. Set `VITE_REVENUECAT_WEB_KEY` and complete Web Billing setup in RC
2. `npm run dev` → Add items → paywall → RC web checkout

### Local without stores

```env
DEBUG=true
# no STRIPE_SECRET_KEY, no VITE_REVENUECAT_* keys
```

Paywall sheet offers dev unlock via `/api/billing/dev-unlock`.

---

## 6. Webhooks (recommended for production)

RevenueCat → Project → **Webhooks** → URL:

```
https://your-api.example.com/api/billing/revenuecat/webhook
```

Use for analytics, server-side entitlement sync, and cross-device unlock if you add user accounts later.

---

## 7. Subscription notes

- Users manage/cancel via App Store or Play Store subscription settings.
- Use **Restore purchase** in the paywall after reinstall or new device.
- Apple/Google take ~15–30% of subscription revenue.

---

## Files

| File | Role |
|------|------|
| `frontend/src/lib/revenuecat.ts` | RC SDK wrapper (native + web) |
| `frontend/src/hooks/usePaywall.ts` | Paywall state; RC first, Stripe fallback |
| `pipeline_next/api/billing.py` | Stripe + config (fallback) |
| `docs/REVENUECAT.md` | This guide |
