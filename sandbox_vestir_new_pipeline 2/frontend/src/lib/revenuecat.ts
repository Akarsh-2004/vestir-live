import { Capacitor } from '@capacitor/core';

/** Must match RevenueCat entitlement identifier (dashboard → Entitlements). */
export const RC_ENTITLEMENT_PREMIUM =
  import.meta.env.VITE_REVENUECAT_ENTITLEMENT_ID?.trim() || 'Vestir Pro';

const RC_USER_KEY = 'vestir_rc_app_user_id';

export type RevenueCatProvider = 'none' | 'native' | 'web';

function platformApiKey(): string | null {
  const platform = Capacitor.getPlatform();
  if (platform === 'ios') {
    return import.meta.env.VITE_REVENUECAT_IOS_KEY?.trim() || null;
  }
  if (platform === 'android') {
    return import.meta.env.VITE_REVENUECAT_ANDROID_KEY?.trim() || null;
  }
  return import.meta.env.VITE_REVENUECAT_WEB_KEY?.trim() || null;
}

function getAppUserId(): string | null {
  return localStorage.getItem(RC_USER_KEY);
}

export function getRevenueCatProvider(): RevenueCatProvider {
  const key = platformApiKey();
  if (!key) return 'none';
  if (Capacitor.isNativePlatform()) return 'native';
  return 'web';
}

export function isRevenueCatConfigured(): boolean {
  return getRevenueCatProvider() !== 'none';
}

/** Web Billing checkout requires an rcb_ key — test_ keys only work with Test Store, not purchases-js. */
export function isRevenueCatWebBillingConfigured(): boolean {
  const key = import.meta.env.VITE_REVENUECAT_WEB_KEY?.trim() || '';
  return key.startsWith('rcb_');
}

let nativeConfigured = false;
let webPurchases: import('@revenuecat/purchases-js').Purchases | null = null;

async function configureNative(apiKey: string, appUserId: string): Promise<void> {
  const { Purchases } = await import('@revenuecat/purchases-capacitor');
  await Purchases.configure({ apiKey, appUserID: appUserId });
  nativeConfigured = true;
}

async function configureWeb(apiKey: string, appUserId: string) {
  const { Purchases } = await import('@revenuecat/purchases-js');
  webPurchases = Purchases.configure({
    apiKey,
    appUserId,
  });
  return webPurchases;
}

/** Tie RevenueCat purchases to the Supabase user id (required for server checks). */
export async function linkRevenueCatToUser(supabaseUserId: string): Promise<void> {
  const apiKey = platformApiKey();
  if (!apiKey || !supabaseUserId) return;

  localStorage.setItem(RC_USER_KEY, supabaseUserId);
  nativeConfigured = false;
  webPurchases = null;

  const provider = getRevenueCatProvider();
  if (provider === 'native') {
    try {
      const { Purchases } = await import('@revenuecat/purchases-capacitor');
      await Purchases.logIn({ appUserID: supabaseUserId });
      nativeConfigured = true;
    } catch {
      await configureNative(apiKey, supabaseUserId);
    }
    return;
  }
  if (provider === 'web') {
    if (!isRevenueCatWebBillingConfigured()) return;
    try {
      await configureWeb(apiKey, supabaseUserId);
    } catch (err) {
      console.warn('RevenueCat web configure skipped:', err);
    }
  }
}

async function ensureConfigured(): Promise<{ apiKey: string; appUserId: string } | null> {
  const apiKey = platformApiKey();
  const appUserId = getAppUserId();
  if (!apiKey || !appUserId) return null;

  const provider = getRevenueCatProvider();
  if (provider === 'native' && !nativeConfigured) {
    await configureNative(apiKey, appUserId);
  } else if (provider === 'web' && !webPurchases) {
    await configureWeb(apiKey, appUserId);
  }
  return { apiKey, appUserId };
}

function hasPremiumFromEntitlements(
  entitlements: { active: Record<string, unknown> },
): boolean {
  return Boolean(entitlements.active[RC_ENTITLEMENT_PREMIUM]);
}

async function hasPremiumEntitlementNative(_apiKey: string): Promise<boolean> {
  const ready = await ensureConfigured();
  if (!ready) return false;
  const { Purchases } = await import('@revenuecat/purchases-capacitor');
  const { customerInfo } = await Purchases.getCustomerInfo();
  return hasPremiumFromEntitlements(customerInfo.entitlements);
}

async function purchaseNative(apiKey: string): Promise<boolean> {
  const ready = await ensureConfigured();
  if (!ready) return false;
  const { Purchases, PURCHASES_ERROR_CODE } = await import('@revenuecat/purchases-capacitor');

  try {
    const { RevenueCatUI, PAYWALL_RESULT } = await import('@revenuecat/purchases-capacitor-ui');
    const { result } = await RevenueCatUI.presentPaywallIfNeeded({
      requiredEntitlementIdentifier: RC_ENTITLEMENT_PREMIUM,
    });
    if (result === PAYWALL_RESULT.PURCHASED || result === PAYWALL_RESULT.RESTORED) {
      return hasPremiumEntitlementNative(apiKey);
    }
    if (result === PAYWALL_RESULT.NOT_PRESENTED) {
      return hasPremiumEntitlementNative(apiKey);
    }
    return false;
  } catch {
    const offerings = await Purchases.getOfferings();
    const pkg =
      offerings.current?.monthly ??
      offerings.current?.availablePackages?.find((p) => p.identifier === 'monthly') ??
      offerings.current?.availablePackages?.[0];
    if (!pkg) throw new Error('No RevenueCat offering package found. Check dashboard.');
    try {
      const { customerInfo } = await Purchases.purchasePackage({ aPackage: pkg });
      return hasPremiumFromEntitlements(customerInfo.entitlements);
    } catch (err: unknown) {
      const code = (err as { code?: string })?.code;
      if (code === PURCHASES_ERROR_CODE.PURCHASE_CANCELLED_ERROR) return false;
      throw err;
    }
  }
}

async function restoreNative(_apiKey: string): Promise<boolean> {
  const ready = await ensureConfigured();
  if (!ready) return false;
  const { Purchases } = await import('@revenuecat/purchases-capacitor');
  const { customerInfo } = await Purchases.restorePurchases();
  return hasPremiumFromEntitlements(customerInfo.entitlements);
}

async function hasPremiumEntitlementWeb(_apiKey: string): Promise<boolean> {
  const ready = await ensureConfigured();
  if (!ready) return false;
  const info = await webPurchases!.getCustomerInfo();
  return hasPremiumFromEntitlements(info.entitlements);
}

async function purchaseWeb(_apiKey: string): Promise<boolean> {
  const ready = await ensureConfigured();
  if (!ready) return false;
  const purchases = webPurchases!;
  const offerings = await purchases.getOfferings();
  const pkg =
    offerings.current?.monthly ??
    offerings.current?.availablePackages?.find((p) => p.identifier === 'monthly') ??
    offerings.current?.availablePackages?.[0];
  if (!pkg) throw new Error('No RevenueCat web offering found. Check dashboard.');
  const result = await purchases.purchase({ rcPackage: pkg });
  return hasPremiumFromEntitlements(result.customerInfo.entitlements);
}

export async function revenueCatCheckPremium(): Promise<boolean> {
  const apiKey = platformApiKey();
  if (!apiKey || !getAppUserId()) return false;
  const provider = getRevenueCatProvider();
  if (provider === 'native') return hasPremiumEntitlementNative(apiKey);
  if (provider === 'web') return hasPremiumEntitlementWeb(apiKey);
  return false;
}

export async function revenueCatPurchase(): Promise<boolean> {
  const apiKey = platformApiKey();
  if (!apiKey) throw new Error('RevenueCat API key missing for this platform.');
  if (!getAppUserId()) throw new Error('Sign in before subscribing.');
  const provider = getRevenueCatProvider();
  if (provider === 'native') return purchaseNative(apiKey);
  if (provider === 'web') return purchaseWeb(apiKey);
  return false;
}

export async function revenueCatRestore(): Promise<boolean> {
  const apiKey = platformApiKey();
  if (!apiKey || !getAppUserId()) return false;
  const provider = getRevenueCatProvider();
  if (provider === 'native') return restoreNative(apiKey);
  if (provider === 'web') return hasPremiumEntitlementWeb(apiKey);
  return false;
}
