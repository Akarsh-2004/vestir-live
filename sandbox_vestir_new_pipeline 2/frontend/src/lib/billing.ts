/** Shared billing / paywall helpers for frontend gates. */

import { isRevenueCatWebBillingConfigured } from './revenuecat';

export { isRevenueCatWebBillingConfigured };

function rcWebKey(): string {
  return import.meta.env.VITE_REVENUECAT_WEB_KEY?.trim() || '';
}

function isLocalHost(): boolean {
  if (typeof window === 'undefined') return false;
  const host = window.location.hostname;
  return host === 'localhost' || host === '127.0.0.1';
}

/**
 * Skip the subscription paywall — local development and misconfigured RC web keys.
 * Set VITE_DEV_SKIP_SUBSCRIPTION=true in frontend/.env, or run on localhost with a test_ RC key.
 */
export function shouldSkipSubscriptionGate(): boolean {
  if (import.meta.env.VITE_DEV_SKIP_SUBSCRIPTION === 'true') return true;
  if (isLocalHost() && rcWebKey().startsWith('test_')) return true;
  return false;
}

/** User-facing message for RevenueCat configuration failures (e.g. error code 23). */
export function formatRevenueCatError(err: unknown): string {
  const raw = err instanceof Error ? err.message : String(err ?? '');
  const lower = raw.toLowerCase();
  if (
    lower.includes('error 23')
    || lower.includes('configuration')
    || lower.includes('invalid api key')
    || lower.includes('web billing')
  ) {
    return (
      'Subscriptions are not set up for this environment. ' +
      'For local development, set VITE_DEV_SKIP_SUBSCRIPTION=true in frontend/.env and restart. ' +
      'For production web checkout, use a RevenueCat Web Billing key (rcb_…) with offerings configured.'
    );
  }
  return raw || 'Subscription failed';
}
