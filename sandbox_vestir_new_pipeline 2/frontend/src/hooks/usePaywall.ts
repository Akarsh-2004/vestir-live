import { useCallback, useEffect, useState } from 'react';
import { apiFetch } from '../lib/api';
import {
  formatRevenueCatError,
  isRevenueCatWebBillingConfigured,
  shouldSkipSubscriptionGate,
} from '../lib/billing';
import { shouldSkipAuthDev } from '../lib/dev';
import {
  isRevenueCatConfigured,
  linkRevenueCatToUser,
  revenueCatCheckPremium,
  revenueCatPurchase,
  revenueCatRestore,
} from '../lib/revenuecat';

export interface BillingConfig {
  enabled: boolean;
  price_usd: number;
  price_label: string;
  billing_type?: 'subscription' | 'one_time';
  stripe_configured: boolean;
  dev_unlock_available: boolean;
  revenuecat_configured?: boolean;
  revenuecat_entitlement_id?: string;
  subscription_required?: boolean;
  auth_required?: boolean;
  billing_provider?: 'revenuecat' | 'stripe' | 'dev';
}

export function usePaywall(supabaseUserId?: string | null) {
  const [config, setConfig] = useState<BillingConfig | null>(null);
  const [subscribed, setSubscribed] = useState(false);
  const [loading, setLoading] = useState(true);
  const [verifiedUserId, setVerifiedUserId] = useState<string | null>(null);
  const [checkoutLoading, setCheckoutLoading] = useState(false);
  const [restoreLoading, setRestoreLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const skipGate = shouldSkipSubscriptionGate();
  const revenueCatReady = isRevenueCatConfigured();
  const revenueCatWebReady = isRevenueCatWebBillingConfigured();

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    setVerifiedUserId(null);

    if (!supabaseUserId) {
      if (shouldSkipAuthDev() && shouldSkipSubscriptionGate()) {
        setSubscribed(true);
        setConfig({
          enabled: false,
          price_usd: 0,
          price_label: '$0.00/mo',
          stripe_configured: false,
          dev_unlock_available: true,
          billing_provider: 'dev',
        });
      } else {
        setSubscribed(false);
      }
      setLoading(false);
      return;
    }

    if (skipGate) {
      setSubscribed(true);
      setVerifiedUserId(supabaseUserId);
      setConfig({
        enabled: false,
        price_usd: 0,
        price_label: '$0.00/mo',
        stripe_configured: false,
        dev_unlock_available: true,
        billing_provider: 'dev',
      });
      setLoading(false);
      return;
    }

    try {
      const res = await apiFetch('/api/billing/config');
      const cfg = (await res.json()) as BillingConfig;
      const merged: BillingConfig = {
        ...cfg,
        revenuecat_configured: revenueCatWebReady,
        billing_provider: revenueCatWebReady ? 'revenuecat' : cfg.stripe_configured ? 'stripe' : 'dev',
      };
      setConfig(merged);

      if (!revenueCatWebReady) {
        if (!cfg.enabled || cfg.dev_unlock_available) {
          setSubscribed(true);
          setVerifiedUserId(supabaseUserId);
          return;
        }
        setSubscribed(false);
        setVerifiedUserId(supabaseUserId);
        return;
      }

      await linkRevenueCatToUser(supabaseUserId);

      const rcPremium = await revenueCatCheckPremium();
      if (rcPremium) {
        setSubscribed(true);
        setVerifiedUserId(supabaseUserId);
        return;
      }

      const subRes = await apiFetch('/api/billing/subscription');
      if (subRes.ok) {
        const subData = await subRes.json();
        if (subData.active) {
          setSubscribed(true);
          setVerifiedUserId(supabaseUserId);
          return;
        }
      }

      setSubscribed(false);
      setVerifiedUserId(supabaseUserId);
    } catch {
      setConfig(null);
      setSubscribed(false);
      setVerifiedUserId(supabaseUserId);
    } finally {
      setLoading(false);
    }
  }, [supabaseUserId, skipGate, revenueCatWebReady]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const restorePurchases = useCallback(async () => {
    setRestoreLoading(true);
    setError(null);
    try {
      if (!revenueCatWebReady) {
        throw new Error('Web subscriptions are not configured on this build.');
      }
      const restored = await revenueCatRestore();
      if (restored) {
        setSubscribed(true);
        return;
      }
      setError('No active subscription found for this account.');
    } catch (err) {
      setError(formatRevenueCatError(err));
    } finally {
      setRestoreLoading(false);
    }
  }, [revenueCatWebReady]);

  const startCheckout = useCallback(async () => {
    setCheckoutLoading(true);
    setError(null);
    try {
      if (!revenueCatWebReady) {
        if (config?.dev_unlock_available) {
          const res = await apiFetch('/api/billing/dev-unlock', { method: 'POST' });
          if (res.ok) {
            setSubscribed(true);
            return;
          }
        }
        throw new Error(
          'Web checkout requires a RevenueCat Web Billing key (rcb_…). ' +
          'For local dev, set VITE_DEV_SKIP_SUBSCRIPTION=true in frontend/.env and restart.',
        );
      }
      if (!supabaseUserId) {
        throw new Error('Sign in before subscribing.');
      }
      const purchased = await revenueCatPurchase();
      if (purchased) {
        setSubscribed(true);
        return;
      }
    } catch (err) {
      setError(formatRevenueCatError(err));
    } finally {
      setCheckoutLoading(false);
    }
  }, [revenueCatWebReady, config?.dev_unlock_available, supabaseUserId]);

  const subscriptionRequired = revenueCatWebReady && !skipGate;
  const subscriptionVerified =
    Boolean(supabaseUserId) && verifiedUserId === supabaseUserId && !loading;
  const needsSubscription =
    subscriptionRequired &&
    Boolean(supabaseUserId) &&
    (!subscriptionVerified || !subscribed);

  return {
    config,
    subscribed,
    loading,
    checkoutLoading,
    restoreLoading,
    error,
    subscriptionRequired,
    needsSubscription,
    skipGate,
    revenueCatReady,
    revenueCatWebReady,
    startCheckout,
    restorePurchases,
    refresh,
  };
}
