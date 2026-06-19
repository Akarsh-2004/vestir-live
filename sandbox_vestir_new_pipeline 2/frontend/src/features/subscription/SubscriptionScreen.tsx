import { Check, Loader2, Lock, LogOut } from 'lucide-react';
import { motion } from 'framer-motion';
import type { BillingConfig } from '../../hooks/usePaywall';
import '../auth/auth.css';
import '../paywall/paywall.css';

interface SubscriptionScreenProps {
  config: BillingConfig | null;
  loading: boolean;
  checkoutLoading: boolean;
  restoreLoading: boolean;
  error: string | null;
  userEmail?: string | null;
  onSubscribe: () => void;
  onRestore: () => void;
  onSignOut: () => void;
  webBillingReady?: boolean;
}

const PERKS = [
  'Unlimited photo uploads to your wardrobe',
  'Automatic colours, tags, and item details',
  'Finish My Fit styling & try-on',
];

export function SubscriptionScreen({
  config,
  loading,
  checkoutLoading,
  restoreLoading,
  error,
  userEmail,
  onSubscribe,
  onRestore,
  onSignOut,
  webBillingReady = false,
}: SubscriptionScreenProps) {
  const price = config?.price_label ?? '$9.99/mo';
  const busy = loading || checkoutLoading || restoreLoading;
  const showDevHint = !webBillingReady;

  return (
    <motion.div
      className="auth-screen"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.35 }}
    >
      <div className="auth-screen-inner">
        <div className="auth-screen-brand">
          <div className="auth-screen-logo">V</div>
          <h1 className="auth-screen-title">Subscribe to use Vestir</h1>
          <p className="auth-screen-tagline">
            {userEmail ? `Signed in as ${userEmail}` : 'An active subscription is required.'}
          </p>
        </div>

        <div className="paywall-sheet subscription-screen-card">
          <ul className="paywall-perks">
            {PERKS.map((perk) => (
              <li key={perk}>
                <Check size={16} />
                <span>{perk}</span>
              </li>
            ))}
          </ul>

          <div className="paywall-price">
            <span className="paywall-price-amount">{price}</span>
            <span className="paywall-price-note">per month · cancel anytime</span>
          </div>

          {error && (
            <p className="paywall-error" role="alert">
              {error}
            </p>
          )}

          <button
            type="button"
            className="paywall-cta"
            disabled={busy}
            onClick={onSubscribe}
          >
            <Lock size={16} />
            {checkoutLoading ? 'Opening checkout…' : `Subscribe for ${price}`}
          </button>

          <button
            type="button"
            className="paywall-restore"
            disabled={busy}
            onClick={onRestore}
          >
            {restoreLoading ? 'Restoring…' : 'Restore purchase'}
          </button>

          {showDevHint ? (
            <p className="paywall-dev-hint">
              Web checkout needs a RevenueCat Web Billing key (rcb_…). For local dev, set{' '}
              <code>VITE_DEV_SKIP_SUBSCRIPTION=true</code> in frontend/.env and restart.
            </p>
          ) : (
            <p className="paywall-dev-hint">Secured by RevenueCat · linked to your Vestir account</p>
          )}
        </div>

        <button type="button" className="settings-sign-out" onClick={onSignOut}>
          <LogOut size={14} />
          Sign out
        </button>

        {loading && (
          <div className="auth-screen--loading">
            <Loader2 size={20} className="auth-form-spin" />
            <span>Checking subscription…</span>
          </div>
        )}
      </div>
    </motion.div>
  );
}
