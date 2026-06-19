import { AnimatePresence, motion } from 'framer-motion';
import { Check, Lock, X } from 'lucide-react';
import type { BillingConfig } from '../../hooks/usePaywall';
import './paywall.css';

interface PaywallSheetProps {
  open: boolean;
  config: BillingConfig | null;
  loading: boolean;
  restoreLoading?: boolean;
  error: string | null;
  onClose: () => void;
  onCheckout: () => void;
  onRestore?: () => void;
}

const PERKS = [
  'Unlimited photo uploads to your wardrobe',
  'Automatic colours, tags, and item details',
  'Finish My Fit styling & try-on',
];

export function PaywallSheet({
  open,
  config,
  loading,
  restoreLoading = false,
  error,
  onClose,
  onCheckout,
  onRestore,
}: PaywallSheetProps) {
  const price = config?.price_label ?? '$9.99/mo';
  const isSubscription = config?.billing_type === 'subscription';

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className="paywall-scrim"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          onClick={onClose}
        >
          <motion.div
            className="paywall-sheet"
            initial={{ y: '100%' }}
            animate={{ y: 0 }}
            exit={{ y: '100%' }}
            transition={{ type: 'spring', damping: 26, stiffness: 320 }}
            onClick={(e) => e.stopPropagation()}
            role="dialog"
            aria-labelledby="paywall-title"
          >
            <button type="button" className="paywall-close" onClick={onClose} aria-label="Close">
              <X size={18} />
            </button>
            <div className="paywall-handle" />
            <div className="paywall-icon-wrap">V</div>
            <h2 id="paywall-title" className="paywall-title">
              Unlock Vestir Pro
            </h2>
            <p className="paywall-subtitle">
              {isSubscription
                ? 'Monthly subscription. Cancel anytime in your store settings.'
                : 'One-time purchase.'}
            </p>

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
              <span className="paywall-price-note">
                {isSubscription ? 'per month' : 'lifetime access'}
              </span>
            </div>

            {error && (
              <p className="paywall-error" role="alert">
                {error}
              </p>
            )}

            <button
              type="button"
              className="paywall-cta"
              disabled={loading}
              onClick={onCheckout}
            >
              <Lock size={16} />
              {loading ? 'Opening checkout…' : isSubscription ? `Subscribe for ${price}` : `Unlock for ${price}`}
            </button>

            {config?.billing_provider === 'revenuecat' && onRestore && (
              <button
                type="button"
                className="paywall-restore"
                disabled={loading || restoreLoading}
                onClick={onRestore}
              >
                {restoreLoading ? 'Restoring…' : 'Restore purchase'}
              </button>
            )}
            {config?.billing_provider === 'revenuecat' && (
              <p className="paywall-dev-hint">Secured by RevenueCat (App Store / Play / Web).</p>
            )}
            {config?.dev_unlock_available && config?.billing_provider !== 'revenuecat' && (
              <p className="paywall-dev-hint">Dev mode: unlocks locally without Stripe.</p>
            )}
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
