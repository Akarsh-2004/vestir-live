import { useState } from 'react';
import { Loader2, LogOut } from 'lucide-react';
import { useAuth } from '../../hooks/useAuth';

/** Settings account summary — sign-in happens on the app launch screen. */
export function AuthPanel() {
  const { configured, user, loading, signOut } = useAuth();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!configured) {
    return (
      <div className="settings-card">
        <p className="settings-card-hint">Account sign-in is not configured.</p>
      </div>
    );
  }

  if (loading) {
    return (
      <div className="settings-card settings-auth-loading">
        <Loader2 size={20} className="settings-auth-spin" />
        <span>Checking session…</span>
      </div>
    );
  }

  if (!user) {
    return (
      <div className="settings-card">
        <p className="settings-card-hint">You are not signed in. Restart the app to sign in.</p>
      </div>
    );
  }

  const handleSignOut = async () => {
    setBusy(true);
    setError(null);
    try {
      await signOut();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sign out failed');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="settings-card">
      <div className="settings-field">
        <span className="label-text">Signed in as</span>
        <span className="body-text settings-readonly">{user.email ?? 'User'}</span>
      </div>
      <div className="settings-plan-row">
        <div>
          <span className="label-text">Plan</span>
          <p className="body-text">Vestir Pro</p>
        </div>
      </div>
      {error && <p className="settings-auth-error">{error}</p>}
      <button
        type="button"
        className="settings-sign-out"
        disabled={busy}
        onClick={() => void handleSignOut()}
      >
        <LogOut size={14} />
        {busy ? 'Signing out…' : 'Sign out'}
      </button>
    </div>
  );
}
