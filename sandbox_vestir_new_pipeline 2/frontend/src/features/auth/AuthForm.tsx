import { useState } from 'react';
import { Loader2, LogIn, UserPlus } from 'lucide-react';
import { useAuth } from '../../hooks/useAuth';

function friendlyAuthError(err: unknown): string {
  const msg = err instanceof Error ? err.message : String(err);
  if (msg.includes('provider is not enabled') || msg.includes('Unsupported provider')) {
    return 'Google sign-in is not enabled in Supabase yet. Open Supabase → Authentication → Providers → Google, turn it ON, and paste your Google Client ID & Secret.';
  }
  if (msg.includes('Invalid login credentials')) {
    return 'Wrong email or password. Create an account first, or add the user in Supabase → Authentication → Users.';
  }
  return msg || 'Authentication failed';
}

interface AuthFormProps {
  variant?: 'screen' | 'card';
  onSuccess?: () => void;
}

export function AuthForm({ variant = 'screen', onSuccess }: AuthFormProps) {
  const { signInWithEmail, signUpWithEmail, signInWithGoogle } = useAuth();
  const [mode, setMode] = useState<'signin' | 'signup'>('signin');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  const rootClass = variant === 'screen' ? 'auth-form auth-form--screen' : 'auth-form auth-form--card';

  const handleEmailAuth = async () => {
    if (!email.trim() || !password) {
      setError('Enter email and password');
      return;
    }
    setBusy(true);
    setError(null);
    setMessage(null);
    try {
      if (mode === 'signin') {
        await signInWithEmail(email.trim(), password);
        onSuccess?.();
      } else {
        await signUpWithEmail(email.trim(), password);
        setMessage('Account created — check your email if confirmation is required');
        onSuccess?.();
      }
    } catch (err) {
      setError(friendlyAuthError(err));
    } finally {
      setBusy(false);
    }
  };

  const handleGoogle = async () => {
    setBusy(true);
    setError(null);
    try {
      await signInWithGoogle();
    } catch (err) {
      setError(friendlyAuthError(err));
      setBusy(false);
    }
  };

  return (
    <div className={rootClass}>
      <div className="auth-form-tabs">
        <button
          type="button"
          className={`auth-form-tab ${mode === 'signin' ? 'auth-form-tab--active' : ''}`}
          onClick={() => { setMode('signin'); setError(null); }}
        >
          Sign in
        </button>
        <button
          type="button"
          className={`auth-form-tab ${mode === 'signup' ? 'auth-form-tab--active' : ''}`}
          onClick={() => { setMode('signup'); setError(null); }}
        >
          Create account
        </button>
      </div>

      <label className="auth-form-field">
        <span className="label-text">Email</span>
        <input
          className="search-input"
          type="email"
          autoComplete="email"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          placeholder="you@example.com"
        />
      </label>

      <label className="auth-form-field">
        <span className="label-text">Password</span>
        <input
          className="search-input"
          type="password"
          autoComplete={mode === 'signin' ? 'current-password' : 'new-password'}
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          placeholder="••••••••"
          onKeyDown={(e) => {
            if (e.key === 'Enter') void handleEmailAuth();
          }}
        />
      </label>

      {error && (
        <p className="auth-form-error" role="alert">
          {error}
        </p>
      )}
      {message && <p className="auth-form-message">{message}</p>}

      <button
        type="button"
        className="primary-button auth-form-submit"
        disabled={busy}
        onClick={() => void handleEmailAuth()}
      >
        {busy ? (
          <Loader2 size={16} className="auth-form-spin" />
        ) : mode === 'signin' ? (
          <LogIn size={16} />
        ) : (
          <UserPlus size={16} />
        )}
        {busy ? 'Please wait…' : mode === 'signin' ? 'Sign in' : 'Create account'}
      </button>

      <div className="auth-form-divider">
        <span>or</span>
      </div>

      <button
        type="button"
        className="auth-form-google"
        disabled={busy}
        onClick={() => void handleGoogle()}
      >
        <GoogleIcon />
        Continue with Google
      </button>
    </div>
  );
}

function GoogleIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden>
      <path
        fill="#4285F4"
        d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"
      />
      <path
        fill="#34A853"
        d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"
      />
      <path
        fill="#FBBC05"
        d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z"
      />
      <path
        fill="#EA4335"
        d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"
      />
    </svg>
  );
}
