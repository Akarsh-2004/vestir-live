import { Loader2 } from 'lucide-react';
import { motion } from 'framer-motion';
import { useAuth } from '../../hooks/useAuth';
import { AuthForm } from './AuthForm';
import './auth.css';

export function AuthScreen() {
  const { loading, configured } = useAuth();

  if (!configured) {
    return (
      <div className="auth-screen">
        <p className="auth-screen-hint">Sign-in is not configured. Check frontend/.env and restart.</p>
      </div>
    );
  }

  if (loading) {
    return (
      <div className="auth-screen auth-screen--loading">
        <Loader2 size={28} className="auth-form-spin" />
        <p>Loading…</p>
      </div>
    );
  }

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
          <h1 className="auth-screen-title">Vestir</h1>
          <p className="auth-screen-tagline">Your wardrobe, organised</p>
        </div>

        <AuthForm variant="screen" />

        <p className="auth-screen-footer">
          Sign in with your Vestir account. An active subscription is required to use the app.
        </p>
      </div>
    </motion.div>
  );
}
