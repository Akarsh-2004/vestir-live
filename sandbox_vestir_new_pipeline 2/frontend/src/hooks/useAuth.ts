import { useCallback, useEffect, useState } from 'react';
import type { Session, User } from '@supabase/supabase-js';
import { getAuthRedirectUrl, getSupabase, isSupabaseConfigured } from '../lib/supabase';
import { shouldSkipSubscriptionGate } from '../lib/billing';
import { isRevenueCatWebBillingConfigured, linkRevenueCatToUser } from '../lib/revenuecat';

export function useAuth() {
  const [user, setUser] = useState<User | null>(null);
  const [session, setSession] = useState<Session | null>(null);
  const [loading, setLoading] = useState(isSupabaseConfigured());

  useEffect(() => {
    const sb = getSupabase();
    if (!sb) {
      setLoading(false);
      return;
    }

    void sb.auth.getSession().then(({ data }) => {
      setSession(data.session);
      setUser(data.session?.user ?? null);
      setLoading(false);
      if (data.session?.user?.id && !shouldSkipSubscriptionGate() && isRevenueCatWebBillingConfigured()) {
        void linkRevenueCatToUser(data.session.user.id);
      }
    });

    const { data: sub } = sb.auth.onAuthStateChange((_event, nextSession) => {
      setSession(nextSession);
      setUser(nextSession?.user ?? null);
      setLoading(false);
      if (nextSession?.user?.id && !shouldSkipSubscriptionGate() && isRevenueCatWebBillingConfigured()) {
        void linkRevenueCatToUser(nextSession.user.id);
      }
    });

    return () => sub.subscription.unsubscribe();
  }, []);

  const signInWithEmail = useCallback(async (email: string, password: string) => {
    const sb = getSupabase();
    if (!sb) throw new Error('Supabase is not configured');
    const { error } = await sb.auth.signInWithPassword({ email, password });
    if (error) throw error;
  }, []);

  const signUpWithEmail = useCallback(async (email: string, password: string) => {
    const sb = getSupabase();
    if (!sb) throw new Error('Supabase is not configured');
    const { error } = await sb.auth.signUp({ email, password });
    if (error) throw error;
  }, []);

  const signInWithGoogle = useCallback(async () => {
    const sb = getSupabase();
    if (!sb) throw new Error('Supabase is not configured');
    const { data, error } = await sb.auth.signInWithOAuth({
      provider: 'google',
      options: {
        redirectTo: getAuthRedirectUrl(),
        queryParams: { prompt: 'select_account' },
      },
    });
    if (error) {
      const msg = error.message || '';
      if (msg.includes('not enabled') || msg.includes('Unsupported provider')) {
        throw new Error(
          'Google sign-in is not enabled in Supabase. Go to Authentication → Providers → Google and turn it ON.',
        );
      }
      throw error;
    }
    if (!data?.url) {
      throw new Error('Could not start Google sign-in.');
    }
  }, []);

  const signOut = useCallback(async () => {
    const sb = getSupabase();
    if (!sb) return;
    await sb.auth.signOut();
  }, []);

  return {
    configured: isSupabaseConfigured(),
    user,
    session,
    loading,
    signInWithEmail,
    signUpWithEmail,
    signInWithGoogle,
    signOut,
  };
}
