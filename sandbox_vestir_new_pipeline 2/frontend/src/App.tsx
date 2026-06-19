import { useEffect, useMemo, useState } from 'react';
import { ArrowLeft, Loader2 } from 'lucide-react';
import { AuthScreen } from './features/auth/AuthScreen';
import { SubscriptionScreen } from './features/subscription/SubscriptionScreen';
import { VestirAddonFlow } from './features/vestir-addon/VestirAddonFlow';
import { SettingsScreen } from './features/settings/SettingsScreen';
import { ItemDetailView } from './features/wardrobe/ItemDetailView';
import { WardrobeHome } from './features/wardrobe/WardrobeHome';
import { FinishMyFitScreen } from './features/finish-my-fit/FinishMyFitScreen';
import { useWardrobes } from './hooks/useWardrobes';
import type { WardrobeItem } from './features/wardrobe/types';
import {
  loadSavedOutfits,
  makeSavedOutfit,
  persistSavedOutfits,
  type DraftSavedOutfit,
  type SavedOutfit,
} from './features/wardrobe/outfitsStorage';
import { apiFetch } from './lib/api';
import { useAuth } from './hooks/useAuth';
import { isSupabaseConfigured } from './lib/supabase';
import { usePaywall } from './hooks/usePaywall';
import { shouldSkipAuthDev } from './lib/dev';

type Screen = 'home' | 'item-detail' | 'add-capture' | 'settings' | 'finish-my-fit';

function App() {
  const [screen, setScreen] = useState<Screen>('home');
  const [selectedItemId, setSelectedItemId] = useState<string | null>(null);
  const [lockedItemId, setLockedItemId] = useState<string | null>(null);
  const [wardrobe, setWardrobe] = useState<WardrobeItem[]>([]);
  const { user: authUser, loading: authLoading, signOut } = useAuth();

  const {
    wardrobes,
    activeWardrobeId,
    setActiveWardrobeId,
    addWardrobe,
    deleteWardrobe,
    renameWardrobe,
  } = useWardrobes();

  const [savedOutfits, setSavedOutfits] = useState<SavedOutfit[]>([]);
  const [pendingUploadFiles, setPendingUploadFiles] = useState<File[]>([]);
  const [autoStartLiveScan, setAutoStartLiveScan] = useState(false);

  const {
    config: billingConfig,
    subscribed,
    loading: subscriptionLoading,
    checkoutLoading,
    restoreLoading,
    error: subscriptionError,
    needsSubscription,
    skipGate: skipSubscriptionGate,
    revenueCatWebReady,
    startCheckout,
    restorePurchases,
  } = usePaywall(authUser?.id);

  const skipAuthDev = shouldSkipAuthDev();

  const needsAuth = !skipAuthDev && isSupabaseConfigured() && !authLoading && !authUser;
  const gateLoading = !skipAuthDev && (authLoading || (Boolean(authUser) && subscriptionLoading));
  const canUseApp =
    skipAuthDev
    || (
      Boolean(authUser)
      && !subscriptionLoading
      && (skipSubscriptionGate || subscribed)
    );

  const activeWardrobeName = useMemo(
    () => wardrobes.find((w) => w.id === activeWardrobeId)?.name ?? 'Main closet',
    [wardrobes, activeWardrobeId],
  );

  const selectedItem = useMemo(
    () => wardrobe.find((i) => i.id === selectedItemId),
    [wardrobe, selectedItemId],
  );

  const loadWardrobe = async () => {
    await apiFetch('/api/bridge/seed-gemini-cache', { method: 'POST' }).catch(() => null);
    const qs = activeWardrobeId ? `?wardrobe_id=${encodeURIComponent(activeWardrobeId)}` : '';
    const res = await apiFetch(`/api/wardrobe${qs}`);
    if (!res.ok) return;
    const data = await res.json();
    setWardrobe(data.items || []);
  };

  useEffect(() => {
    if (!authUser?.id) {
      setSavedOutfits([]);
      return;
    }
    setSavedOutfits(loadSavedOutfits(authUser.id));
  }, [authUser?.id]);

  useEffect(() => {
    if (!canUseApp) return;
    loadWardrobe();
  }, [canUseApp, activeWardrobeId]);

  useEffect(() => {
    if (!authUser?.id) return;
    persistSavedOutfits(savedOutfits, authUser.id);
  }, [savedOutfits, authUser?.id]);

  const openItemDetail = (itemId: string) => {
    setSelectedItemId(itemId);
    setScreen('item-detail');
  };

  const openFinishMyFit = async (itemId: string) => {
    await loadWardrobe();
    setLockedItemId(itemId);
    setScreen('finish-my-fit');
  };

  const deleteItem = async (itemId: string) => {
    const res = await apiFetch(`/api/wardrobe/${itemId}`, { method: 'DELETE' });
    if (res.ok) {
      await loadWardrobe();
    }
  };

  const saveOutfit = (draft: DraftSavedOutfit) => {
    const next = makeSavedOutfit(draft);
    setSavedOutfits((prev) => [next, ...prev].slice(0, 80));
  };

  const deleteOutfit = (outfitId: string) => {
    setSavedOutfits((prev) => prev.filter((o) => o.id !== outfitId));
  };

  if (!isSupabaseConfigured() && !skipAuthDev) {
    return (
      <main className="vestir-app">
        <div className="auth-screen">
          <p className="auth-screen-hint">Supabase is not configured. Add keys to frontend/.env and restart.</p>
        </div>
      </main>
    );
  }

  if (gateLoading) {
    return (
      <main className="vestir-app">
        <div className="auth-screen auth-screen--loading">
          <Loader2 size={28} className="auth-form-spin" />
          <p>Loading…</p>
        </div>
      </main>
    );
  }

  if (needsAuth) {
    return (
      <main className="vestir-app">
        <AuthScreen />
      </main>
    );
  }

  if (authUser && !skipSubscriptionGate && needsSubscription) {
    return (
      <main className="vestir-app">
        <SubscriptionScreen
          config={billingConfig}
          loading={subscriptionLoading}
          checkoutLoading={checkoutLoading}
          restoreLoading={restoreLoading}
          error={subscriptionError}
          userEmail={authUser.email}
          webBillingReady={revenueCatWebReady}
          onSubscribe={() => void startCheckout()}
          onRestore={() => void restorePurchases()}
          onSignOut={() => void signOut()}
        />
      </main>
    );
  }

  return (
    <main className="vestir-app">
      {screen === 'home' && (
        <WardrobeHome
          items={wardrobe}
          outfits={savedOutfits}
          wardrobes={wardrobes}
          activeWardrobeId={activeWardrobeId}
          onSelectWardrobe={setActiveWardrobeId}
          onSelectItem={openItemDetail}
          onDeleteOutfit={deleteOutfit}
          onAddPhotos={(files) => {
            setPendingUploadFiles(files ?? []);
            setAutoStartLiveScan(false);
            setScreen('add-capture');
          }}
          onStartLiveScan={() => {
            setPendingUploadFiles([]);
            setAutoStartLiveScan(true);
            setScreen('add-capture');
          }}
          onOpenSettings={() => setScreen('settings')}
        />
      )}

      {screen === 'settings' && (
        <SettingsScreen
          wardrobes={wardrobes}
          onBack={() => setScreen('home')}
          onAddWardrobe={addWardrobe}
          onDeleteWardrobe={deleteWardrobe}
          onRenameWardrobe={renameWardrobe}
        />
      )}

      {screen === 'item-detail' && selectedItemId && (
        <ItemDetailView
          itemId={selectedItemId}
          fallbackItem={selectedItem}
          wardrobeName={activeWardrobeName}
          onBack={() => {
            setScreen('home');
            setSelectedItemId(null);
          }}
          onDelete={deleteItem}
          onItemUpdated={() => void loadWardrobe()}
          onFinishMyFit={(itemId) => openFinishMyFit(itemId)}
        />
      )}

      {screen === 'finish-my-fit' && lockedItemId && (
        <FinishMyFitScreen
          lockedItemId={lockedItemId}
          closetItems={wardrobe}
          onSaveOutfit={saveOutfit}
          onBack={() => {
            void loadWardrobe();
            setScreen('item-detail');
            setLockedItemId(null);
          }}
        />
      )}

      {screen === 'add-capture' && (
        <div className="capture-overlay">
          <header className="capture-overlay-header">
            <button
              type="button"
              className="icon-button"
              onClick={() => {
                setPendingUploadFiles([]);
                setAutoStartLiveScan(false);
                setScreen('home');
              }}
              aria-label="Back to wardrobe"
            >
              <ArrowLeft size={18} />
            </button>
            <span className="wordmark capture-title">Add items</span>
            <span className="capture-header-spacer" aria-hidden />
          </header>
          <div className="capture-overlay-body">
            <VestirAddonFlow
              wardrobeId={activeWardrobeId}
              initialFiles={pendingUploadFiles}
              autoStartLiveScan={autoStartLiveScan}
              onComplete={() => loadWardrobe()}
              onOpenWardrobe={() => {
                loadWardrobe();
                setPendingUploadFiles([]);
                setAutoStartLiveScan(false);
                setScreen('home');
              }}
            />
          </div>
        </div>
      )}
    </main>
  );
}

export default App;
