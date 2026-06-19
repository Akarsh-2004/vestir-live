import { useState } from 'react';
import { ArrowLeft, GripVertical, Plus, Save, Trash2 } from 'lucide-react';
import { motion } from 'framer-motion';
import { useUserSettings } from '../../hooks/useUserSettings';
import type { Wardrobe } from './types';
import { ProfilePanel } from './ProfilePanel';
import { SizeMeasurementsPanel } from './SizeMeasurementsPanel';
import { ThemePicker } from './ThemePicker';
import { AuthPanel } from './AuthPanel';
import './settings.css';

interface SettingsScreenProps {
  wardrobes: Wardrobe[];
  onBack: () => void;
  onAddWardrobe: (name: string) => void;
  onDeleteWardrobe: (id: string) => void;
  onRenameWardrobe: (id: string, name: string) => void;
}

export function SettingsScreen({
  wardrobes,
  onBack,
  onAddWardrobe,
  onDeleteWardrobe,
  onRenameWardrobe,
}: SettingsScreenProps) {
  const [newName, setNewName] = useState('');
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editValue, setEditValue] = useState('');

  const {
    profile,
    measurements,
    savedFlash,
    filledMeasurementCount,
    setTheme,
    updateProfile,
    updateMeasurement,
    uploadPhoto,
  } = useUserSettings();

  const startRename = (wardrobe: Wardrobe) => {
    setEditingId(wardrobe.id);
    setEditValue(wardrobe.name);
  };

  const commitRename = (id: string) => {
    onRenameWardrobe(id, editValue);
    setEditingId(null);
    setEditValue('');
  };

  const handlePhoto = (file: File) => {
    void uploadPhoto(file);
  };

  return (
    <motion.section
      className="settings-screen"
      initial={{ opacity: 0, x: 16 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ duration: 0.25 }}
    >
      <header className="settings-top">
        <button type="button" className="icon-button" onClick={onBack} aria-label="Back">
          <ArrowLeft size={18} />
        </button>
        <h1 className="settings-title">Settings</h1>
        {savedFlash ? (
          <span className="settings-saved-badge" aria-live="polite">
            <Save size={14} /> Saved
          </span>
        ) : (
          <span className="settings-top-spacer" />
        )}
      </header>

      <div className="settings-scroll">
        <section className="settings-section">
          <h2 className="settings-section-title">Wardrobes</h2>
          <div className="settings-list">
            {wardrobes.map((wardrobe) => (
              <div className="settings-row" key={wardrobe.id}>
                <span className="settings-grip" aria-hidden>
                  <GripVertical size={14} />
                </span>
                {editingId === wardrobe.id ? (
                  <input
                    className="settings-rename-input"
                    value={editValue}
                    autoFocus
                    onChange={(e) => setEditValue(e.target.value)}
                    onBlur={() => commitRename(wardrobe.id)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') commitRename(wardrobe.id);
                      if (e.key === 'Escape') setEditingId(null);
                    }}
                  />
                ) : (
                  <button
                    type="button"
                    className="settings-row-name"
                    onClick={() => startRename(wardrobe)}
                  >
                    {wardrobe.name}
                  </button>
                )}
                <button
                  type="button"
                  className="icon-button settings-delete"
                  disabled={wardrobes.length <= 1}
                  aria-label={`Delete ${wardrobe.name}`}
                  onClick={() => onDeleteWardrobe(wardrobe.id)}
                >
                  <Trash2 size={14} />
                </button>
              </div>
            ))}
          </div>
          <div className="settings-add-row">
            <input
              className="search-input"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              placeholder="New wardrobe name"
              onKeyDown={(e) => {
                if (e.key === 'Enter' && newName.trim()) {
                  onAddWardrobe(newName.trim());
                  setNewName('');
                }
              }}
            />
            <button
              type="button"
              className="primary-button settings-add-btn"
              onClick={() => {
                if (!newName.trim()) return;
                onAddWardrobe(newName.trim());
                setNewName('');
              }}
            >
              <Plus size={14} />
              Add wardrobe
            </button>
          </div>
        </section>

        <section className="settings-section">
          <ThemePicker active={profile.preferences.theme} onChange={setTheme} />
        </section>

        <section className="settings-section">
          <h2 className="settings-section-title">Size &amp; fit</h2>
          <div className="settings-card settings-card-flush">
            <SizeMeasurementsPanel
              measurements={measurements}
              filledCount={filledMeasurementCount}
              onUpdate={updateMeasurement}
            />
          </div>
        </section>

        <section className="settings-section">
          <ProfilePanel profile={profile} onChange={updateProfile} onPhoto={handlePhoto} />
        </section>

        <section className="settings-section">
          <h2 className="settings-section-title">Account</h2>
          <AuthPanel />
        </section>

        <section className="settings-section">
          <h2 className="settings-section-title">Preferences</h2>
          <div className="settings-card settings-pref-row">
            <span className="body-text">Weekly outfit suggestions</span>
            <span className="coming-soon-badge">Coming soon</span>
          </div>
        </section>

        <section className="settings-section">
          <h2 className="settings-section-title">Privacy</h2>
          <p className="settings-privacy">
            Vestir processes your photos to catalogue clothing and extract attributes. Images are
            stored locally on this device during development. Review our privacy policy before
            sharing sensitive photos.
          </p>
          <button type="button" className="settings-link" disabled>
            Privacy policy
          </button>
        </section>

        <section className="settings-section">
          <h2 className="settings-section-title">App</h2>
          <div className="settings-card">
            <button type="button" className="settings-link-row" disabled>
              Rate Vestir
            </button>
            <button type="button" className="settings-link-row" disabled>
              Share Vestir
            </button>
          </div>
          <p className="settings-version">Vestir · v0.1.0</p>
        </section>
      </div>
    </motion.section>
  );
}

