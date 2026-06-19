import { Camera, User } from 'lucide-react';
import type { UserProfile } from './constants';

interface ProfilePanelProps {
  profile: UserProfile;
  onChange: (patch: Partial<UserProfile>) => void;
  onPhoto: (file: File) => void;
}

export function ProfilePanel({ profile, onChange, onPhoto }: ProfilePanelProps) {
  return (
    <div className="settings-card">
      <h3 className="settings-card-title">
        <User size={16} /> Profile
      </h3>

      <div className="settings-profile-row">
        <div className="settings-profile-avatar-wrap">
          {profile.photoUrl ? (
            <img src={profile.photoUrl} alt="" className="settings-profile-avatar" />
          ) : (
            <div className="settings-profile-avatar placeholder">
              <User size={28} />
            </div>
          )}
          <label className="settings-profile-camera" aria-label="Upload profile photo">
            <Camera size={14} />
            <input
              type="file"
              accept="image/*"
              hidden
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) onPhoto(file);
                e.target.value = '';
              }}
            />
          </label>
        </div>
        <div className="settings-profile-fields">
          <label className="settings-field-block">
            <span className="label-text">Display name</span>
            <input
              className="search-input"
              value={profile.name}
              onChange={(e) => onChange({ name: e.target.value })}
              placeholder="Your name"
            />
          </label>
        </div>
      </div>

      <label className="settings-field-block">
        <span className="label-text">Height</span>
        <input
          className="search-input"
          value={profile.height}
          onChange={(e) => onChange({ height: e.target.value })}
          placeholder="e.g. 175 cm"
        />
      </label>
      <label className="settings-field-block">
        <span className="label-text">Weight</span>
        <input
          className="search-input"
          value={profile.weight}
          onChange={(e) => onChange({ weight: e.target.value })}
          placeholder="e.g. 70 kg"
        />
      </label>
    </div>
  );
}
