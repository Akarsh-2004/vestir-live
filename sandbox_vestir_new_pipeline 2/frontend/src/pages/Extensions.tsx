import { useState, useEffect } from 'react';
import {
  Settings, CloudSun, Ruler, User, Save, RefreshCw, Camera,
  Thermometer, Droplets, Wind,
} from 'lucide-react';

const THEMES = [
  { value: 'warm', label: 'Warm (Default)', color: '#c8a18a' },
  { value: 'cool', label: 'Cool', color: '#6b8cae' },
  { value: 'dark', label: 'Dark', color: '#2a2d35' },
  { value: 'vibrant', label: 'Vibrant', color: '#8c5c8c' },
  { value: 'nature', label: 'Nature', color: '#7a9c6a' },
  { value: 'ocean', label: 'Ocean', color: '#5a8a9c' },
] as const;

interface UserProfile {
  name: string;
  height: string;
  weight: string;
  photoUrl: string;
  preferences: {
    theme: string;
    geminiApiKey: string;
    backendUrl: string;
  };
}

interface WeatherData {
  temp: number;
  condition: string;
  humidity: number;
  wind: number;
  icon: string;
}

interface SizeMeasurement {
  label: string;
  value: string;
  unit: string;
}

const DEFAULT_PROFILE: UserProfile = {
  name: 'User',
  height: '',
  weight: '',
  photoUrl: '',
  preferences: {
    theme: 'light',
    geminiApiKey: '',
    backendUrl: 'http://127.0.0.1:8011',
  },
};

const DEFAULT_MEASUREMENTS: SizeMeasurement[] = [
  { label: 'Chest', value: '', unit: 'cm' },
  { label: 'Waist', value: '', unit: 'cm' },
  { label: 'Hips', value: '', unit: 'cm' },
  { label: 'Inseam', value: '', unit: 'cm' },
  { label: 'Shoulder', value: '', unit: 'cm' },
  { label: 'Sleeve', value: '', unit: 'cm' },
  { label: 'Neck', value: '', unit: 'cm' },
  { label: 'Height', value: '', unit: 'cm' },
];

export function SettingsPage() {
  const [profile, setProfile] = useState<UserProfile>(() => {
    const saved = localStorage.getItem('vestir_profile');
    return saved ? JSON.parse(saved) : DEFAULT_PROFILE;
  });
  const [saved, setSaved] = useState(false);

  const [measurements, setMeasurements] = useState<SizeMeasurement[]>(() => {
    try { return JSON.parse(localStorage.getItem('vestir_measurements') || '[]') as SizeMeasurement[]; }
    catch { return DEFAULT_MEASUREMENTS; }
  });

  useEffect(() => {
    localStorage.setItem('vestir_profile', JSON.stringify(profile));
  }, [profile]);

  useEffect(() => {
    localStorage.setItem('vestir_measurements', JSON.stringify(measurements));
  }, [measurements]);

  useEffect(() => {
    localStorage.setItem('vestir_theme', profile.preferences.theme);
  }, [profile.preferences.theme]);

  const save = () => {
    localStorage.setItem('vestir_profile', JSON.stringify(profile));
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  const updateMeasurement = (label: string, value: string) => {
    setMeasurements(prev => prev.map(m => m.label === label ? { ...m, value } : m));
  };

  return (
    <section className="screen-stack">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Settings</p>
          <h2>Preferences</h2>
        </div>
        <button className="secondary-button" onClick={save}>
          <Save size={16} /> {saved ? 'Saved!' : 'Save'}
        </button>
      </div>

      <div className="settings-card">
        <h3><Settings size={16} /> App Settings</h3>
        <div className="settings-field">
          <label>Theme</label>
          <div style={{display:'flex', gap:6, flexWrap:'wrap'}}>
            {THEMES.map(t => (
              <button key={t.value}
                onClick={() => setProfile({ ...profile, preferences: { ...profile.preferences, theme: t.value } })}
                style={{
                  width:32, height:32, borderRadius:'50%', border: profile.preferences.theme === t.value ? '3px solid var(--primary)' : '2px solid var(--border)',
                  background: t.color, cursor:'pointer', transition:'all 0.15s', flex:'0 0 auto'
                }}
                title={t.label}
              />
            ))}
          </div>
        </div>
        <div className="settings-field">
          <label>Backend URL</label>
          <input
            type="text" value={profile.preferences.backendUrl}
            onChange={e => setProfile({ ...profile, preferences: { ...profile.preferences, backendUrl: e.target.value } })}
          />
        </div>
        <div className="settings-field">
          <label>Gemini API Key</label>
          <input
            type="password" value={profile.preferences.geminiApiKey}
            onChange={e => setProfile({ ...profile, preferences: { ...profile.preferences, geminiApiKey: e.target.value } })}
            placeholder="Leave blank to use server env"
          />
        </div>
        <div className="settings-field">
          <label>Name</label>
          <input type="text" value={profile.name} onChange={e => setProfile({ ...profile, name: e.target.value })} />
        </div>
      </div>

      <div className="settings-card">
        <h3><Ruler size={16} /> Body Measurements</h3>
        {DEFAULT_MEASUREMENTS.slice(0, 3).map(m => (
          <div className="settings-field" key={m.label}>
            <label>{m.label} ({m.unit})</label>
            <input
              type="number" value={measurements.find(x => x.label === m.label)?.value || ''}
              onChange={e => updateMeasurement(m.label, e.target.value)}
              placeholder={`e.g. ${m.label === 'Chest' ? '96' : m.label === 'Waist' ? '81' : '99'}`}
            />
          </div>
        ))}
      </div>
    </section>
  );
}

export function WeatherPage() {
  const [weather, setWeather] = useState<WeatherData | null>(null);
  const [loading, setLoading] = useState(false);
  const [city] = useState(() => localStorage.getItem('vestir_city') || 'New York');
  const [error, setError] = useState('');

  const fetchWeather = async () => {
    setLoading(true);
    setError('');
    try {
      const resp = await fetch(
        `https://api.open-meteo.com/v1/forecast?latitude=40.71&longitude=-74.01&current=temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m`
      );
      if (!resp.ok) throw new Error('Weather fetch failed');
      const data = await resp.json();
      const current = data.current;
      if (!current) throw new Error('No weather data');
      const codes: Record<number, string> = {
        0: 'Clear', 1: 'Mainly Clear', 2: 'Partly Cloudy', 3: 'Overcast',
        45: 'Foggy', 48: 'Foggy', 51: 'Drizzle', 61: 'Rain', 71: 'Snow', 95: 'Thunderstorm',
      };
      setWeather({
        temp: current.temperature_2m,
        condition: codes[current.weather_code] || 'Unknown',
        humidity: current.relative_humidity_2m,
        wind: current.wind_speed_10m,
        icon: current.weather_code <= 2 ? 'sun' : current.weather_code <= 48 ? 'cloud' : current.weather_code <= 70 ? 'rain' : 'snow',
      });
      localStorage.setItem('vestir_city', city);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { fetchWeather(); }, []);

  const suggestions = weather ? getWeatherSuggestions(weather.condition) : [];

  return (
    <section className="screen-stack">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Weather</p>
          <h2>Outfit Suggestions</h2>
        </div>
        <button className="secondary-button" onClick={fetchWeather} disabled={loading}>
          <RefreshCw size={16} className={loading ? 'spin' : ''} /> Refresh
        </button>
      </div>

      {error && <div className="notice danger"><span>{error}</span></div>}

      {weather && (
        <div className="weather-card">
          <div className="weather-main">
            <CloudSun size={48} />
            <div>
              <span className="weather-temp">{weather.temp}°C</span>
              <span className="weather-condition">{weather.condition}</span>
            </div>
          </div>
          <div className="weather-details">
            <div><Thermometer size={14} /> Feels like {weather.temp}°</div>
            <div><Droplets size={14} /> {weather.humidity}%</div>
            <div><Wind size={14} /> {weather.wind} km/h</div>
          </div>
          <div className="weather-suggestions">
            <h3>Suggested Outfit</h3>
            <div className="suggestion-chips">
              {suggestions.map((s, i) => (
                <span key={i} className="chip">{s}</span>
              ))}
            </div>
          </div>
        </div>
      )}

      {!weather && !loading && (
        <div className="empty-card">
          <CloudSun size={28} />
          <h3>No weather data</h3>
          <p>Could not fetch weather. Check your connection.</p>
        </div>
      )}
    </section>
  );
}

function getWeatherSuggestions(condition: string): string[] {
  const hot = ['Light linen shirt', 'Cotton shorts', 'Sandals', 'Sun hat', 'Sunglasses'];
  const mild = ['T-shirt', 'Jeans', 'Light jacket', 'Sneakers', 'Hoodie'];
  const cold = ['Wool sweater', 'Puffer jacket', 'Boots', 'Beanie', 'Scarf', 'Thermal'];
  const rainy = ['Waterproof jacket', 'Rain boots', 'Quick-dry pants', 'Umbrella'];

  const c = condition.toLowerCase();
  if (c.includes('clear') || c.includes('sun')) return hot;
  if (c.includes('cloud') || c.includes('overcast')) return mild;
  if (c.includes('rain') || c.includes('drizzle') || c.includes('thunder')) return rainy;
  if (c.includes('snow') || c.includes('fog')) return cold;
  return mild;
}

export function SizeGraphPage() {
  const [measurements, setMeasurements] = useState<SizeMeasurement[]>(() => {
    try { return JSON.parse(localStorage.getItem('vestir_measurements') || '[]') as SizeMeasurement[]; }
    catch { return DEFAULT_MEASUREMENTS; }
  });

  const updateValue = (label: string, value: string) => {
    const next = measurements.map(m => m.label === label ? { ...m, value } : m);
    setMeasurements(next);
    localStorage.setItem('vestir_measurements', JSON.stringify(next));
  };

  const filled = measurements.filter(m => m.value).length;
  const total = measurements.length;

  return (
    <section className="screen-stack">
      <div className="section-heading">
        <div>
          <p className="eyebrow">Size Chart</p>
          <h2>Body Measurements</h2>
        </div>
        <span className="pill">{filled}/{total} filled</span>
      </div>

      <div className="size-visual">
        <div className="size-body">
          <div className="body-silhouette">
            <Ruler size={40} />
            <span>Enter your measurements for size recommendations</span>
          </div>
        </div>
      </div>

      <div className="size-grid">
        {measurements.map(m => (
          <div className="size-field" key={m.label}>
            <label>{m.label}</label>
            <div className="size-input-row">
              <input
                type="number" value={m.value} placeholder="--"
                onChange={e => updateValue(m.label, e.target.value)}
              />
              <span className="size-unit">{m.unit}</span>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

export function ProfilePage() {
  const [profile, setProfile] = useState<UserProfile>(() => {
    const saved = localStorage.getItem('vestir_profile');
    return saved ? JSON.parse(saved) : DEFAULT_PROFILE;
  });

  const handlePhoto = async (file: File) => {
    const reader = new FileReader();
    reader.onload = e => {
      const photoUrl = e.target?.result as string;
      const next = { ...profile, photoUrl };
      setProfile(next);
      localStorage.setItem('vestir_profile', JSON.stringify(next));
    };
    reader.readAsDataURL(file);
  };

  const measurements = (() => {
    try { return JSON.parse(localStorage.getItem('vestir_measurements') || '[]') as SizeMeasurement[]; }
    catch { return DEFAULT_MEASUREMENTS; }
  })();
  const wardrobeCount = parseInt(localStorage.getItem('vestir_wardrobe_count') || '0');

  return (
    <section className="screen-stack">
      <div className="profile-header">
        <div className="profile-avatar-wrapper">
          {profile.photoUrl ? (
            <img src={profile.photoUrl} alt={profile.name} className="profile-avatar" />
          ) : (
            <div className="profile-avatar-placeholder">
              <User size={32} />
            </div>
          )}
          <label className="profile-camera-btn">
            <Camera size={14} />
            <input type="file" accept="image/*" hidden onChange={e => e.target.files?.[0] && handlePhoto(e.target.files[0])} />
          </label>
        </div>
        <div className="profile-info">
          <h2>{profile.name}</h2>
          <p>Personal Wardrobe</p>
        </div>
      </div>

      <div className="profile-stats">
        <div className="stat-card">
          <strong>{wardrobeCount}</strong>
          <span>Items</span>
        </div>
        <div className="stat-card">
          <strong>{measurements.filter(m => m.value).length}</strong>
          <span>Measurements</span>
        </div>
        <div className="stat-card">
          <strong>{profile.preferences.geminiApiKey ? '✓' : '✗'}</strong>
          <span>AI Enabled</span>
        </div>
      </div>

      <div className="settings-card">
        <h3><User size={16} /> Personal Info</h3>
        <div className="settings-field">
          <label>Name</label>
          <input type="text" value={profile.name} onChange={e => {
            const next = { ...profile, name: e.target.value };
            setProfile(next);
            localStorage.setItem('vestir_profile', JSON.stringify(next));
          }} />
        </div>
        <div className="settings-field">
          <label>Height</label>
          <input type="text" value={profile.height} placeholder="e.g. 175 cm" onChange={e => {
            const next = { ...profile, height: e.target.value };
            setProfile(next);
            localStorage.setItem('vestir_profile', JSON.stringify(next));
          }} />
        </div>
        <div className="settings-field">
          <label>Weight</label>
          <input type="text" value={profile.weight} placeholder="e.g. 70 kg" onChange={e => {
            const next = { ...profile, weight: e.target.value };
            setProfile(next);
            localStorage.setItem('vestir_profile', JSON.stringify(next));
          }} />
        </div>
      </div>
    </section>
  );
}
