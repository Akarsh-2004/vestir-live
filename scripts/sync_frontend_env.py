"""Copy Supabase/RevenueCat keys from vestir/.env into frontend/.env."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FE_ENV = ROOT / "sandbox_vestir_new_pipeline 2" / "frontend" / ".env"


def parse_env(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def main() -> None:
    merged = {**parse_env(ROOT / ".env"), **parse_env(ROOT / "vestir" / ".env")}

    anon = (
        merged.get("VITE_SUPABASE_ANON_KEY")
        or merged.get("VESTIR_INTEGRATION_ANON_PUBLIC")
        or merged.get("SUPABASE_ANON_KEY")
    )
    url = (
        merged.get("VITE_SUPABASE_URL")
        or merged.get("SUPABASE_URL")
        or "https://lpmmverqtixejgbgcvkk.supabase.co"
    )
    rc = (
        merged.get("VITE_REVENUECAT_WEB_KEY")
        or merged.get("REVENUECAT_WEB_KEY")
        or merged.get("REVENUECAT_API_KEY")
        or ""
    )

    lines = [
        "# Render backend + Supabase auth (local frontend dev)",
        "VITE_BACKEND_URL=https://vestir-app.onrender.com",
        f"VITE_SUPABASE_URL={url}",
    ]
    if anon:
        lines.append(f"VITE_SUPABASE_ANON_KEY={anon}")
    else:
        lines.append(
            "# VITE_SUPABASE_ANON_KEY=  # Supabase Dashboard -> Settings -> API -> anon public"
        )
    lines.extend(
        [
            "VITE_SUPABASE_STORAGE_BUCKET=wardrobe",
            "VITE_AUTH_REDIRECT_URL=http://127.0.0.1:5188",
        ]
    )
    if rc:
        lines.append(f"VITE_REVENUECAT_WEB_KEY={rc}")
    lines.append("VITE_REVENUECAT_ENTITLEMENT_ID=Vestir Pro")

    FE_ENV.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Updated {FE_ENV}")
    print(f"  anon_key_set={bool(anon)}")
    print(f"  revenuecat_set={bool(rc)}")


if __name__ == "__main__":
    main()
