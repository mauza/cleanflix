import type { AudioAction, ProfanityCategory, VisualCategory } from "../types";

export interface CategoryMeta {
  label: string;
  hint: string;
}

export const VISUAL_META: Record<VisualCategory, CategoryMeta> = {
  explicit_nudity: {
    label: "Explicit Nudity",
    hint: "Snips full nudity cleanly along camera shot cuts.",
  },
  partial_nudity: {
    label: "Partial Nudity",
    hint: "Brief revealing moments or silhouettes.",
  },
  sex_explicit: {
    label: "Explicit Intimacy",
    hint: "Graphic romantic or sexual scenes.",
  },
  sex_implied: {
    label: "Implied Intimacy",
    hint: "Suggestive bedroom scenes without explicit visuals.",
  },
  kissing_passionate: {
    label: "Passionate Kissing",
    hint: "Extended make-out scenes (most families keep these).",
  },
  gore_violence: {
    label: "Graphic Violence",
    hint: "Heavy gore or intensely graphic injury shots.",
  },
  false_positive: {
    label: "False Positive",
    hint: "Reviewed and cleared by AI or your overrides.",
  },
};

export const AUDIO_META: Record<ProfanityCategory, CategoryMeta> = {
  f_word: {
    label: "F-Words",
    hint: "Strong profanity and variants.",
  },
  s_word: {
    label: "S-Words",
    hint: "Coarse expletives.",
  },
  slur: {
    label: "Slurs",
    hint: "Derogatory or hateful epithets.",
  },
  blasphemy: {
    label: "Blasphemy & Deity",
    hint: "Irreverent uses (LLM keeps genuine prayers or worship).",
  },
  sexual_language: {
    label: "Crude & Sexual",
    hint: "Explicit anatomy or crude jokes.",
  },
  mild: {
    label: "Mild Language",
    hint: "Damn, hell, ass, bitch — often fine for older kids.",
  },
  custom: {
    label: "Soap-Bar List",
    hint: "Your personal always-hush words below.",
  },
};

export const AUDIO_ACTION_OPTIONS: Array<{ value: AudioAction; label: string; short: string }> = [
  { value: "mute_vocal", label: "Hush Vocals", short: "Keeps soundtrack" },
  { value: "mute_center", label: "Center Mute", short: "5.1 dialogue ch." },
  { value: "mute_hard", label: "Full Hush", short: "Soft fade silence" },
  { value: "keep", label: "Keep", short: "Leave untouched" },
];

export function fmtTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  return h > 0
    ? `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`
    : `${m}:${String(r).padStart(2, "0")}`;
}

export function fmtDuration(sec?: number | null): string {
  if (!sec || sec <= 0) return "";
  const mins = Math.round(sec / 60);
  if (mins < 60) return `${mins}m`;
  const h = Math.floor(mins / 60);
  const m = mins % 60;
  return m > 0 ? `${h}h ${m}m` : `${h}h`;
}

export function fmtRelativeTime(iso: string): string {
  const t = new Date(iso).getTime();
  if (Number.isNaN(t)) return "";
  const diffSec = Math.max(0, Math.round((Date.now() - t) / 1000));
  if (diffSec < 60) return "just now";
  const mins = Math.floor(diffSec / 60);
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  const days = Math.floor(hrs / 24);
  return `${days}d ago`;
}

export function cinemaGreeting(name?: string | null): { headline: string; subline: string } {
  const hr = new Date().getHours();
  const who = name && name !== "Local" ? `, ${name}` : "";
  if (hr < 12) {
    return {
      headline: `Morning matinee${who}`,
      subline: "Queue up a feature now and it'll be crisp and family-ready by tonight.",
    };
  }
  if (hr < 17) {
    return {
      headline: `Afternoon screening room${who}`,
      subline: "Pick a film or series from your Plex shelf to polish for couch time.",
    };
  }
  if (hr < 21) {
    return {
      headline: `Ready for movie night${who}?`,
      subline: "Popcorn stays warm while CleanFlix quietly minds the awkward bits.",
    };
  }
  return {
    headline: `Late-night projection booth${who}`,
    subline: "Overnight GPU runs keep the reel spinning while the house sleeps.",
  };
}

export function jobStatusMeta(status: string): {
  label: string;
  tone: "ok" | "accent" | "warn" | "danger" | "subtle";
  active: boolean;
} {
  switch (status) {
    case "queued":
      return { label: "In the Rack", tone: "subtle", active: true };
    case "waiting_gpu":
      return { label: "Waiting for Booth", tone: "warn", active: true };
    case "detecting":
      return { label: "Screening Reel", tone: "accent", active: true };
    case "rendering":
      return { label: "Splicing Clean Cut", tone: "accent", active: true };
    case "publishing":
      return { label: "Shelving to Plex", tone: "accent", active: true };
    case "completed":
      return { label: "Ready to Watch", tone: "ok", active: false };
    case "failed":
      return { label: "Reel Snagged", tone: "danger", active: false };
    case "cancelled":
      return { label: "Pulled from Queue", tone: "subtle", active: false };
    default:
      return { label: status, tone: "subtle", active: false };
  }
}

const POSTER_THEMES = [
  { bg: "#2b211a", accent: "#e8a838", ink: "#f7ead5" }, // Marquee Gold
  { bg: "#261b1e", accent: "#df6b5f", ink: "#fae6e2" }, // Velvet Curtain
  { bg: "#1b2622", accent: "#5bc798", ink: "#e3f5ec" }, // Classic Ticket
  { bg: "#22202b", accent: "#c79a63", ink: "#f2ece2" }, // Midnight Brass
  { bg: "#2a2018", accent: "#d98245", ink: "#f9ebdd" }, // Amber Reel
  { bg: "#1c2429", accent: "#7db5b8", ink: "#e4f0f1" }, // Matinee Teal
];

export function posterPalette(seed: string) {
  let hash = 0;
  for (let i = 0; i < seed.length; i++) {
    hash = (hash * 31 + seed.charCodeAt(i)) | 0;
  }
  return POSTER_THEMES[Math.abs(hash) % POSTER_THEMES.length];
}
