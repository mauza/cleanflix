import { useEffect, useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  Heart,
  Plus,
  Save,
  Shield,
  Sliders,
  Sparkles,
  Trash2,
  VolumeX,
  X,
} from "lucide-react";
import { AUDIO_ACTION_OPTIONS, AUDIO_META, VISUAL_META } from "../lib/format";
import type {
  AudioAction,
  FilterProfile,
  ProfanityCategory,
  VisualAction,
  VisualCategory,
} from "../types";

interface HouseRulesViewProps {
  profiles: FilterProfile[];
  activeProfileId: string;
  onSelectProfile: (id: string) => void;
  onSaveProfile: (profile: FilterProfile) => Promise<void>;
  onCreateProfile: (profile: FilterProfile) => Promise<void>;
  onDeleteProfile: (profileId: string) => Promise<void>;
}

const VISUAL_KEYS: VisualCategory[] = [
  "explicit_nudity",
  "partial_nudity",
  "sex_explicit",
  "sex_implied",
  "kissing_passionate",
  "gore_violence",
];

const AUDIO_KEYS: ProfanityCategory[] = [
  "f_word",
  "s_word",
  "slur",
  "blasphemy",
  "sexual_language",
  "mild",
  "custom",
];

function applyPreset(
  base: FilterProfile,
  preset: "family" | "matinee" | "language_only"
): FilterProfile {
  if (preset === "family") {
    return {
      ...base,
      visual_rules: {
        explicit_nudity: "skip",
        partial_nudity: "skip",
        sex_explicit: "skip",
        sex_implied: "skip",
        kissing_passionate: "keep",
        gore_violence: "keep",
        false_positive: "keep",
      },
      audio_rules: {
        f_word: "mute_vocal",
        s_word: "mute_vocal",
        slur: "mute_vocal",
        blasphemy: "mute_vocal",
        sexual_language: "mute_vocal",
        mild: "keep",
        custom: "mute_vocal",
      },
    };
  }
  if (preset === "matinee") {
    return {
      ...base,
      visual_rules: {
        explicit_nudity: "skip",
        partial_nudity: "skip",
        sex_explicit: "skip",
        sex_implied: "skip",
        kissing_passionate: "skip",
        gore_violence: "skip",
        false_positive: "keep",
      },
      audio_rules: {
        f_word: "mute_vocal",
        s_word: "mute_vocal",
        slur: "mute_vocal",
        blasphemy: "mute_vocal",
        sexual_language: "mute_vocal",
        mild: "mute_vocal",
        custom: "mute_vocal",
      },
    };
  }
  return {
    ...base,
    visual_rules: {
      explicit_nudity: "keep",
      partial_nudity: "keep",
      sex_explicit: "keep",
      sex_implied: "keep",
      kissing_passionate: "keep",
      gore_violence: "keep",
      false_positive: "keep",
    },
    audio_rules: {
      f_word: "mute_vocal",
      s_word: "mute_vocal",
      slur: "mute_vocal",
      blasphemy: "keep",
      sexual_language: "mute_vocal",
      mild: "keep",
      custom: "mute_vocal",
    },
  };
}

function WordTagInput({
  words,
  variant,
  placeholder,
  onChange,
}: {
  words: string[];
  variant: "block" | "allow";
  placeholder: string;
  onChange: (next: string[]) => void;
}) {
  const [input, setInput] = useState("");

  function commitWord(raw: string) {
    const cleaned = raw
      .split(",")
      .map((w) => w.trim().toLowerCase())
      .filter(Boolean);
    if (cleaned.length === 0) return;
    const merged = Array.from(new Set([...words, ...cleaned]));
    onChange(merged);
    setInput("");
  }

  return (
    <div className="tag-box">
      {words.map((w) => (
        <span key={w} className={`word-tag ${variant}`}>
          {w}
          <button
            type="button"
            onClick={() => onChange(words.filter((item) => item !== w))}
            aria-label={`Remove ${w}`}
          >
            <X size={12} />
          </button>
        </span>
      ))}
      <input
        className="tag-input"
        value={input}
        placeholder={words.length === 0 ? placeholder : "Add another…"}
        onChange={(e) => setInput(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === ",") {
            e.preventDefault();
            commitWord(input);
          } else if (e.key === "Backspace" && !input && words.length > 0) {
            onChange(words.slice(0, -1));
          }
        }}
        onBlur={() => commitWord(input)}
      />
    </div>
  );
}

export function HouseRulesView({
  profiles,
  activeProfileId,
  onSelectProfile,
  onSaveProfile,
  onCreateProfile,
  onDeleteProfile,
}: HouseRulesViewProps) {
  const current = profiles.find((p) => p.id === activeProfileId) ?? profiles[0] ?? null;
  const [draft, setDraft] = useState<FilterProfile | null>(current);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [creating, setCreating] = useState(false);
  const [newName, setNewName] = useState("");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    setDraft(current);
  }, [current?.id, current]);

  if (!draft || !current) return null;

  const isDirty = JSON.stringify(draft) !== JSON.stringify(current);

  async function handleSave() {
    if (!draft) return;
    setSaving(true);
    try {
      await onSaveProfile(draft);
    } finally {
      setSaving(false);
    }
  }

  async function handleCreate() {
    const trimmed = newName.trim();
    if (!trimmed || !draft) return;
    const slug =
      trimmed
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-|-$/g, "") || `profile-${Date.now()}`;
    const created: FilterProfile = {
      ...draft,
      id: profiles.some((p) => p.id === slug) ? `${slug}-${Date.now().toString().slice(-4)}` : slug,
      name: trimmed,
      description: `Custom house rules based on ${draft.name}.`,
    };
    setSaving(true);
    try {
      await onCreateProfile(created);
      setNewName("");
      setCreating(false);
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="stack-lg animate-in">
      {/* Header + Profile Selector */}
      <div className="profile-bar">
        <div>
          <h1 style={{ fontSize: "1.65rem" }}>House Rules</h1>
          <p className="secondary-ink small" style={{ marginTop: 4 }}>
            Pick what gets snipped or hushed. Tweaks apply on re-render in a couple minutes — zero
            GPU rescan needed.
          </p>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          {isDirty && <span className="pill pill-warn">Unsaved edits</span>}
          <button
            className={`btn ${isDirty ? "btn-primary" : ""}`}
            onClick={handleSave}
            disabled={saving || !isDirty}
          >
            <Save size={14} /> {isDirty ? "Save House Rules" : "All Saved"}
          </button>
        </div>
      </div>

      {/* Profile Switcher Bar */}
      <div className="profile-bar">
        <div className="profile-pills">
          {profiles.map((p) => (
            <button
              key={p.id}
              className={`chip ${p.id === draft.id ? "active" : ""}`}
              onClick={() => onSelectProfile(p.id)}
            >
              {p.name}
            </button>
          ))}

          {!creating ? (
            <button className="btn btn-sm" onClick={() => setCreating(true)}>
              <Plus size={14} /> New Profile
            </button>
          ) : (
            <div style={{ display: "inline-flex", gap: 6, alignItems: "center" }}>
              <input
                className="input"
                style={{ padding: "5px 10px", width: 170 }}
                placeholder="e.g. Kids Weekend"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") handleCreate();
                  if (e.key === "Escape") setCreating(false);
                }}
                autoFocus
              />
              <button className="btn btn-primary btn-sm" onClick={handleCreate} disabled={!newName.trim()}>
                Create
              </button>
              <button className="btn btn-ghost btn-sm" onClick={() => setCreating(false)}>
                <X size={14} />
              </button>
            </div>
          )}
        </div>

        {draft.id !== "default" && (
          <button
            className="btn btn-danger-soft btn-sm"
            onClick={() => onDeleteProfile(draft.id)}
          >
            <Trash2 size={13} /> Delete Profile
          </button>
        )}
      </div>

      {/* Quick-Start Mood Presets */}
      <div className="stack-sm">
        <span className="small muted" style={{ fontWeight: 600 }}>
          Quick-start templates (adjusts toggles below before you save):
        </span>
        <div className="preset-grid">
          <button className="preset-btn" onClick={() => setDraft(applyPreset(draft, "family"))}>
            <span className="preset-title">
              <Sparkles size={15} style={{ color: "var(--accent)" }} /> Family Movie Night
            </span>
            <span className="small muted">
              Snips nudity &amp; intimacy; vocal-hushes strong profanity; keeps kissing &amp; mild
              words.
            </span>
          </button>

          <button className="preset-btn" onClick={() => setDraft(applyPreset(draft, "matinee"))}>
            <span className="preset-title">
              <Shield size={15} style={{ color: "var(--ok)" }} /> Strict Matinee
            </span>
            <span className="small muted">
              Snips all intimacy, kissing, and graphic violence; hushes every language tier.
            </span>
          </button>

          <button
            className="preset-btn"
            onClick={() => setDraft(applyPreset(draft, "language_only"))}
          >
            <span className="preset-title">
              <Heart size={15} style={{ color: "var(--snip)" }} /> Just Language
            </span>
            <span className="small muted">
              Leaves the picture uncut while gently vocal-hushing F/S words and crude dialogue.
            </span>
          </button>
        </div>
      </div>

      {/* Two-Column Visual + Audio Rules */}
      <div className="rules-columns">
        {/* Visual Cuts */}
        <div className="surface stack-sm">
          <div>
            <h2 style={{ fontSize: "1.2rem" }}>Picture Track</h2>
            <p className="muted small" style={{ marginTop: 3 }}>
              Visual cuts snap to camera shot edges with smooth audio crossfades.
            </p>
          </div>

          <div>
            {VISUAL_KEYS.map((cat) => {
              const val = draft.visual_rules[cat] ?? "keep";
              const meta = VISUAL_META[cat];
              return (
                <div key={cat} className="rule-item">
                  <div className="rule-copy">
                    <div className="rule-title">{meta.label}</div>
                    <div className="rule-hint">{meta.hint}</div>
                  </div>
                  <div className="rule-seg" role="group" aria-label={meta.label}>
                    {(["skip", "keep"] as VisualAction[]).map((action) => (
                      <button
                        key={action}
                        type="button"
                        className={
                          val === action ? (action === "skip" ? "active-snip" : "active-keep") : ""
                        }
                        onClick={() =>
                          setDraft({
                            ...draft,
                            visual_rules: { ...draft.visual_rules, [cat]: action },
                          })
                        }
                      >
                        {action === "skip" ? "Snip Scene" : "Keep"}
                      </button>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Audio Hush */}
        <div className="surface stack-sm">
          <div>
            <h2 style={{ fontSize: "1.2rem" }}>Dialogue Track</h2>
            <p className="muted small" style={{ marginTop: 3 }}>
              <VolumeX size={13} style={{ verticalAlign: "-2px", marginRight: 4 }} />
              <strong>Hush Vocals</strong> ducks only the voice so music &amp; sound effects roll
              right on.
            </p>
          </div>

          <div>
            {AUDIO_KEYS.map((cat) => {
              const val = draft.audio_rules[cat] ?? "keep";
              const meta = AUDIO_META[cat];
              return (
                <div key={cat} className="rule-item">
                  <div className="rule-copy">
                    <div className="rule-title">{meta.label}</div>
                    <div className="rule-hint">{meta.hint}</div>
                  </div>
                  <div className="rule-seg" role="group" aria-label={meta.label}>
                    {AUDIO_ACTION_OPTIONS.map((opt) => (
                      <button
                        key={opt.value}
                        type="button"
                        title={opt.short}
                        className={
                          val === opt.value
                            ? opt.value === "keep"
                              ? "active-keep"
                              : "active-hush"
                            : ""
                        }
                        onClick={() =>
                          setDraft({
                            ...draft,
                            audio_rules: { ...draft.audio_rules, [cat]: opt.value as AudioAction },
                          })
                        }
                      >
                        {opt.value === "mute_center" ? "Center" : opt.label}
                      </button>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Soap-Bar & Hall Pass Custom Word Lists */}
      <div className="rules-columns">
        <div className="surface tag-editor">
          <div>
            <h3 style={{ fontSize: "1.05rem" }}>Soap-Bar List (Always Hush)</h3>
            <p className="muted small" style={{ marginTop: 2 }}>
              Extra words to catch on top of the categories above. Press Enter to add.
            </p>
          </div>
          <WordTagInput
            words={draft.custom_block_words}
            variant="block"
            placeholder="e.g. crap, freaking, stupid"
            onChange={(next) => setDraft({ ...draft, custom_block_words: next })}
          />
        </div>

        <div className="surface tag-editor">
          <div>
            <h3 style={{ fontSize: "1.05rem" }}>Hall Pass List (Always Keep)</h3>
            <p className="muted small" style={{ marginTop: 2 }}>
              Words you never want muted in this profile, even if their tier is active.
            </p>
          </div>
          <WordTagInput
            words={draft.custom_allow_words}
            variant="allow"
            placeholder="e.g. hell, damn"
            onChange={(next) => setDraft({ ...draft, custom_allow_words: next })}
          />
        </div>
      </div>

      {/* Collapsible Projectionist Fine-Tuning */}
      <div className="surface">
        <button
          type="button"
          className="btn btn-ghost"
          style={{ width: "100%", justifyContent: "space-between", padding: "4px 2px" }}
          onClick={() => setShowAdvanced((v) => !v)}
        >
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <Sliders size={15} style={{ color: "var(--accent)" }} />
            <strong>Projectionist Fine-Tuning</strong>
            <span className="muted small">
              (padding, fade curves, subtitle scrubbing, confidence thresholds)
            </span>
          </span>
          {showAdvanced ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
        </button>

        {showAdvanced && (
          <div className="tuning-grid">
            <label className="field-label">
              <span>Profile Name</span>
              <input
                className="input"
                value={draft.name}
                onChange={(e) => setDraft({ ...draft, name: e.target.value })}
              />
            </label>

            <label className="field-label">
              <span>Mute Fade (ms)</span>
              <input
                className="input mono"
                type="number"
                min={0}
                max={250}
                value={draft.mute_fade_ms}
                onChange={(e) =>
                  setDraft({ ...draft, mute_fade_ms: Number(e.target.value) || 0 })
                }
              />
            </label>

            <label className="field-label">
              <span>Audio Crossfade on Cuts (ms)</span>
              <input
                className="input mono"
                type="number"
                min={0}
                max={1000}
                value={draft.audio_crossfade_ms}
                onChange={(e) =>
                  setDraft({ ...draft, audio_crossfade_ms: Number(e.target.value) || 0 })
                }
              />
            </label>

            <label className="field-label">
              <span>Merge Adjacent Cuts Within (s)</span>
              <input
                className="input mono"
                type="number"
                step={0.5}
                min={0}
                max={15}
                value={draft.merge_gap_sec}
                onChange={(e) =>
                  setDraft({ ...draft, merge_gap_sec: Number(e.target.value) || 0 })
                }
              />
            </label>

            <label className="field-label">
              <span>Min Visual Confidence (0–1)</span>
              <input
                className="input mono"
                type="number"
                step={0.05}
                min={0.1}
                max={0.99}
                value={draft.min_visual_confidence}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    min_visual_confidence: Math.min(0.99, Math.max(0.1, Number(e.target.value) || 0.6)),
                  })
                }
              />
            </label>

            <label className="field-label">
              <span>Scrub Subtitles (.srt)</span>
              <div style={{ paddingTop: 6 }}>
                <button
                  type="button"
                  className={`btn btn-sm ${draft.scrub_subtitles ? "btn-ok-soft" : ""}`}
                  onClick={() => setDraft({ ...draft, scrub_subtitles: !draft.scrub_subtitles })}
                >
                  {draft.scrub_subtitles ? "Scrubbing Enabled" : "Leave Subtitles Raw"}
                </button>
              </div>
            </label>
          </div>
        )}
      </div>
    </section>
  );
}
