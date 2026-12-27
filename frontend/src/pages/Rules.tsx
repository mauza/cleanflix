import { ChevronDown, Plus, X } from "lucide-react";
import { useEffect, useState, type KeyboardEvent } from "react";
import { api } from "../api";
import { SCENE_LABELS, WORD_LABELS } from "../format";
import { errorText, useApp, usePageTitle } from "../state";
import type { AudioAction, FilterProfile, ProfanityCategory, VisualCategory } from "../types";
import { Dialog, Rows, Segmented } from "../ui";

// Gore is not detected and "nothing found" is not a choice, so neither is listed
const SCENES: VisualCategory[] = [
  "explicit_nudity",
  "partial_nudity",
  "sex_explicit",
  "sex_implied",
  "kissing_passionate",
];
const WORDS: ProfanityCategory[] = ["f_word", "s_word", "slur", "sexual_language", "blasphemy", "mild"];

const PRESETS: { name: string; hint: string; scenes: VisualCategory[]; words: ProfanityCategory[] }[] = [
  { name: "Strict", hint: "Takes out everything below", scenes: SCENES, words: WORDS },
  {
    name: "Family",
    hint: "Keeps kissing and mild swearing",
    scenes: SCENES.filter((c) => c !== "kissing_passionate"),
    words: WORDS.filter((c) => c !== "mild"),
  },
  {
    name: "Light",
    hint: "Only nudity, sex and the strongest words",
    scenes: ["explicit_nudity", "sex_explicit"],
    words: ["f_word", "slur", "sexual_language"],
  },
];

const muteStyle = (p: FilterProfile): AudioAction =>
  Object.values(p.audio_rules).includes("mute_hard") ? "mute_hard" : "mute_vocal";

const matches = (p: FilterProfile, preset: (typeof PRESETS)[number]) =>
  SCENES.every((c) => (p.visual_rules[c] === "skip") === preset.scenes.includes(c)) &&
  WORDS.every((c) => (p.audio_rules[c] !== "keep") === preset.words.includes(c));

// Unsaved changes stay while the user looks at another page
let unsaved: FilterProfile | null = null;

export function Rules() {
  usePageTitle("Rules");
  const { profiles, refreshProfiles, toast } = useApp();
  const [id, setId] = useState(unsaved?.id ?? "default");
  const saved = profiles.find((p) => p.id === id) ?? profiles[0];
  const [draft, setDraft] = useState(unsaved);
  const [dialog, setDialog] = useState<"new" | "delete" | null>(null);
  const [saving, setSaving] = useState(false);
  const p = draft ?? saved;
  const dirty = Boolean(draft && saved && JSON.stringify(draft) !== JSON.stringify(saved));
  useEffect(() => {
    unsaved = dirty ? draft : null;
  }, [dirty, draft]);

  useEffect(() => {
    if (!dirty) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  if (!p) {
    return (
      <>
        <h1>Rules</h1>
        <Rows count={6} className="row-skeleton" />
      </>
    );
  }
  const change = (c: Partial<FilterProfile>) => setDraft({ ...p, ...c });
  const style = muteStyle(p);
  const setWords = (words: ProfanityCategory[], action: AudioAction) => ({
    ...p.audio_rules,
    ...Object.fromEntries(words.map((c) => [c, action])),
  });

  async function save() {
    setSaving(true);
    try {
      await api.saveProfile(p);
      await refreshProfiles();
      setDraft(null);
      toast("Rules saved. Copies already in Plex stay as they are until you update them.");
    } catch (e) {
      toast(errorText(e), "error");
    }
    setSaving(false);
  }
  async function create(name: string) {
    try {
      const made = await api.createProfile({ ...p, id: crypto.randomUUID().slice(0, 8), name, description: "" });
      await refreshProfiles();
      setDraft(null);
      setId(made.id);
    } catch (e) {
      toast(errorText(e), "error");
    }
    setDialog(null);
  }
  async function remove() {
    try {
      await api.deleteProfile(p.id);
      setDraft(null);
      setId("default");
      await refreshProfiles();
    } catch (e) {
      toast(errorText(e), "error");
    }
    setDialog(null);
  }

  return (
    <>
      <div className="list-head">
        <h1>Rules</h1>
        <div className="actions">
          {profiles.length > 1 && (
            <label className="select">
              <span>Rule set</span>
              <select value={p.id} disabled={dirty} onChange={(e) => setId(e.target.value)}>
                {profiles.map((x) => (
                  <option key={x.id} value={x.id}>
                    {x.name}
                  </option>
                ))}
              </select>
            </label>
          )}
          <button className="btn" disabled={dirty} onClick={() => setDialog("new")}>
            <Plus aria-hidden="true" size={18} /> New rule set
          </button>
        </div>
      </div>
      <p className="lede">
        What gets taken out of a film unless you say otherwise on its own page.
        {profiles.length > 1 && p.id === "default" && " This rule set is used when you do not pick another."}
      </p>

      <fieldset className="presets">
        <legend>Start from</legend>
        {PRESETS.map((preset) => (
          <button
            key={preset.name}
            className="preset"
            aria-pressed={matches(p, preset)}
            onClick={() =>
              change({
                visual_rules: {
                  ...p.visual_rules,
                  ...Object.fromEntries(SCENES.map((c) => [c, preset.scenes.includes(c) ? "skip" : "keep"])),
                },
                audio_rules: {
                  ...setWords(WORDS, "keep"),
                  ...Object.fromEntries(preset.words.map((c) => [c, style])),
                },
              })
            }
          >
            <strong>{preset.name}</strong>
            <span>{preset.hint}</span>
          </button>
        ))}
      </fieldset>

      <section aria-labelledby="r-scenes">
        <h2 id="r-scenes">Scenes</h2>
        <ul className="rows">
          {SCENES.map((c) => (
            <li key={c} className="row">
              <span className="row-main">
                <span className="title">{SCENE_LABELS[c].label}</span>
                <span className="muted">{SCENE_LABELS[c].hint}</span>
              </span>
              <Segmented
                small
                label={SCENE_LABELS[c].label}
                value={p.visual_rules[c]}
                onChange={(a) => change({ visual_rules: { ...p.visual_rules, [c]: a } })}
                options={[
                  { value: "skip", label: "Remove", tone: "cut" },
                  { value: "keep", label: "Keep" },
                ]}
              />
            </li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="r-words">
        <h2 id="r-words">Words</h2>
        <ul className="rows">
          {WORDS.map((c) => (
            <li key={c} className="row">
              <span className="row-main">
                <span className="title">{WORD_LABELS[c].label}</span>
                <span className="muted">{WORD_LABELS[c].hint}</span>
              </span>
              <Segmented
                small
                label={WORD_LABELS[c].label}
                value={p.audio_rules[c] === "keep" ? "keep" : "mute"}
                onChange={(a) => change({ audio_rules: setWords([c], a === "keep" ? "keep" : style) })}
                options={[
                  { value: "mute", label: "Mute", tone: "mute" },
                  { value: "keep", label: "Keep" },
                ]}
              />
            </li>
          ))}
          <li className="row">
            <span className="row-main">
              <span className="title">When a word is muted</span>
              <span className="muted">
                {style === "mute_hard"
                  ? "All sound drops out for a moment"
                  : "Only the voice goes quiet. Music and effects keep playing"}
              </span>
            </span>
            <Segmented
              small
              label="When a word is muted"
              value={style}
              onChange={(a) => {
                const muted = (Object.keys(p.audio_rules) as ProfanityCategory[]).filter(
                  (c) => p.audio_rules[c] !== "keep"
                );
                change({ audio_rules: setWords(muted, a) });
              }}
              options={[
                { value: "mute_vocal", label: "Voice only" },
                { value: "mute_hard", label: "All sound" },
              ]}
            />
          </li>
          <li className="row">
            <span className="row-main">
              <span className="title">Subtitles</span>
              <span className="muted">Muted words can be blanked out there too</span>
            </span>
            <Segmented
              small
              label="Subtitles"
              value={p.scrub_subtitles ? "clean" : "keep"}
              onChange={(v) => change({ scrub_subtitles: v === "clean" })}
              options={[
                { value: "clean", label: "Clean" },
                { value: "keep", label: "Leave" },
              ]}
            />
          </li>
        </ul>
      </section>

      <section className="word-lists" aria-label="Your own words">
        <WordList
          title="Also mute"
          hint="Added words count for films checked from now on. To use them on an older film, check it again."
          words={p.custom_block_words}
          onChange={(w) => change({ custom_block_words: w })}
        />
        <WordList
          title="Never mute"
          hint="These stay in even when a rule above would mute them."
          words={p.custom_allow_words}
          onChange={(w) => change({ custom_allow_words: w })}
        />
      </section>

      <details className="more">
        <summary>
          <ChevronDown aria-hidden="true" size={18} />
          Fine tuning
        </summary>
        <div className="numbers">
          <NumberField label="Mute starts early by" unit="ms" value={p.mute_pad_before_ms} max={1000} step={10} onChange={(v) => change({ mute_pad_before_ms: v })} />
          <NumberField label="Mute ends late by" unit="ms" value={p.mute_pad_after_ms} max={1000} step={10} onChange={(v) => change({ mute_pad_after_ms: v })} />
          <NumberField label="Join scenes closer than" unit="s" value={p.merge_gap_sec} max={30} step={0.5} onChange={(v) => change({ merge_gap_sec: v })} />
          <NumberField label="Ignore words less certain than" unit="%" value={Math.round(p.min_audio_confidence * 100)} max={100} step={5} onChange={(v) => change({ min_audio_confidence: v / 100 })} />
          <NumberField label="Ignore scenes less certain than" unit="%" value={Math.round(p.min_visual_confidence * 100)} max={100} step={5} onChange={(v) => change({ min_visual_confidence: v / 100 })} />
        </div>
      </details>

      {p.id !== "default" && (
        <button className="btn danger" onClick={() => setDialog("delete")}>
          Delete this rule set
        </button>
      )}

      {dirty && (
        <div className="sticky-bar">
          <span>Unsaved changes</span>
          <button className="btn" onClick={() => setDraft(null)}>
            Discard
          </button>
          <button className="btn primary" disabled={saving} onClick={save}>
            Save rules
          </button>
        </div>
      )}

      {dialog === "new" && (
        <Dialog title="New rule set" onClose={() => setDialog(null)}>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void create(String(new FormData(e.currentTarget).get("name")).trim());
            }}
          >
            <label className="field">
              <span>Name</span>
              <input name="name" required placeholder="With the grandparents" autoComplete="off" autoFocus />
            </label>
            <p className="muted">It starts as a copy of “{p.name}”.</p>
            <div className="actions end">
              <button type="button" className="btn" onClick={() => setDialog(null)}>
                Cancel
              </button>
              <button className="btn primary">Create rule set</button>
            </div>
          </form>
        </Dialog>
      )}
      {dialog === "delete" && (
        <Dialog title={`Delete “${p.name}”?`} onClose={() => setDialog(null)}>
          <p>Clean copies made with it stay in Plex.</p>
          <div className="actions end">
            <button className="btn" onClick={() => setDialog(null)}>
              Keep it
            </button>
            <button className="btn danger" onClick={remove}>
              Delete rule set
            </button>
          </div>
        </Dialog>
      )}
    </>
  );
}

function WordList(props: { title: string; hint: string; words: string[]; onChange: (words: string[]) => void }) {
  const [text, setText] = useState("");
  const add = () => {
    const word = text.trim().toLowerCase();
    if (word && !props.words.includes(word)) props.onChange([...props.words, word]);
    setText("");
  };
  return (
    <div>
      <h3>{props.title}</h3>
      <p className="muted">{props.hint}</p>
      <div className="add-word">
        <input
          aria-label={`${props.title}: add a word`}
          placeholder="Add a word"
          autoComplete="off"
          autoCapitalize="none"
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e: KeyboardEvent) => e.key === "Enter" && add()}
        />
        <button className="btn" disabled={!text.trim()} onClick={add}>
          Add
        </button>
      </div>
      {props.words.length > 0 && (
        <ul className="chips">
          {props.words.map((w) => (
            <li key={w}>
              {w}
              <button aria-label={`Remove ${w}`} onClick={() => props.onChange(props.words.filter((x) => x !== w))}>
                <X size={16} />
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function NumberField(props: {
  label: string;
  unit: string;
  value: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}) {
  return (
    <label className="number">
      <span>{props.label}</span>
      <input
        type="number"
        inputMode="decimal"
        min={0}
        max={props.max}
        step={props.step}
        value={props.value}
        onChange={(e) =>
          Number.isFinite(e.target.valueAsNumber) &&
          props.onChange(Math.min(props.max, Math.max(0, e.target.valueAsNumber)))
        }
      />
      <span>{props.unit}</span>
    </label>
  );
}
