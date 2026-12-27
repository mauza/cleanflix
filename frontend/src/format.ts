import type { AudioHit, Job, JobStage, ProfanityCategory, VisualCategory } from "./types";

export const SCENE_LABELS: Record<VisualCategory, { label: string; hint: string }> = {
  explicit_nudity: { label: "Nudity", hint: "Bare breasts, buttocks or genitals" },
  partial_nudity: { label: "Partial nudity", hint: "Lingerie, or nudity hidden by sheets or shadow" },
  sex_explicit: { label: "Sex", hint: "Sex shown on screen, even under covers" },
  sex_implied: { label: "Implied sex", hint: "Bedroom scenes where it is clear what happens" },
  kissing_passionate: { label: "Making out", hint: "Long, intense kissing" },
  gore_violence: { label: "Gore", hint: "" },
  false_positive: { label: "Nothing found", hint: "" },
};

export const WORD_LABELS: Record<ProfanityCategory, { label: string; hint: string }> = {
  f_word: { label: "F-words", hint: "In every form" },
  s_word: { label: "S-words", hint: "In every form" },
  slur: { label: "Slurs", hint: "Hateful names for groups of people" },
  blasphemy: { label: "God's name in vain", hint: "“Oh my God”, “Jesus!”. Real prayer is kept" },
  sexual_language: { label: "Sexual language", hint: "Crude words for bodies and sex" },
  mild: { label: "Mild swearing", hint: "Damn, hell, ass, crap" },
  custom: { label: "Your own words", hint: "" },
};

export const STAGES: { key: JobStage; label: string }[] = [
  { key: "copy", label: "Copying from the server" },
  { key: "check", label: "Checking picture and sound" },
  { key: "make", label: "Making the clean copy" },
  { key: "send", label: "Sending to Plex" },
];

export const isRunning = (job: Job) => ["detecting", "rendering", "publishing"].includes(job.status);
export const isWaiting = (job: Job) => ["queued", "waiting_gpu"].includes(job.status);
export const isActive = (job: Job) => isRunning(job) || isWaiting(job);

export function stageOf(job: Job): JobStage {
  const started = STAGES.filter((s) => job.stage_started[s.key]);
  return started.length ? started[started.length - 1].key : "copy";
}

export const count = (n: number, noun: string) => `${n || "No"} ${noun}${n === 1 ? "" : "s"}`;

export function timecode(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const two = (n: number) => String(n).padStart(2, "0");
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h ? `${h}:${two(m)}:${two(s % 60)}` : `${m}:${two(s % 60)}`;
}

export function runtime(sec?: number | null): string {
  if (!sec) return "";
  const mins = Math.round(sec / 60);
  return mins < 60 ? `${mins} min` : `${Math.floor(mins / 60)} h ${mins % 60} min`;
}

export function about(sec: number): string {
  if (sec < 60) return "under a minute";
  return `about ${runtime(sec)}`;
}

export function ago(iso: string): string {
  const mins = Math.max(0, Math.round((Date.now() - new Date(iso).getTime()) / 60000));
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins} min ago`;
  if (mins < 24 * 60) return `${Math.floor(mins / 60)} h ago`;
  const days = Math.floor(mins / 1440);
  return days === 1 ? "yesterday" : `${days} days ago`;
}

export function episodeCode(season?: number | null, episode?: number | null): string {
  return `S${season ?? 0} E${episode ?? 0}`;
}

/** "f**k": readable enough to judge, without printing it on a screen the kids may see. */
export function maskWord(text: string): string {
  return text.replace(/[\p{L}\p{N}]{3,}/gu, (w) => w[0] + "*".repeat(w.length - 2) + w[w.length - 1]);
}

/** Matches the terms as whole words ("ass" leaves "class" alone), also when a phrase runs over a line break. */
function whole(terms: string[]): string {
  const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/\s+/g, "\\s+"));
  return `(?<!\\p{L})(?:${escaped.join("|")})(?!\\p{L})`;
}

/** Masks every swear that was found in the film, wherever it stands in a text. */
export function masker(all: AudioHit[]): (text: string) => string {
  const terms = [...new Set(all.flatMap((h) => [h.matched_term, h.word]))].sort((a, b) => b.length - a.length);
  // The strongest two in any compound
  const swears = new RegExp(`${whole(terms)}|\\p{L}*(?:fuck|shit)\\p{L}*`, "giu");
  return (text) => (terms.length ? text.replace(swears, maskWord) : text);
}

/** Split a line around the hit's own word, masking that word and every other swear. */
export function maskedLine(hit: AudioHit, mask: (text: string) => string) {
  const text = hit.context_text;
  // The context is centred on the hit, so with repeats the middle occurrence is the one meant
  const spots = [...text.matchAll(new RegExp(whole([hit.word]), "giu"))];
  if (!spots.length) return { before: mask(text), word: text ? "" : maskWord(hit.word), after: "" };
  const middle = (text.length - hit.word.length) / 2;
  const spot = spots.reduce((best, s) => (Math.abs(s.index - middle) < Math.abs(best.index - middle) ? s : best));
  return {
    before: mask(text.slice(0, spot.index)),
    word: maskWord(spot[0]),
    after: mask(text.slice(spot.index + spot[0].length)),
  };
}
