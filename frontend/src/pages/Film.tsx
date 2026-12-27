import { ArrowLeft, ChevronDown, Eye, EyeOff, Minus, MoreHorizontal, Pause, Play, Plus } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api, clipUrl, plexUrl, thumbnailUrl } from "../api";
import {
  SCENE_LABELS,
  WORD_LABELS,
  about,
  count,
  episodeCode,
  isActive,
  isRunning,
  maskWord,
  maskedLine,
  masker,
  runtime,
  timecode,
} from "../format";
import { navigate } from "../router";
import { errorText, useApp, useJobEnd, usePageTitle } from "../state";
import type { AudioHit, FilmDetails, Job, UserOverride, VisualInterval } from "../types";
import { Bar, Empty, Failure, Menu, Poster, Problem, Rows, Segmented, Steps, timeLeft } from "../ui";

type Action = "keep" | "filter";
type State = Action | "in-scene";
type Filter = "all" | Action;

interface Scene {
  ids: string[];
  start: number;
  end: number;
  parts: VisualInterval[];
  state: Action;
  trimmed: boolean;
}

export function FilmPage({ mediaId }: { mediaId: string }) {
  const { jobs, profiles, refreshJobs, toast } = useApp();
  const [film, setFilm] = useState<FilmDetails | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [profileId, setProfileId] = useState<string | null>(null);
  const [filter, setFilter] = useState<Filter>("all");
  const [showWords, setShowWords] = useState(false);
  const [busy, setBusy] = useState(false);
  // Changes made here, until the server has them all
  const [edits, setEdits] = useState<UserOverride[] | null>(null);
  const saves = useRef({ chain: Promise.resolve(), waiting: 0 });

  const load = useCallback(async () => {
    try {
      const next = await api.film(mediaId, profileId ?? "default");
      const published = next.manifest?.published?.profile_id;
      if (!profileId && published && published !== "default") return setProfileId(published);
      if (saves.current.waiting) return;
      setFilm(next);
      setEdits(null);
      setProblem(null);
    } catch (e) {
      setProblem(errorText(e));
    }
  }, [mediaId, profileId]);
  useEffect(() => void load(), [load]);
  useJobEnd((j) => j.media_id === mediaId, () => void load());

  const media = film?.media;
  const isEpisode = media?.kind === "episode";
  const name = !media
    ? ""
    : isEpisode
      ? `${media.show_title ?? media.title} ${episodeCode(media.season_number, media.episode_number)}`
      : media.title;
  usePageTitle(name);

  const manifest = film?.manifest;
  const overrides = edits ?? manifest?.overrides ?? [];
  const job = jobs.find((j) => j.media_id === mediaId && isActive(j));
  const last = jobs.find((j) => j.media_id === mediaId) ?? film?.jobs[0];
  const mask = useMemo(() => masker(manifest?.audio_hits ?? []), [manifest]);
  const { scenes, cleared, hits } = useMemo(() => review(film, overrides), [film, overrides]);

  function save(changes: UserOverride[]) {
    if (!manifest) return;
    const ids = new Set(changes.map((c) => c.target_id));
    const next = [...overrides.filter((o) => !ids.has(o.target_id)), ...changes];
    setEdits(next);
    saves.current.waiting += 1;
    saves.current.chain = saves.current.chain
      .then(() => api.saveOverrides(mediaId, manifest.created_at, next))
      .then(
        () => {
          saves.current.waiting -= 1;
        },
        (e) => {
          saves.current.waiting -= 1;
          setEdits(null);
          toast(`Your change was not saved. ${errorText(e)}`, "error");
        }
      )
      .then(() => (saves.current.waiting ? undefined : load()));
  }
  const override = (id: string, type: "audio" | "visual", change: Partial<UserOverride>): UserOverride => ({
    target_id: id,
    target_type: type,
    ...overrides.find((o) => o.target_id === id),
    ...change,
  });
  const setWords = (list: AudioHit[], action: Action) =>
    save(list.map((h) => override(h.id, "audio", { force_action: action })));
  const setScene = (scene: Scene, change: Partial<UserOverride>) =>
    save(scene.ids.map((id) => override(id, "visual", change)));

  async function start(jobType: Job["job_type"]) {
    setBusy(true);
    try {
      await saves.current.chain;
      await api.startJob({
        media_id: mediaId,
        plex_rating_key: media?.plex_rating_key,
        job_type: jobType,
        profile_id: profileId ?? "default",
      });
      await refreshJobs();
    } catch (e) {
      toast(errorText(e), "error");
    }
    setBusy(false);
  }
  async function run(what: () => Promise<unknown>) {
    setBusy(true);
    try {
      await what();
    } catch (e) {
      toast(errorText(e), "error");
    }
    await refreshJobs();
    setBusy(false);
  }
  async function downloadEditList() {
    const blob = new Blob([JSON.stringify(await api.editList(mediaId), null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${name} edit list.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  if (!film || !media) {
    return problem ? (
      <Problem title="Could not open this film" action={<button className="btn" onClick={load}>Try again</button>}>
        {problem}
      </Problem>
    ) : (
      <>
        <span className="back" />
        <div className="film-head" aria-busy="true">
          <span className="poster skeleton" />
          <div>
            <Rows count={3} className="line-skeleton" />
          </div>
        </div>
      </>
    );
  }

  const plan = film.plan;
  const watchUrl = film.clean_rating_key && film.plex_server_id && plexUrl(film.plex_server_id, film.clean_rating_key);
  const outOfDate = Boolean(watchUrl && film.pending_changes);
  const failed = !job && last?.status === "failed" ? last : null;
  const removed = scenes.filter((s) => s.state === "filter").length;
  const totals = plan && `${count(plan.total_muted_count, "word")} muted and ${count(removed, "scene")} removed`.toLowerCase();
  const shorter = plan && plan.total_removed_sec >= 1 ? `, ${runtimeShort(plan.total_removed_sec)} shorter` : "";
  const visible = <T extends { state: State }>(list: T[]) =>
    list.filter((x) => filter === "all" || (x.state === "keep") === (filter === "keep"));
  const shownScenes = visible(scenes);
  const shownHits = visible(hits);

  let status: ReactNode;
  let primary: ReactNode;
  if (job) {
    status = isRunning(job) ? `Cleaning now, ${timeLeft(job)}.` : job.status === "waiting_gpu" ? job.stage_message : `In the queue, ${timeLeft(job)}.`;
  } else if (watchUrl) {
    status = outOfDate
      ? "A clean copy is in Plex, without your latest changes."
      : film.pending_changes === null
        ? "A clean copy is in Plex. It is an older one, so the list below may not match it exactly."
        : `The clean copy is in Plex: ${totals}${shorter}.`;
    primary = (
      <a className={outOfDate ? "btn" : "btn primary"} href={watchUrl} target="_blank" rel="noreferrer">
        <Play aria-hidden="true" size={18} fill="currentColor" /> Watch in Plex
      </a>
    );
  } else if (manifest) {
    status = `Checked, but there is no clean copy in Plex yet. It would have ${totals}${shorter}.`;
    primary = (
      <button className="btn primary" disabled={busy} onClick={() => start("render_only")}>
        Make the clean copy
      </button>
    );
  } else {
    status = `Not checked yet. Cleaning it takes ${about(film.estimate_sec.full)}.`;
    primary = (
      <button className="btn primary" disabled={busy} onClick={() => start("full")}>
        {isEpisode ? "Clean this episode" : "Clean this film"}
      </button>
    );
  }

  return (
    <>
      <button className="back" onClick={() => (window.history.length > 1 ? window.history.back() : navigate("/"))}>
        <ArrowLeft aria-hidden="true" size={18} /> Back
      </button>

      <header className="film-head">
        <Poster path={media.thumb_path} width={400} />
        <div>
          <h1>{name}</h1>
          <p className="muted">
            {[isEpisode ? media.title : null, media.year, runtime(media.duration_sec), media.content_rating]
              .filter(Boolean)
              .join(" · ")}
          </p>
          {(!failed || watchUrl) && <p className="film-status">{status}</p>}
          {failed && (
            <Failure
              job={failed}
              action={
                <button className="btn" disabled={busy} onClick={() => run(() => api.retryJob(failed.id))}>
                  Try again
                </button>
              }
            />
          )}
          {job && (
            <>
              {isRunning(job) && <Bar value={job.progress} label="Progress" />}
              {isRunning(job) && <Steps job={job} />}
              {job.status !== "publishing" && (
                <div className="actions">
                  <button className="btn" disabled={busy} onClick={() => run(() => api.cancelJob(job.id))}>
                    Cancel
                  </button>
                </div>
              )}
            </>
          )}
          {!job && (
            <div className="actions">
              {(!failed || watchUrl) && primary}
              {profiles.length > 1 && (
                <label className="select">
                  <span>Rules</span>
                  <select value={profileId ?? "default"} onChange={(e) => setProfileId(e.target.value)}>
                    {profiles.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              {manifest && (
                <Menu label="More" icon={<MoreHorizontal size={20} />}>
                  {watchUrl && (
                    <button className="menu-item" onClick={() => start("render_only")}>
                      Make the clean copy again
                    </button>
                  )}
                  <button className="menu-item" onClick={() => start("full")}>
                    Check again from scratch
                  </button>
                  <button className="menu-item" onClick={() => run(downloadEditList)}>
                    Download the edit list
                  </button>
                </Menu>
              )}
            </div>
          )}
        </div>
      </header>

      {manifest && plan && (
        <>
          {manifest.warnings.map((w) => (
            <Problem key={w} title={w} />
          ))}
          <Timeline duration={media.duration_sec ?? 0} scenes={scenes} hits={hits} />

          <div className="review-tools">
            <Segmented
              small
              label="Show"
              value={filter}
              onChange={setFilter}
              options={[
                { value: "all", label: "Everything found" },
                { value: "filter", label: "Taken out" },
                { value: "keep", label: "Kept" },
              ]}
            />
            <button className="btn small" aria-pressed={showWords} onClick={() => setShowWords(!showWords)}>
              {showWords ? <EyeOff aria-hidden="true" size={16} /> : <Eye aria-hidden="true" size={16} />}
              {showWords ? "Hide words" : "Spell out words"}
            </button>
          </div>

          <section aria-labelledby="scenes">
            <h2 id="scenes">Scenes</h2>
            {manifest.visual_scan_skipped && <p className="muted">The picture was not checked for this film.</p>}
            {!shownScenes.length && !manifest.visual_scan_skipped && (
              <p className="muted">{scenes.length ? "No scenes in this view." : "No nudity or sex was found."}</p>
            )}
            <ul className="rows">
              {shownScenes.map((s) => (
                <SceneRow key={s.ids[0]} scene={s} onChange={(change) => setScene(s, change)} />
              ))}
            </ul>
            {cleared.length > 0 && filter !== "filter" && (
              <details className="more">
                <summary>
                  <ChevronDown aria-hidden="true" size={18} />
                  {count(cleared.length, "moment")} looked at and found harmless
                </summary>
                <ul className="rows">
                  {cleared.map((s) => (
                    <SceneRow key={s.ids[0]} scene={s} onChange={(change) => setScene(s, change)} />
                  ))}
                </ul>
              </details>
            )}
          </section>

          <section aria-labelledby="words">
            <h2 id="words">Words</h2>
            {!shownHits.length && (
              <p className="muted">{hits.length ? "No words in this view." : "No swearing was found."}</p>
            )}
            <WordGroups
              hits={shownHits}
              mask={mask}
              spelled={showWords}
              afterClips={film.after_clips}
              onChange={setWords}
            />
          </section>
        </>
      )}
      {!manifest && !job && media.summary && <p className="summary">{media.summary}</p>}
      {manifest && !hits.length && !scenes.length && <Empty title="Nothing to take out">This one was already clean.</Empty>}

      {outOfDate && !job && (
        <div className="sticky-bar">
          <span>{count(film.pending_changes ?? 0, "change")} not in Plex yet</span>
          <button className="btn primary" disabled={busy} onClick={() => start("render_only")}>
            Update the clean copy
          </button>
        </div>
      )}
    </>
  );
}

const runtimeShort = (sec: number) => (sec < 90 ? `${Math.round(sec)} s` : `${Math.round(sec / 60)} min`);

/** Turn detections, rules and the user's own choices into what the page lists. */
function review(film: FilmDetails | null, overrides: UserOverride[]) {
  const { manifest, plan } = film ?? {};
  if (!manifest || !plan) return { scenes: [], cleared: [], hits: [] };
  const choice = new Map(overrides.map((o) => [o.target_id, o]));
  const cut = new Set(plan.skip_intervals.flatMap((s) => s.source_ids));
  const muted = new Set(plan.mute_windows.flatMap((m) => m.source_ids));
  const inScene = (h: AudioHit) =>
    plan.skip_intervals.some((s) => h.start_sec >= s.start_sec && h.end_sec <= s.end_sec);

  const scenes: Scene[] = [];
  const cleared: Scene[] = [];
  for (const v of [...manifest.visual_intervals].sort((a, b) => a.start_sec - b.start_sec)) {
    const own = choice.get(v.id);
    const scene: Scene = {
      ids: [v.id],
      start: own?.start_sec ?? v.start_sec,
      end: own?.end_sec ?? v.end_sec,
      parts: [v],
      state: own?.force_action ?? (cut.has(v.id) ? "filter" : "keep"),
      trimmed: own?.start_sec != null || own?.end_sec != null,
    };
    const list = v.category === "false_positive" && scene.state === "keep" ? cleared : scenes;
    const prev = list[list.length - 1];
    // Two detectors often report the same moment: one row, one decision. Compared as detected, so that
    // adjusting a cut never joins it to its neighbour.
    if (prev && v.start_sec < Math.max(...prev.parts.map((p) => p.end_sec))) {
      prev.ids.push(v.id);
      prev.parts.push(v);
      prev.trimmed ||= scene.trimmed;
      if (scene.state === prev.state) {
        prev.start = Math.min(prev.start, scene.start);
        prev.end = Math.max(prev.end, scene.end);
      } else if (scene.state === "filter") {
        // Only part of the moment is removed: show that part
        prev.state = "filter";
        prev.start = scene.start;
        prev.end = scene.end;
      }
    } else list.push(scene);
  }
  const hits = manifest.audio_hits.map((h) => ({
    ...h,
    state: (inScene(h) ? "in-scene" : (choice.get(h.id)?.force_action ?? (muted.has(h.id) ? "filter" : "keep"))) as State,
  }));
  return { scenes, cleared, hits };
}

function Timeline(props: { duration: number; scenes: Scene[]; hits: (AudioHit & { state: State })[] }) {
  const { duration } = props;
  const cuts = props.scenes.filter((s) => s.state === "filter");
  const mutes = props.hits.filter((h) => h.state === "filter");
  if (!duration || !cuts.length && !mutes.length) return null;
  const at = (sec: number) => `${(100 * sec) / duration}%`;
  return (
    <figure className="timeline">
      <div aria-hidden="true">
        {mutes.map((h) => (
          <i key={h.id} data-kind="mute" style={{ left: at(h.start_sec) }} />
        ))}
        {cuts.map((s) => (
          <i key={s.ids[0]} data-kind="cut" style={{ left: at(s.start), width: at(s.end - s.start) }} />
        ))}
      </div>
      <figcaption>
        <span>0:00</span>
        <span className="legend" data-kind="cut">Removed</span>
        <span className="legend" data-kind="mute">Muted</span>
        <span>{timecode(duration)}</span>
      </figcaption>
    </figure>
  );
}

function SceneRow({ scene, onChange }: { scene: Scene; onChange: (change: Partial<UserOverride>) => void }) {
  const [adjusting, setAdjusting] = useState(false);
  const picture = scene.parts.find((p) => p.thumbnail_path)?.thumbnail_path;
  // The surest detection explains the scene best
  const reason = [...scene.parts].sort((a, b) => b.confidence - a.confidence).find((p) => p.vlm_description);
  const labels = [...new Set(scene.parts.map((p) => SCENE_LABELS[p.category].label))];
  const move = (edge: "start" | "end", by: number) => {
    const start = Math.max(0, scene.start + (edge === "start" ? by : 0));
    const end = scene.end + (edge === "end" ? by : 0);
    if (end - start >= 1) onChange({ force_action: "filter", start_sec: start, end_sec: end });
  };
  return (
    <li className="row scene">
      {picture ? <img src={thumbnailUrl(picture)} alt="Blurred still" loading="lazy" /> : <span className="no-still" />}
      <span className="row-main">
        <span className="title">{labels.join(", ")}</span>
        <span className="muted">
          {timecode(scene.start)} to {timecode(scene.end)} · {Math.round(scene.end - scene.start)} s
        </span>
        <span className="description">{reason?.vlm_description}</span>
      </span>
      <span className="row-actions">
        <Segmented
          small
          label={`${labels.join(", ")} at ${timecode(scene.start)}`}
          value={scene.state}
          onChange={(a) => onChange({ force_action: a })}
          options={[
            { value: "filter", label: "Remove", tone: "cut" },
            { value: "keep", label: "Keep" },
          ]}
        />
        {scene.state === "filter" && (
          <button className="btn small quiet" aria-expanded={adjusting} onClick={() => setAdjusting(!adjusting)}>
            Adjust the cut
          </button>
        )}
      </span>
      {adjusting && scene.state === "filter" && (
        <div className="trim">
          {(["start", "end"] as const).map((edge) => (
            <span key={edge}>
              {edge === "start" ? "Starts" : "Ends"}
              <button className="btn icon" aria-label={`${edge} 1 second earlier`} onClick={() => move(edge, -1)}>
                <Minus size={18} />
              </button>
              <output>{timecode(scene[edge])}</output>
              <button className="btn icon" aria-label={`${edge} 1 second later`} onClick={() => move(edge, 1)}>
                <Plus size={18} />
              </button>
            </span>
          ))}
          {scene.trimmed && (
            <button className="btn small quiet" onClick={() => onChange({ start_sec: null, end_sec: null })}>
              Undo
            </button>
          )}
        </div>
      )}
    </li>
  );
}

function WordGroups(props: {
  hits: (AudioHit & { state: State })[];
  mask: (text: string) => string;
  spelled: boolean;
  afterClips: Record<string, string>;
  onChange: (hits: AudioHit[], action: Action) => void;
}) {
  const groups = new Map<string, typeof props.hits>();
  for (const h of props.hits) groups.set(h.matched_term, [...(groups.get(h.matched_term) ?? []), h]);
  const sorted = [...groups].sort((a, b) => b[1].length - a[1].length);
  return (
    <ul className="rows">
      {sorted.map(([term, hits]) => (
        <WordGroup key={term} {...props} term={term} hits={hits} />
      ))}
    </ul>
  );
}

function WordGroup(props: {
  term: string;
  hits: (AudioHit & { state: State })[];
  mask: (text: string) => string;
  spelled: boolean;
  afterClips: Record<string, string>;
  onChange: (hits: AudioHit[], action: Action) => void;
}) {
  const { term, hits } = props;
  const [expanded, setExpanded] = useState(false);
  const open = hits.filter((h) => h.state !== "in-scene");
  const muted = open.filter((h) => h.state === "filter").length;
  const word = props.spelled ? term : maskWord(term);
  return (
    <li className="word-group">
      <button className="disclosure" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
        <ChevronDown aria-hidden="true" size={18} />
        <span className="row-main">
          <span className="title">{word}</span>
          <span className="muted">
            {WORD_LABELS[hits[0].category].label} · {count(hits.length, "time")}
            {muted > 0 && muted < open.length && ` · ${muted} muted, ${open.length - muted} kept`}
          </span>
        </span>
      </button>
      {open.length > 0 ? (
        <Segmented
          small
          label={`Every “${word}”`}
          value={muted === open.length ? "filter" : muted ? null : "keep"}
          onChange={(a) => props.onChange(open, a)}
          options={[
            { value: "filter", label: open.length > 1 ? "Mute all" : "Mute", tone: "mute" },
            { value: "keep", label: open.length > 1 ? "Keep all" : "Keep" },
          ]}
        />
      ) : (
        <span className="muted">Removed with the scene</span>
      )}
      {expanded && (
        <ul>
          {hits.map((h) => (
            <WordRow key={h.id} hit={h} {...props} />
          ))}
        </ul>
      )}
    </li>
  );
}

function WordRow(props: {
  hit: AudioHit & { state: State };
  mask: (text: string) => string;
  spelled: boolean;
  afterClips: Record<string, string>;
  onChange: (hits: AudioHit[], action: Action) => void;
}) {
  const { hit } = props;
  const line = props.spelled ? null : maskedLine(hit, props.mask);
  const after = props.afterClips[hit.id];
  return (
    <li className="word">
      <span className="num">{timecode(hit.start_sec)}</span>
      <span className="row-main">
        <span>
          {line ? (
            <>
              {line.before}
              <mark>{line.word}</mark>
              {line.after}
            </>
          ) : (
            hit.context_text || hit.word
          )}
        </span>
        {hit.llm_keep_reason && <span className="muted">Seems harmless: {props.spelled ? hit.llm_keep_reason : props.mask(hit.llm_keep_reason)}</span>}
      </span>
      <span className="row-actions">
        {hit.clip_path && <Listen label={after ? "Before" : "Listen"} src={clipUrl(hit.clip_path)} />}
        {after && <Listen label="After" src={clipUrl(after)} />}
        {hit.state === "in-scene" ? (
          <span className="muted">Removed with the scene</span>
        ) : (
          <Segmented
            small
            label={`At ${timecode(hit.start_sec)}`}
            value={hit.state}
            onChange={(a) => props.onChange([hit], a)}
            options={[
              { value: "filter", label: "Mute", tone: "mute" },
              { value: "keep", label: "Keep" },
            ]}
          />
        )}
      </span>
    </li>
  );
}

let playing: HTMLAudioElement | null = null;

function Listen({ label, src }: { label: string; src: string }) {
  const { toast } = useApp();
  const [on, setOn] = useState(false);
  const audio = useRef<HTMLAudioElement | null>(null);
  useEffect(() => () => audio.current?.pause(), []);
  return (
    <button
      className="btn small quiet"
      onClick={() => {
        if (on) return audio.current?.pause();
        playing?.pause();
        const a = new Audio(src);
        a.onpause = a.onended = () => setOn(false);
        a.play().then(
          () => setOn(true),
          () => toast("This clip is not available any more. Check the film again to make new ones.", "error")
        );
        audio.current = playing = a;
      }}
    >
      {on ? <Pause aria-hidden="true" size={14} fill="currentColor" /> : <Play aria-hidden="true" size={14} fill="currentColor" />}
      {label}
    </button>
  );
}
