import { MoreHorizontal, Search, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { api } from "../api";
import { count, isActive, isRunning } from "../format";
import { Link, mediaPath, navigate, showPath } from "../router";
import { errorText, useApp, useJobEnd, usePageTitle } from "../state";
import type { Job, Library as LibraryData, LibraryItem, Show } from "../types";
import { Bar, Dialog, Empty, Menu, Poster, Problem, Rows, Segmented, timeLeft } from "../ui";

type Tab = "movies" | "shows";
type Filter = "all" | "ready" | "checked";

// Kept between visits so that going back from a film lands on the same place in the list
const view = { tab: "movies" as Tab, search: "", filter: "all" as Filter, shown: 0 };
let movies: LibraryData | null = null;
let shows: Show[] | null = null;
const PAGE = 60;

export function Library() {
  usePageTitle("");
  const { jobs, refreshJobs, toast } = useApp();
  const [, redraw] = useState(0);
  const [problem, setProblem] = useState<string | null>(null);
  const [addingPath, setAddingPath] = useState(false);
  const set = (change: Partial<typeof view>) => {
    Object.assign(view, { shown: PAGE }, change);
    redraw((n) => n + 1);
  };

  const load = useCallback(async (tab: Tab) => {
    try {
      if (tab === "movies") movies = await api.movies();
      else shows = (await api.shows()).items;
      setProblem(null);
    } catch (e) {
      setProblem(errorText(e));
    }
    redraw((n) => n + 1);
  }, []);
  useEffect(() => {
    view.shown ||= PAGE;
    void load(view.tab);
  }, [load]);
  useJobEnd((j) => j.media_kind === "movie", () => void load("movies"));

  const { tab, search, filter } = view;
  useEffect(() => {
    if (!problem) return;
    const retry = window.setInterval(() => void load(tab), 15000);
    return () => window.clearInterval(retry);
  }, [problem, tab, load]);
  const words = search.toLowerCase().split(/\s+/).filter(Boolean);
  const matches = (title: string, year?: number | null) =>
    words.every((w) => `${title} ${year ?? ""}`.toLowerCase().includes(w));

  const films = (movies?.items ?? []).filter(
    (m) =>
      matches(m.title, m.year) &&
      (filter === "all" || (filter === "ready" ? m.clean_rating_key : m.has_manifest && !m.clean_rating_key))
  );
  const series = (shows ?? []).filter((s) => matches(s.title, s.year));
  const loading = !problem && (tab === "movies" ? !movies : !shows);
  const total = tab === "movies" ? films.length : series.length;
  const missing = problem && !(tab === "movies" ? movies : shows);
  const ready = (movies?.items ?? []).filter((m) => m.clean_rating_key);
  const running = jobs.filter(isRunning);
  const waiting = jobs.filter(isActive).length - running.length;

  async function queueCollection() {
    try {
      const { collection, found, queued } = await api.scanCollection("default");
      toast(
        queued
          ? `${count(queued, "title")} from “${collection}” added to the queue.`
          : found
            ? `Everything in “${collection}” is already checked or queued.`
            : `The “${collection}” collection in Plex is empty.`
      );
      await refreshJobs();
    } catch (e) {
      toast(errorText(e), "error");
    }
  }

  return (
    <>
      <h1 className="sr-only">Library</h1>
      <div className="library-tools">
        <label className="search">
          <Search aria-hidden="true" size={20} />
          <input
            type="search"
            placeholder={tab === "movies" ? "Search movies" : "Search TV shows"}
            aria-label={tab === "movies" ? "Search movies" : "Search TV shows"}
            value={search}
            onChange={(e) => set({ search: e.target.value })}
          />
          {search && (
            <button type="button" className="btn icon" aria-label="Clear search" onClick={() => set({ search: "" })}>
              <X size={18} />
            </button>
          )}
        </label>
        <Segmented
          label="Kind"
          value={tab}
          onChange={(t) => {
            set({ tab: t });
            void load(t);
          }}
          options={[
            { value: "movies", label: "Movies" },
            { value: "shows", label: "TV shows" },
          ]}
        />
        <Menu label="More ways to add" icon={<MoreHorizontal size={20} />}>
          <button className="menu-item" onClick={queueCollection}>
            Queue the “Clean Me” collection
          </button>
          <button className="menu-item" onClick={() => setAddingPath(true)}>
            Add a file by its path
          </button>
        </Menu>
      </div>

      {running.map((job) => (
        <Link key={job.id} href={mediaPath(job.media_id)} className="now-strip">
          <Poster path={job.thumb_path} width={80} />
          <span>
            <strong>{job.display_name}</strong>
            <span className="muted">
              {timeLeft(job)}
              {waiting > 0 && `, ${waiting} more waiting`}
            </span>
          </span>
          <Bar value={job.progress} label={`${job.display_name} progress`} />
        </Link>
      ))}

      {problem && (
        <Problem
          title="Could not load the library"
          action={
            <button className="btn" onClick={() => void load(tab)}>
              Try again
            </button>
          }
        >
          {problem} The page keeps trying.
        </Problem>
      )}

      {tab === "movies" && filter === "all" && !words.length && ready.length > 0 && (
        <section className="shelf" aria-labelledby="ready">
          <h2 id="ready">Ready to watch</h2>
          <ul>
            {ready.map((m) => (
              <li key={m.media_id}>
                <Link href={mediaPath(m.media_id)}>
                  <Poster path={m.thumb_path} width={240} />
                  <span className="title">{m.title}</span>
                </Link>
              </li>
            ))}
          </ul>
        </section>
      )}

      <div className="list-head" hidden={Boolean(missing)}>
        <h2>
          {loading ? "Loading" : tab === "movies" ? count(total, "movie") : count(total, "show")}
        </h2>
        {tab === "movies" && (
          <Segmented
            small
            label="Show"
            value={filter}
            onChange={(f) => set({ filter: f })}
            options={[
              { value: "all", label: "All" },
              { value: "ready", label: "Ready" },
              { value: "checked", label: "Only checked" },
            ]}
          />
        )}
      </div>

      {!loading && !problem && total === 0 && (
        <Empty title={search ? `Nothing matches “${search}”` : "Nothing here yet"}>
          {search
            ? "Try fewer words, or the other tab."
            : tab === "movies" && filter === "ready"
              ? "Films appear here once their clean copy is in Plex."
              : tab === "movies" && filter === "checked"
                ? "Films appear here when they have been checked and still need a clean copy."
                : "Plex has nothing in this library."}
        </Empty>
      )}

      <ul className="grid" aria-busy={loading}>
        {loading && <Rows count={18} className="poster-skeleton" />}
        {tab === "movies"
          ? films.slice(0, view.shown).map((m) => <FilmCard key={m.media_id} item={m} jobs={jobs} />)
          : series.slice(0, view.shown).map((s) => (
              <li key={s.rating_key}>
                <Link href={showPath(s.rating_key)}>
                  <Poster path={s.thumb_path} width={320} />
                  <span className="title">{s.title}</span>
                </Link>
                <span className="muted">{count(s.leaf_count, "episode")}</span>
              </li>
            ))}
      </ul>
      {view.shown < total && <More onSeen={() => set({ shown: view.shown + PAGE })} />}
      {addingPath && <AddFile onClose={() => setAddingPath(false)} />}
    </>
  );
}

function FilmCard({ item, jobs }: { item: LibraryItem; jobs: Job[] }) {
  const job = jobs.find((j) => j.media_id === item.media_id);
  return (
    <li>
      <Link href={mediaPath(item.media_id)}>
        <Poster path={item.thumb_path} width={320} />
        <span className="title">{item.title}</span>
      </Link>
      <span className="muted">{item.year}</span>
      <ItemStatus item={item} job={job} />
    </li>
  );
}

/** What is true of a film or episode right now, or the button to clean it. */
export function ItemStatus({ item, job }: { item: LibraryItem; job?: Job }) {
  const { refreshJobs, toast } = useApp();
  const [starting, setStarting] = useState(false);
  if (job && isActive(job)) {
    return <span className="status busy">{isRunning(job) ? `Cleaning, ${timeLeft(job)}` : "Waiting"}</span>;
  }
  if (item.clean_rating_key) return <span className="status ready">Ready</span>;
  if (job?.status === "failed") return <span className="status failed">Did not finish</span>;
  if (item.has_manifest) return <span className="status">Checked</span>;
  const name = item.episode_title ?? item.title;
  return (
    <button
      className="btn small"
      disabled={starting}
      aria-label={`Clean ${name}`}
      onClick={async () => {
        setStarting(true);
        try {
          await api.startJob({ plex_rating_key: item.plex_rating_key, profile_id: "default" });
          await refreshJobs();
          toast(`${name} is in the queue.`);
        } catch (e) {
          toast(errorText(e), "error");
        }
        setStarting(false);
      }}
    >
      Clean
    </button>
  );
}

function More({ onSeen }: { onSeen: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  const seen = useRef(onSeen);
  seen.current = onSeen;
  useEffect(() => {
    const o = new IntersectionObserver((e) => e.some((x) => x.isIntersecting) && seen.current(), {
      rootMargin: "1200px",
    });
    o.observe(ref.current!);
    return () => o.disconnect();
  });
  return <div ref={ref} />;
}

function AddFile({ onClose }: { onClose: () => void }) {
  const { refreshJobs } = useApp();
  const [problem, setProblem] = useState<string | null>(null);
  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const path = String(new FormData(e.currentTarget).get("path")).trim();
    try {
      const job = await api.startJob({ source_path: path, profile_id: "default" });
      await refreshJobs();
      navigate(mediaPath(job.media_id));
    } catch (err) {
      setProblem(errorText(err));
    }
  }
  return (
    <Dialog title="Add a file by its path" onClose={onClose}>
      <form onSubmit={submit}>
        <label className="field">
          <span>Path on the media server</span>
          <input name="path" required placeholder="/path/to/film.mkv" autoComplete="off" autoFocus />
        </label>
        {problem && <Problem title="Could not add this file">{problem}</Problem>}
        <div className="actions end">
          <button type="button" className="btn" onClick={(e) => e.currentTarget.closest("dialog")?.close()}>
            Cancel
          </button>
          <button className="btn primary">Clean this file</button>
        </div>
      </form>
    </Dialog>
  );
}
