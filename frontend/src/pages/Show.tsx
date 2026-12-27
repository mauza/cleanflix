import { ArrowLeft } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { count, isActive, runtime } from "../format";
import { Link, mediaPath } from "../router";
import { errorText, useApp, useJobEnd, usePageTitle } from "../state";
import type { LibraryItem, Show } from "../types";
import { Dialog, Poster, Problem, Rows } from "../ui";
import { ItemStatus } from "./Library";

export function ShowPage({ showKey }: { showKey: string }) {
  const { jobs, refreshJobs, toast } = useApp();
  const [show, setShow] = useState<Show | null>(null);
  const [episodes, setEpisodes] = useState<LibraryItem[] | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [asking, setAsking] = useState<{ season?: number; todo: number } | null>(null);
  usePageTitle(show?.title ?? "TV show");

  const load = useCallback(async () => {
    try {
      const [list, eps] = await Promise.all([api.shows(), api.episodes(showKey)]);
      setShow(list.items.find((s) => s.rating_key === showKey) ?? null);
      setEpisodes(eps.items);
      setProblem(null);
    } catch (e) {
      setProblem(errorText(e));
    }
  }, [showKey]);
  useEffect(() => void load(), [load]);
  useJobEnd((j) => j.media_kind === "episode", () => void load());

  const seasons = [...new Set((episodes ?? []).map((e) => e.season_number ?? 0))].sort((a, b) => a - b);
  const jobOf = (e: LibraryItem) => jobs.find((j) => j.media_id === e.media_id);
  const todo = (list: LibraryItem[]) =>
    list.filter((e) => {
      const job = jobOf(e);
      return !e.clean_rating_key && !(job && isActive(job));
    }).length;

  async function start(season?: number) {
    setAsking(null);
    try {
      const { queued } = await api.startShow({ show_rating_key: showKey, season_number: season, profile_id: "default" });
      toast(`${count(queued, "episode")} added to the queue.`);
      await refreshJobs();
    } catch (e) {
      toast(errorText(e), "error");
    }
  }

  return (
    <>
      <Link href="/" className="back">
        <ArrowLeft aria-hidden="true" size={18} /> Library
      </Link>
      {problem && (
        <Problem title="Could not load this show" action={<button className="btn" onClick={load}>Try again</button>}>
          {problem}
        </Problem>
      )}
      <header className="film-head">
        <Poster path={show?.thumb_path} width={400} />
        <div>
          <h1>{show?.title ?? "TV show"}</h1>
          <p className="muted">
            {[show?.year, episodes && count(episodes.length, "episode")].filter(Boolean).join(", ")}
          </p>
          {episodes && todo(episodes) > 0 && (
            <div className="actions">
              <button className="btn primary" onClick={() => setAsking({ todo: todo(episodes) })}>
                Clean the whole show
              </button>
            </div>
          )}
        </div>
      </header>

      {!episodes && !problem && <Rows count={8} className="row-skeleton" />}
      {seasons.map((season) => {
        const list = (episodes ?? []).filter((e) => (e.season_number ?? 0) === season);
        const name = season === 0 ? "Specials" : `Season ${season}`;
        return (
          <section key={season} className="season">
            <div className="list-head">
              <h2>{name}</h2>
              {todo(list) > 0 && (
                <button className="btn small" onClick={() => setAsking({ season, todo: todo(list) })}>
                  Clean {season === 0 ? "specials" : `season ${season}`}
                </button>
              )}
            </div>
            <ul className="rows">
              {list.map((e) => (
                <li key={e.media_id} className="row">
                  <span className="num">{e.episode_number}</span>
                  <Link href={mediaPath(e.media_id)} className="row-main">
                    <span className="title">{e.episode_title ?? `Episode ${e.episode_number}`}</span>
                    <span className="muted">{runtime(e.duration_sec)}</span>
                  </Link>
                  <ItemStatus item={e} job={jobOf(e)} />
                </li>
              ))}
            </ul>
          </section>
        );
      })}

      {asking && (
        <Dialog title={`Clean ${count(asking.todo, "episode")}?`} onClose={() => setAsking(null)}>
          <p>They are cleaned one after another, and each appears in Plex as soon as it is done.</p>
          <div className="actions end">
            <button className="btn" onClick={() => setAsking(null)}>
              Not now
            </button>
            <button className="btn primary" onClick={() => start(asking.season)}>
              Clean {count(asking.todo, "episode")}
            </button>
          </div>
        </Dialog>
      )}
    </>
  );
}
