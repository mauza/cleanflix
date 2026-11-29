import { useMemo, useState } from "react";
import {
  ArrowLeft,
  CheckCircle2,
  Clapperboard,
  Film,
  FolderPlus,
  RefreshCw,
  Scissors,
  Search,
  Sparkles,
  Tv,
  X,
} from "lucide-react";
import { api } from "../api";
import { cinemaGreeting, fmtDuration } from "../lib/format";
import type {
  AuthUser,
  FilterProfile,
  HealthResponse,
  LibraryEpisode,
  LibraryMovie,
  LibraryShow,
  ManifestSummary,
} from "../types";
import { PosterArt } from "./PosterArt";

type MovieFilter = "all" | "ready" | "scanned" | "unscanned";

interface LibraryViewProps {
  user: AuthUser | null;
  health: HealthResponse | null;
  activeProfile: FilterProfile | null;
  activeProfileId: string;
  manifests: ManifestSummary[];
  runningJobCount: number;
  libKind: "movies" | "shows";
  setLibKind: (k: "movies" | "shows") => void;
  search: string;
  setSearch: (s: string) => void;
  movies: LibraryMovie[];
  shows: LibraryShow[];
  selectedShow: LibraryShow | null;
  setSelectedShow: (s: LibraryShow | null) => void;
  episodes: LibraryEpisode[];
  loadingLibrary: boolean;
  onOpenShow: (s: LibraryShow) => Promise<void>;
  onOpenReview: (mediaId: string) => void;
  onGoToTab: (tab: "review" | "profiles" | "queue") => void;
  onRefreshCore: () => Promise<void>;
  notify: (msg: string) => void;
}

export function LibraryView({
  user,
  health,
  activeProfile,
  activeProfileId,
  manifests,
  runningJobCount,
  libKind,
  setLibKind,
  search,
  setSearch,
  movies,
  shows,
  selectedShow,
  setSelectedShow,
  episodes,
  loadingLibrary,
  onOpenShow,
  onOpenReview,
  onGoToTab,
  onRefreshCore,
  notify,
}: LibraryViewProps) {
  const [movieFilter, setMovieFilter] = useState<MovieFilter>("all");
  const [showManualPath, setShowManualPath] = useState(false);
  const [manualPath, setManualPath] = useState("");
  const [manualKind, setManualKind] = useState<"movie" | "episode">("movie");
  const [scanningCollection, setScanningCollection] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);

  const greeting = useMemo(() => cinemaGreeting(user?.name), [user?.name]);

  const cleanReadyCount = useMemo(
    () => manifests.filter((m) => Boolean(m.clean_output_path)).length,
    [manifests]
  );

  const filteredMovies = useMemo(() => {
    switch (movieFilter) {
      case "ready":
        return movies.filter((m) => Boolean(m.clean_output_path));
      case "scanned":
        return movies.filter((m) => m.has_manifest && !m.clean_output_path);
      case "unscanned":
        return movies.filter((m) => !m.has_manifest);
      default:
        return movies;
    }
  }, [movies, movieFilter]);

  const episodesBySeason = useMemo(() => {
    const map = new Map<number, LibraryEpisode[]>();
    for (const ep of episodes) {
      const s = ep.season_number ?? 0;
      const list = map.get(s) ?? [];
      list.push(ep);
      map.set(s, list);
    }
    return Array.from(map.entries()).sort((a, b) => a[0] - b[0]);
  }, [episodes]);

  const plexUnconfigured = health !== null && !health.plex.configured;
  const manualVisible = showManualPath || plexUnconfigured;

  async function handleManualQueue() {
    if (!manualPath.trim()) return;
    setBusyId("manual");
    try {
      await api.enqueueJob({
        source_path: manualPath.trim(),
        kind: manualKind,
        job_type: "full",
        profile_id: activeProfileId,
        force_now: true,
      });
      setManualPath("");
      notify("Reel sent to the projection booth.");
      onGoToTab("queue");
      await onRefreshCore();
    } catch (err) {
      notify(`Could not queue path: ${String(err)}`);
    } finally {
      setBusyId(null);
    }
  }

  async function handleScanCollection() {
    setScanningCollection(true);
    try {
      const r = await api.scanCollection(activeProfileId);
      notify(
        r.queued > 0
          ? `Checked "${r.collection}": queued ${r.queued} new title(s) for cleaning.`
          : `Checked "${r.collection}": ${r.found} found, all already scanned.`
      );
      await onRefreshCore();
    } catch (e) {
      notify(String(e));
    } finally {
      setScanningCollection(false);
    }
  }

  return (
    <section className="stack-lg animate-in">
      {/* Welcoming Marquee Hero */}
      <div className="marquee-hero">
        <div className="hero-copy">
          <div className="hero-eyebrow">
            <Clapperboard size={14} /> Now Playing on Plex
          </div>
          <h1 className="hero-title">{greeting.headline}</h1>
          <p className="hero-sub">{greeting.subline}</p>
        </div>

        <div className="ticket-strip" aria-label="Screening room summary">
          <button
            className="ticket-stat"
            onClick={() => {
              setLibKind("movies");
              setSelectedShow(null);
              setMovieFilter("ready");
            }}
            title="Filter movies with clean editions ready"
          >
            <span className="ticket-value ok">{cleanReadyCount}</span>
            <span className="ticket-label">Clean Cuts</span>
          </button>
          <button
            className="ticket-stat"
            onClick={() => onGoToTab("review")}
            title="Open the Cutting Room"
          >
            <span className="ticket-value">{manifests.length}</span>
            <span className="ticket-label">On the Reel</span>
          </button>
          <button
            className="ticket-stat"
            onClick={() => onGoToTab("queue")}
            title="Check the Projection Booth"
          >
            <span className={`ticket-value ${runningJobCount > 0 ? "accent" : ""}`}>
              {runningJobCount}
            </span>
            <span className="ticket-label">In Booth</span>
          </button>
          <button
            className="ticket-stat"
            onClick={() => onGoToTab("profiles")}
            title="Change active House Rules"
          >
            <span className="ticket-value" style={{ fontSize: "1rem", paddingTop: 4 }}>
              {activeProfile?.name ?? "Family Clean"}
            </span>
            <span className="ticket-label">House Rules</span>
          </button>
        </div>
      </div>

      {/* Controls Toolbar */}
      <div className="stack-sm">
        <div className="library-toolbar">
          <div className="seg-control" role="tablist" aria-label="Library type">
            <button
              role="tab"
              aria-selected={libKind === "movies"}
              className={libKind === "movies" ? "active" : ""}
              onClick={() => {
                setLibKind("movies");
                setSelectedShow(null);
              }}
            >
              <Film size={15} /> Movies
            </button>
            <button
              role="tab"
              aria-selected={libKind === "shows"}
              className={libKind === "shows" ? "active" : ""}
              onClick={() => setLibKind("shows")}
            >
              <Tv size={15} /> TV Shows
            </button>
          </div>

          <div className="search-wrap">
            <Search size={15} />
            <input
              className="input"
              placeholder={libKind === "movies" ? "Search Plex movies…" : "Search Plex shows…"}
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>

          <button
            className="btn"
            onClick={handleScanCollection}
            disabled={scanningCollection || plexUnconfigured}
            title='Queue items tagged in your Plex "Clean Me" collection'
          >
            <RefreshCw size={14} className={scanningCollection ? "reel-spinning" : ""} />
            Scan &ldquo;Clean Me&rdquo;
          </button>

          {!plexUnconfigured && (
            <button
              className={`btn ${showManualPath ? "btn-primary" : ""}`}
              onClick={() => setShowManualPath((v) => !v)}
              title="Queue a direct local or media-server file path"
            >
              <FolderPlus size={14} /> Direct Path
            </button>
          )}
        </div>

        {/* Movie status filter chips */}
        {libKind === "movies" && movies.length > 0 && (
          <div className="filter-chips">
            {(
              [
                ["all", `All (${movies.length})`],
                ["ready", `Clean Ready (${movies.filter((m) => m.clean_output_path).length})`],
                [
                  "scanned",
                  `Needs Review (${movies.filter((m) => m.has_manifest && !m.clean_output_path).length})`,
                ],
                ["unscanned", `Unopened (${movies.filter((m) => !m.has_manifest).length})`],
              ] as Array<[MovieFilter, string]>
            ).map(([key, label]) => (
              <button
                key={key}
                className={`chip ${movieFilter === key ? "active" : ""}`}
                onClick={() => setMovieFilter(key)}
              >
                {label}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Collapsible Direct Path Drawer */}
      {manualVisible && (
        <div className="manual-drawer">
          <span className="small secondary-ink" style={{ fontWeight: 600 }}>
            Load reel by path:
          </span>
          <select
            className="select"
            value={manualKind}
            onChange={(e) => setManualKind(e.target.value as "movie" | "episode")}
            aria-label="Media kind"
          >
            <option value="movie">Movie</option>
            <option value="episode">TV Episode</option>
          </select>
          <input
            className="input"
            placeholder="/media/Movies/Title (Year)/Title (Year).mkv"
            value={manualPath}
            onChange={(e) => setManualPath(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") handleManualQueue();
            }}
          />
          <button
            className="btn btn-primary"
            onClick={handleManualQueue}
            disabled={!manualPath.trim() || busyId === "manual"}
          >
            <Sparkles size={14} /> Clean Now
          </button>
          {!plexUnconfigured && (
            <button
              className="btn btn-ghost btn-sm"
              onClick={() => setShowManualPath(false)}
              aria-label="Close direct path drawer"
            >
              <X size={15} />
            </button>
          )}
        </div>
      )}

      {plexUnconfigured && (
        <div className="notice-banner">
          <div>
            <strong>Plex shelf isn&rsquo;t hooked up yet.</strong> Set{" "}
            <code>CLEANFLIX_PLEX_TOKEN</code> to browse posters automatically — or drop any
            local or media-server file path above to roll straight into the booth.
          </div>
          {manifests.length > 0 && (
            <button className="btn btn-sm" onClick={() => onGoToTab("review")}>
              <Scissors size={14} /> Open Cutting Room
            </button>
          )}
        </div>
      )}

      {/* MOVIES POSTER GRID */}
      {libKind === "movies" && (
        <>
          {filteredMovies.length > 0 ? (
            <div className="poster-grid">
              {filteredMovies.map((mv) => {
                const isBusy = busyId === mv.media_id;
                return (
                  <article key={mv.media_id} className="poster-card">
                    <div className="poster-art">
                      <PosterArt
                        title={mv.title}
                        year={mv.year}
                        thumbPath={mv.thumb_path}
                        subtitle={mv.genres?.slice(0, 2).join(" · ")}
                      />
                      <div className="poster-badge-top">
                        {mv.clean_output_path ? (
                          <span className="poster-stamp ok">
                            <CheckCircle2 size={12} /> Clean Cut
                          </span>
                        ) : mv.has_manifest ? (
                          <span className="poster-stamp scanned">
                            <Scissors size={11} /> On the Reel
                          </span>
                        ) : (
                          <span />
                        )}
                        {mv.content_rating && (
                          <span className="poster-rating">{mv.content_rating}</span>
                        )}
                      </div>
                    </div>

                    <div className="poster-body">
                      <div className="poster-title" title={mv.title}>
                        {mv.title}
                      </div>
                      <div className="poster-meta">
                        {mv.year && <span>{mv.year}</span>}
                        {mv.duration_sec ? <span>· {fmtDuration(mv.duration_sec)}</span> : null}
                        {mv.has_manifest && (
                          <span>
                            · {mv.visual_interval_count}s / {mv.audio_hit_count}w
                          </span>
                        )}
                      </div>
                      <div className="poster-actions">
                        <button
                          className="btn btn-primary btn-sm"
                          disabled={isBusy}
                          onClick={async () => {
                            setBusyId(mv.media_id);
                            try {
                              await api.enqueueJob({
                                plex_rating_key: mv.plex_rating_key ?? undefined,
                                source_path: mv.source_path,
                                kind: "movie",
                                profile_id: activeProfileId,
                                force_now: true,
                              });
                              notify(`Queued "${mv.title}" for a clean cut.`);
                              await onRefreshCore();
                            } catch (e) {
                              notify(String(e));
                            } finally {
                              setBusyId(null);
                            }
                          }}
                        >
                          <Sparkles size={13} /> {mv.clean_output_path ? "Re-Clean" : "Clean"}
                        </button>
                        {mv.has_manifest && (
                          <button
                            className="btn btn-sm"
                            onClick={() => onOpenReview(mv.media_id)}
                            title="Inspect detected scenes and words in the Cutting Room"
                          >
                            <Scissors size={13} /> Cut
                          </button>
                        )}
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          ) : (
            !plexUnconfigured &&
            !loadingLibrary && (
              <div className="empty-stage">
                <div className="empty-icon">
                  <Film size={24} />
                </div>
                <h3>No movies match right now</h3>
                <p>
                  {search
                    ? `We didn't spot "${search}" on your Plex shelf. Try a shorter title or clear the filter.`
                    : movieFilter !== "all"
                      ? "Nothing in this filter yet — switch back to All to browse your full Plex shelf."
                      : "Your Plex Movies library came back empty."}
                </p>
                {(search || movieFilter !== "all") && (
                  <button
                    className="btn btn-sm"
                    onClick={() => {
                      setSearch("");
                      setMovieFilter("all");
                    }}
                  >
                    Reset Filters
                  </button>
                )}
              </div>
            )
          )}
        </>
      )}

      {/* TV SHOWS GRID */}
      {libKind === "shows" && !selectedShow && (
        <>
          {shows.length > 0 ? (
            <div className="poster-grid">
              {shows.map((sh) => {
                const isBusy = busyId === sh.rating_key;
                return (
                  <article key={sh.rating_key} className="poster-card">
                    <div
                      className="poster-art"
                      style={{ cursor: "pointer" }}
                      onClick={() => onOpenShow(sh)}
                    >
                      <PosterArt
                        title={sh.title}
                        year={sh.year}
                        thumbPath={sh.thumb_path}
                        subtitle={`${sh.child_count} season${sh.child_count === 1 ? "" : "s"}`}
                      />
                      <div className="poster-badge-top">
                        <span />
                        {sh.content_rating && (
                          <span className="poster-rating">{sh.content_rating}</span>
                        )}
                      </div>
                    </div>

                    <div className="poster-body">
                      <div className="poster-title" title={sh.title}>
                        {sh.title}
                      </div>
                      <div className="poster-meta">
                        {sh.year && <span>{sh.year} ·</span>}
                        <span>
                          {sh.child_count} season{sh.child_count === 1 ? "" : "s"} · {sh.leaf_count}{" "}
                          eps
                        </span>
                      </div>
                      <div className="poster-actions">
                        <button className="btn btn-sm" onClick={() => onOpenShow(sh)}>
                          Episodes
                        </button>
                        <button
                          className="btn btn-primary btn-sm"
                          disabled={isBusy}
                          onClick={async () => {
                            setBusyId(sh.rating_key);
                            try {
                              const r = await api.enqueueShow({
                                show_rating_key: sh.rating_key,
                                profile_id: activeProfileId,
                                force_now: false,
                              });
                              notify(`Queued ${r.queued} episode(s) of "${sh.title}" for Clean TV.`);
                              await onRefreshCore();
                            } catch (e) {
                              notify(String(e));
                            } finally {
                              setBusyId(null);
                            }
                          }}
                        >
                          <Sparkles size={13} /> Clean Show
                        </button>
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          ) : (
            !plexUnconfigured &&
            !loadingLibrary && (
              <div className="empty-stage">
                <div className="empty-icon">
                  <Tv size={24} />
                </div>
                <h3>No TV shows found</h3>
                <p>
                  {search
                    ? `No series matched "${search}". Try clearing the search box.`
                    : "Your Plex TV library looks quiet."}
                </p>
                {search && (
                  <button className="btn btn-sm" onClick={() => setSearch("")}>
                    Clear Search
                  </button>
                )}
              </div>
            )
          )}
        </>
      )}

      {/* SELECTED TV SHOW — SEASON-GROUPED EPISODES */}
      {libKind === "shows" && selectedShow && (
        <div className="stack-md animate-in">
          <div className="show-header">
            <div className="show-header-left">
              <button className="btn btn-sm" onClick={() => setSelectedShow(null)}>
                <ArrowLeft size={14} /> All Shows
              </button>
              <div className="show-mini-poster">
                <PosterArt
                  title={selectedShow.title}
                  year={selectedShow.year}
                  thumbPath={selectedShow.thumb_path}
                />
              </div>
              <div>
                <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  <h2>{selectedShow.title}</h2>
                  {selectedShow.content_rating && (
                    <span className="rating-stamp">{selectedShow.content_rating}</span>
                  )}
                </div>
                <p className="muted small" style={{ marginTop: 3 }}>
                  Publishes cleanly to your dedicated <strong>Clean TV</strong> Plex library without
                  touching Sonarr originals.
                </p>
              </div>
            </div>

            <button
              className="btn btn-primary"
              disabled={busyId === `show-${selectedShow.rating_key}`}
              onClick={async () => {
                setBusyId(`show-${selectedShow.rating_key}`);
                try {
                  const r = await api.enqueueShow({
                    show_rating_key: selectedShow.rating_key,
                    profile_id: activeProfileId,
                    force_now: false,
                  });
                  notify(`Queued ${r.queued} episode(s) of "${selectedShow.title}".`);
                  await onRefreshCore();
                } catch (e) {
                  notify(String(e));
                } finally {
                  setBusyId(null);
                }
              }}
            >
              <Sparkles size={14} /> Clean All Seasons
            </button>
          </div>

          {episodesBySeason.map(([seasonNum, seasonEps]) => (
            <div key={seasonNum} className="season-group">
              <div className="season-bar">
                <h3>
                  {seasonNum === 0 ? "Specials" : `Season ${seasonNum}`}{" "}
                  <span className="muted small" style={{ fontFamily: "var(--font-sans)" }}>
                    ({seasonEps.length} episodes)
                  </span>
                </h3>
                <button
                  className="btn btn-sm"
                  disabled={busyId === `s-${seasonNum}`}
                  onClick={async () => {
                    setBusyId(`s-${seasonNum}`);
                    try {
                      const r = await api.enqueueShow({
                        show_rating_key: selectedShow.rating_key,
                        season_number: seasonNum,
                        profile_id: activeProfileId,
                        force_now: false,
                      });
                      notify(`Queued ${r.queued} episode(s) from Season ${seasonNum}.`);
                      await onRefreshCore();
                    } catch (e) {
                      notify(String(e));
                    } finally {
                      setBusyId(null);
                    }
                  }}
                >
                  <Sparkles size={13} /> Clean Season {seasonNum}
                </button>
              </div>

              <div className="episode-list">
                {seasonEps.map((ep) => {
                  const code = `S${String(ep.season_number ?? 0).padStart(2, "0")}E${String(
                    ep.episode_number ?? 0
                  ).padStart(2, "0")}`;
                  return (
                    <div key={ep.media_id} className="episode-row">
                      <div>
                        <div>
                          <span className="episode-code">{code}</span>
                          <strong>{ep.episode_title || ep.title}</strong>
                          {ep.duration_sec ? (
                            <span className="muted small" style={{ marginLeft: 8 }}>
                              {fmtDuration(ep.duration_sec)}
                            </span>
                          ) : null}
                        </div>
                        <div style={{ marginTop: 4, display: "flex", gap: 6, flexWrap: "wrap" }}>
                          {ep.clean_output_path ? (
                            <span className="pill pill-ok">
                              <CheckCircle2 size={12} /> Clean TV Ready
                            </span>
                          ) : ep.has_manifest ? (
                            <span className="pill pill-accent">
                              {ep.visual_interval_count} scenes · {ep.audio_hit_count} words
                            </span>
                          ) : (
                            <span className="muted small">Unscanned</span>
                          )}
                        </div>
                      </div>

                      <div style={{ display: "flex", gap: 8 }}>
                        {ep.has_manifest && (
                          <button className="btn btn-sm" onClick={() => onOpenReview(ep.media_id)}>
                            <Scissors size={13} /> Review
                          </button>
                        )}
                        <button
                          className="btn btn-primary btn-sm"
                          disabled={busyId === ep.media_id}
                          onClick={async () => {
                            setBusyId(ep.media_id);
                            try {
                              await api.enqueueJob({
                                plex_rating_key: ep.plex_rating_key ?? undefined,
                                source_path: ep.source_path,
                                kind: "episode",
                                profile_id: activeProfileId,
                                force_now: true,
                              });
                              notify(`Queued ${code} for cleaning.`);
                              await onRefreshCore();
                            } catch (e) {
                              notify(String(e));
                            } finally {
                              setBusyId(null);
                            }
                          }}
                        >
                          <Sparkles size={13} /> Clean
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
