import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  Film,
  LogOut,
  Moon,
  Scissors,
  Sliders,
  Sun,
} from "lucide-react";
import { api } from "./api";
import { BoothView } from "./components/BoothView";
import { BrandMark } from "./components/BrandMark";
import { CuttingRoomView } from "./components/CuttingRoomView";
import { HouseRulesView } from "./components/HouseRulesView";
import { LibraryView } from "./components/LibraryView";
import { LoginView } from "./components/LoginView";
import { jobStatusMeta } from "./lib/format";
import type {
  AuthUser,
  FilterManifest,
  FilterProfile,
  HealthResponse,
  JobRecord,
  LibraryEpisode,
  LibraryMovie,
  LibraryShow,
  ManifestSummary,
  RenderPlan,
  UserOverride,
} from "./types";

type Tab = "library" | "review" | "profiles" | "queue";
type Theme = "dark" | "light";

function initialTheme(): Theme {
  try {
    const saved = localStorage.getItem("cleanflix-lights");
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // ignore storage errors
  }
  return "dark";
}

export default function App() {
  const [theme, setTheme] = useState<Theme>(initialTheme);

  const [authChecked, setAuthChecked] = useState(false);
  const [authEnabled, setAuthEnabled] = useState(true);
  const [authUser, setAuthUser] = useState<AuthUser | null>(null);
  const [authError, setAuthError] = useState<string | null>(null);
  const [signingIn, setSigningIn] = useState(false);

  const [tab, setTab] = useState<Tab>("library");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [profiles, setProfiles] = useState<FilterProfile[]>([]);
  const [activeProfileId, setActiveProfileId] = useState("default");
  const [manifests, setManifests] = useState<ManifestSummary[]>([]);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [toast, setToast] = useState<string | null>(null);

  // Library state
  const [libKind, setLibKind] = useState<"movies" | "shows">("movies");
  const [search, setSearch] = useState("");
  const [movies, setMovies] = useState<LibraryMovie[]>([]);
  const [shows, setShows] = useState<LibraryShow[]>([]);
  const [selectedShow, setSelectedShow] = useState<LibraryShow | null>(null);
  const [episodes, setEpisodes] = useState<LibraryEpisode[]>([]);
  const [loadingLibrary, setLoadingLibrary] = useState(false);

  // Review state
  const [selectedMediaId, setSelectedMediaId] = useState<string | null>(null);
  const [manifest, setManifest] = useState<FilterManifest | null>(null);
  const [plan, setPlan] = useState<RenderPlan | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", theme === "dark" ? "#15110e" : "#f6f0e4");
    try {
      localStorage.setItem("cleanflix-lights", theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const notify = (msg: string) => {
    setToast(msg);
    setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 4200);
  };

  async function refreshCore() {
    try {
      const [h, profs, mans, jbs] = await Promise.all([
        api.health(),
        api.profiles(),
        api.manifests(),
        api.jobs(),
      ]);
      setHealth(h);
      setProfiles(profs);
      setManifests(mans);
      setJobs(jbs);
      if (!selectedMediaId && mans.length > 0) {
        setSelectedMediaId(mans[0].media_id);
      }
    } catch (err) {
      notify(`Could not refresh booth status: ${String(err)}`);
    }
  }

  async function refreshLibrary() {
    setLoadingLibrary(true);
    try {
      if (libKind === "movies") {
        const res = await api.movies(search);
        setMovies(res.items);
      } else {
        const res = await api.shows(search);
        setShows(res.items);
      }
    } catch (err) {
      notify(`Plex library read failed: ${String(err)}`);
    } finally {
      setLoadingLibrary(false);
    }
  }

  // Check session + complete any pending Plex OAuth return on page load
  useEffect(() => {
    let cancelled = false;
    async function initAuth() {
      try {
        const st = await api.authStatus();
        if (cancelled) return;
        setAuthEnabled(st.auth_enabled);
        if (st.authenticated) {
          setAuthUser(st.user);
          setAuthChecked(true);
          return;
        }
        try {
          const polled = await api.plexAuthPoll();
          if (!cancelled && polled.authenticated) {
            setAuthUser(polled.user);
          }
        } catch {
          // No active login cookie
        }
      } catch (err) {
        if (!cancelled) setAuthError(String(err));
      } finally {
        if (!cancelled) setAuthChecked(true);
      }
    }
    initAuth();
    return () => {
      cancelled = true;
    };
  }, []);

  // Poll Plex PIN while signing in via popup/tab
  useEffect(() => {
    if (!signingIn || authUser) return;
    const timer = setInterval(async () => {
      try {
        const res = await api.plexAuthPoll();
        if (res.authenticated) {
          setAuthUser(res.user);
          setSigningIn(false);
          setAuthError(null);
        }
      } catch (err) {
        setSigningIn(false);
        setAuthError(err instanceof Error ? err.message : String(err));
      }
    }, 2000);
    return () => clearInterval(timer);
  }, [signingIn, authUser]);

  async function startPlexSignIn() {
    setAuthError(null);
    setSigningIn(true);
    try {
      const { url } = await api.plexAuthStart();
      const popup = window.open(url, "_blank", "noopener,noreferrer");
      if (!popup) {
        window.location.href = url;
      }
    } catch (err) {
      setSigningIn(false);
      setAuthError(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleLogout() {
    try {
      await api.logout();
    } finally {
      setAuthUser(null);
      setHealth(null);
      setMovies([]);
      setShows([]);
      setManifests([]);
      setJobs([]);
    }
  }

  useEffect(() => {
    if (!authChecked || (authEnabled && !authUser)) return;
    refreshCore();
    const timer = setInterval(() => {
      api.jobs().then(setJobs).catch(() => {});
      api.health().then(setHealth).catch(() => {});
    }, 5000);
    return () => clearInterval(timer);
  }, [authChecked, authEnabled, authUser]);

  useEffect(() => {
    if (!authChecked || (authEnabled && !authUser)) return;
    refreshLibrary();
  }, [authChecked, authEnabled, authUser, libKind, search]);

  useEffect(() => {
    if (!selectedMediaId || !authChecked || (authEnabled && !authUser)) return;
    Promise.all([api.manifest(selectedMediaId), api.plan(selectedMediaId, activeProfileId)])
      .then(([m, p]) => {
        setManifest(m);
        setPlan(p);
      })
      .catch(() => {});
  }, [selectedMediaId, activeProfileId, authChecked, authEnabled, authUser]);

  const activeProfile = useMemo(
    () => profiles.find((p) => p.id === activeProfileId) ?? profiles[0] ?? null,
    [profiles, activeProfileId]
  );

  const runningJobs = useMemo(
    () => jobs.filter((j) => jobStatusMeta(j.status).active),
    [jobs]
  );

  async function toggleOverride(
    targetId: string,
    targetType: "audio" | "visual",
    currentlyFiltered: boolean
  ) {
    if (!manifest) return;
    const nextAction = currentlyFiltered ? "keep" : "filter";
    const existing = manifest.overrides.find((o) => o.target_id === targetId);
    const others = manifest.overrides.filter((o) => o.target_id !== targetId);
    const updated: UserOverride[] = [
      ...others,
      {
        target_id: targetId,
        target_type: targetType,
        force_action: nextAction,
        start_sec: existing?.start_sec ?? null,
        end_sec: existing?.end_sec ?? null,
      },
    ];
    const saved = await api.saveOverrides(manifest.media.media_id, updated);
    const newPlan = await api.plan(manifest.media.media_id, activeProfileId);
    setManifest(saved);
    setPlan(newPlan);
  }

  async function nudgeInterval(targetId: string, startSec: number, endSec: number) {
    if (!manifest) return;
    const existing = manifest.overrides.find((o) => o.target_id === targetId);
    const others = manifest.overrides.filter((o) => o.target_id !== targetId);
    const clampedStart = Math.max(0, Number(startSec.toFixed(2)));
    const clampedEnd = Math.max(clampedStart + 0.5, Number(endSec.toFixed(2)));
    const updated: UserOverride[] = [
      ...others,
      {
        target_id: targetId,
        target_type: "visual",
        force_action: existing?.force_action ?? "filter",
        start_sec: clampedStart,
        end_sec: clampedEnd,
      },
    ];
    const saved = await api.saveOverrides(manifest.media.media_id, updated);
    const newPlan = await api.plan(manifest.media.media_id, activeProfileId);
    setManifest(saved);
    setPlan(newPlan);
  }

  async function resetOverride(targetId: string) {
    if (!manifest) return;
    const updated = manifest.overrides.filter((o) => o.target_id !== targetId);
    const saved = await api.saveOverrides(manifest.media.media_id, updated);
    const newPlan = await api.plan(manifest.media.media_id, activeProfileId);
    setManifest(saved);
    setPlan(newPlan);
    notify("Restored default rule for this cut.");
  }

  async function queueRenderOnly() {
    if (!manifest) return;
    await api.enqueueJob({
      media_id: manifest.media.media_id,
      job_type: "render_only",
      profile_id: activeProfileId,
      force_now: true,
    });
    notify("Sent to the booth for a fast re-splice — no GPU rescan needed.");
    setTab("queue");
    await refreshCore();
  }

  async function openShow(show: LibraryShow) {
    setSelectedShow(show);
    try {
      const res = await api.showEpisodes(show.rating_key);
      setEpisodes(res.items);
    } catch (err) {
      notify(`Could not load episodes: ${String(err)}`);
    }
  }

  async function handleSaveProfile(profile: FilterProfile) {
    const saved = await api.saveProfile(profile);
    setProfiles((prev) => prev.map((p) => (p.id === saved.id ? saved : p)));
    notify(`Saved "${saved.name}" house rules.`);
    if (selectedMediaId) {
      api.plan(selectedMediaId, activeProfileId).then(setPlan).catch(() => {});
    }
  }

  async function handleCreateProfile(profile: FilterProfile) {
    const created = await api.createProfile(profile);
    setProfiles((prev) => [...prev, created]);
    setActiveProfileId(created.id);
    notify(`Created "${created.name}" house rules.`);
  }

  async function handleDeleteProfile(profileId: string) {
    await api.deleteProfile(profileId);
    setProfiles((prev) => prev.filter((p) => p.id !== profileId));
    setActiveProfileId("default");
    notify("Deleted custom profile.");
  }

  async function handleCancelJob(jobId: string) {
    await api.cancelJob(jobId);
    notify("Pulled job from the booth queue.");
    await refreshCore();
  }

  function openInReview(mediaId: string) {
    setSelectedMediaId(mediaId);
    setTab("review");
  }

  if (!authChecked) {
    return <LoginView checking />;
  }

  if (authEnabled && !authUser) {
    return <LoginView signingIn={signingIn} error={authError} onSignIn={startPlexSignIn} />;
  }

  const boothHealthy = health ? health.gpu.can_run_cuda && health.vlm.reachable : false;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <button
            className="brand-group"
            onClick={() => {
              setTab("library");
              setSelectedShow(null);
            }}
          >
            <span className="brand-mark">
              <BrandMark size={34} />
            </span>
            <span>
              <span className="brand-name">CleanFlix</span>
              <span className="brand-tag">Family Screening Room</span>
            </span>
          </button>

          <nav className="nav-tabs" aria-label="Main sections">
            <button
              className={`nav-tab ${tab === "library" ? "active" : ""}`}
              onClick={() => setTab("library")}
            >
              <Film size={15} />
              <span className="nav-label">Library</span>
            </button>
            <button
              className={`nav-tab ${tab === "review" ? "active" : ""}`}
              onClick={() => setTab("review")}
            >
              <Scissors size={15} />
              <span className="nav-label">Cutting Room</span>
              <span className="nav-label-short">Cutting</span>
              {manifests.length > 0 && <span className="nav-count">{manifests.length}</span>}
            </button>
            <button
              className={`nav-tab ${tab === "profiles" ? "active" : ""}`}
              onClick={() => setTab("profiles")}
            >
              <Sliders size={15} />
              <span className="nav-label">House Rules</span>
              <span className="nav-label-short">Rules</span>
            </button>
            <button
              className={`nav-tab ${tab === "queue" ? "active" : ""}`}
              onClick={() => setTab("queue")}
            >
              <Activity size={15} />
              <span className="nav-label">Booth</span>
              {runningJobs.length > 0 && (
                <>
                  <span className="nav-live-dot" aria-hidden="true" />
                  <span className="nav-count">{runningJobs.length}</span>
                </>
              )}
            </button>
          </nav>

          <div className="topbar-right">
            {health && (
              <button
                className="booth-chip"
                onClick={() => setTab("queue")}
                title={`${health.gpu.name}: ${health.gpu.reason} · VLM: ${
                  health.vlm.reachable ? health.vlm.model : "offline"
                }`}
              >
                <span className={`status-dot ${boothHealthy ? "ok" : "warn"}`} />
                <span>
                  {health.gpu.available
                    ? `${Math.round(health.gpu.free_mib / 102.4) / 10} GiB GPU`
                    : "CPU Mode"}
                </span>
              </button>
            )}

            <button
              className="lights-btn"
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              title={
                theme === "dark"
                  ? "Bring up the house lights (Light mode)"
                  : "Dim the house lights (Dark mode)"
              }
              aria-label="Toggle house lights theme"
            >
              {theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}
              <span className="lights-label">{theme === "dark" ? "Lights Up" : "Lights Down"}</span>
            </button>

            {authEnabled && authUser && (
              <button
                className="user-btn"
                onClick={handleLogout}
                title={`Signed in as ${authUser.name} — click to sign out`}
              >
                {authUser.avatar ? (
                  <img className="user-avatar" src={authUser.avatar} alt="" />
                ) : (
                  <span className="user-avatar">{authUser.name.slice(0, 1).toUpperCase()}</span>
                )}
                <LogOut size={13} />
              </button>
            )}
          </div>
        </div>
      </header>

      {toast && (
        <div className="toast-slip" role="status" aria-live="polite">
          <span className="toast-slip-dot" aria-hidden="true" />
          <span>{toast}</span>
        </div>
      )}

      <main className="content">
        {tab === "library" && (
          <LibraryView
            user={authUser}
            health={health}
            activeProfile={activeProfile}
            activeProfileId={activeProfileId}
            manifests={manifests}
            runningJobCount={runningJobs.length}
            libKind={libKind}
            setLibKind={setLibKind}
            search={search}
            setSearch={setSearch}
            movies={movies}
            shows={shows}
            selectedShow={selectedShow}
            setSelectedShow={setSelectedShow}
            episodes={episodes}
            loadingLibrary={loadingLibrary}
            onOpenShow={openShow}
            onOpenReview={openInReview}
            onGoToTab={setTab}
            onRefreshCore={refreshCore}
            notify={notify}
          />
        )}

        {tab === "review" && (
          <CuttingRoomView
            manifests={manifests}
            selectedMediaId={selectedMediaId}
            setSelectedMediaId={setSelectedMediaId}
            manifest={manifest}
            plan={plan}
            profiles={profiles}
            activeProfileId={activeProfileId}
            setActiveProfileId={setActiveProfileId}
            onToggleOverride={toggleOverride}
            onNudgeInterval={nudgeInterval}
            onResetOverride={resetOverride}
            onQueueRenderOnly={queueRenderOnly}
            onGoToLibrary={() => setTab("library")}
          />
        )}

        {tab === "profiles" && (
          <HouseRulesView
            profiles={profiles}
            activeProfileId={activeProfileId}
            onSelectProfile={setActiveProfileId}
            onSaveProfile={handleSaveProfile}
            onCreateProfile={handleCreateProfile}
            onDeleteProfile={handleDeleteProfile}
          />
        )}

        {tab === "queue" && (
          <BoothView
            health={health}
            jobs={jobs}
            onCancelJob={handleCancelJob}
            onOpenReview={openInReview}
            onGoToLibrary={() => setTab("library")}
          />
        )}
      </main>
    </div>
  );
}
