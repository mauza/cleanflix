import { Activity as ActivityIcon, Clapperboard, LogOut, Menu as MenuIcon, SlidersHorizontal } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiError, api } from "./api";
import { isActive } from "./format";
import { Activity } from "./pages/Activity";
import { FilmPage } from "./pages/Film";
import { Library } from "./pages/Library";
import { Login } from "./pages/Login";
import { Rules } from "./pages/Rules";
import { ShowPage } from "./pages/Show";
import { Link, usePath } from "./router";
import { AppContext, errorText, type AppState } from "./state";
import { applyTheme, savedTheme, type Theme } from "./theme";
import type { FilterProfile, Job, SystemStatus } from "./types";
import { Empty, Menu, Problem, Segmented } from "./ui";

const NAV = [
  { href: "/", label: "Library", icon: Clapperboard, match: /^\/(show\/|media\/|$)/ },
  { href: "/activity", label: "Activity", icon: ActivityIcon, match: /^\/activity/ },
  { href: "/rules", label: "Rules", icon: SlidersHorizontal, match: /^\/rules/ },
];

export default function App() {
  const [auth, setAuth] = useState<"checking" | "out" | "in" | "local">("checking");
  const [problem, setProblem] = useState<string | null>(null);

  const check = useCallback(() => {
    setProblem(null);
    api.authStatus().then(
      (s) => setAuth(!s.authenticated ? "out" : s.auth_enabled ? "in" : "local"),
      (e) => setProblem(errorText(e))
    );
  }, []);
  useEffect(check, [check]);

  if (problem) {
    return (
      <main className="page">
        <Problem title="Could not open CleanFlix" action={<button className="btn" onClick={check}>Try again</button>}>
          {problem}
        </Problem>
      </main>
    );
  }
  if (auth === "checking") return null;
  if (auth === "out") return <Login onSignedIn={() => setAuth("in")} />;
  return <Shell canSignOut={auth === "in"} onSignedOut={() => setAuth("out")} />;
}

function Shell({ canSignOut, onSignedOut }: { canSignOut: boolean; onSignedOut: () => void }) {
  const path = usePath();
  const [jobs, setJobs] = useState<Job[]>([]);
  const [profiles, setProfiles] = useState<FilterProfile[]>([]);
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [offline, setOffline] = useState(false);
  const [toastState, setToast] = useState<{ message: string; kind: "ok" | "error"; key: number } | null>(null);
  const [theme, setTheme] = useState<Theme>(savedTheme);

  const refreshJobs = useCallback(async () => {
    try {
      setJobs(await api.jobs());
      setOffline(false);
    } catch (e) {
      if (e instanceof ApiError && e.status === 401) onSignedOut();
      else setOffline(true);
    }
  }, [onSignedOut]);
  const refreshProfiles = useCallback(async () => setProfiles(await api.profiles()), []);
  const toast = useCallback<AppState["toast"]>(
    (message, kind = "ok") => setToast({ message, kind, key: Date.now() }),
    []
  );

  const active = jobs.filter(isActive).length;
  useEffect(() => {
    void refreshJobs();
    const every = window.setInterval(
      () => document.visibilityState === "visible" && void refreshJobs(),
      active ? 5000 : 30000
    );
    return () => window.clearInterval(every);
  }, [active, refreshJobs]);

  const loaded = useRef(false);
  useEffect(() => {
    if (loaded.current) return;
    loaded.current = true;
    refreshProfiles().catch((e) => toast(errorText(e), "error"));
  }, [refreshProfiles, toast]);
  const statuses = jobs.map((j) => j.status).join();
  const checkerOffline = Boolean(status?.vlm.enabled && !status.vlm.reachable);
  useEffect(() => {
    const check = () => void api.status().then(setStatus, () => {});
    check();
    if (!checkerOffline) return;
    const every = window.setInterval(check, 60000);
    return () => window.clearInterval(every);
  }, [statuses, checkerOffline]);

  useEffect(() => {
    if (!toastState) return;
    const t = window.setTimeout(() => setToast(null), toastState.kind === "error" ? 8000 : 4000);
    return () => window.clearTimeout(t);
  }, [toastState]);

  const state = useMemo(
    () => ({ jobs, refreshJobs, profiles, refreshProfiles, toast }),
    [jobs, refreshJobs, profiles, refreshProfiles, toast]
  );

  const nav = NAV.map(({ href, label, icon: Icon, match }) => (
    <Link key={href} href={href} aria-current={match.test(path) ? "page" : undefined}>
      <Icon aria-hidden="true" size={20} />
      <span>{label}</span>
      {href === "/activity" && active > 0 && (
        <span className="badge" aria-label={`${active} in progress or waiting`}>
          {active}
        </span>
      )}
    </Link>
  ));

  return (
    <AppContext value={state}>
      <header className="topbar">
        <Link href="/" className="wordmark">
          <img src="/icon.svg" alt="" width={28} height={28} />
          CleanFlix
        </Link>
        <nav className="nav-top" aria-label="Main">
          {nav}
        </nav>
        <Menu label="Settings" icon={<MenuIcon size={20} />}>
          <div className="menu-field">
            <span>Appearance</span>
            <Segmented
              small
              label="Appearance"
              value={theme}
              onChange={(t) => {
                applyTheme(t);
                setTheme(t);
              }}
              options={[
                { value: "system", label: "Auto" },
                { value: "light", label: "Light" },
                { value: "dark", label: "Dark" },
              ]}
            />
          </div>
          {canSignOut && (
            <button
              className="menu-item"
              onClick={() => api.signOut().then(onSignedOut, (e) => toast(errorText(e), "error"))}
            >
              <LogOut aria-hidden="true" size={18} /> Sign out
            </button>
          )}
          {status && <p className="menu-note">Version {status.version}</p>}
        </Menu>
      </header>

      <main className="page">
        {offline && (
          <Problem title="CleanFlix is not answering">
            What you see may be out of date. It reconnects by itself.
          </Problem>
        )}
        {status && !status.plex.configured && (
          <Problem title="Plex is not connected">
            Set the Plex address and token on the server, then restart CleanFlix.
          </Problem>
        )}
        {checkerOffline && (
          <Problem title="The scene checker is offline">
            New films wait in the queue until it is back. Films already checked can still be updated.
          </Problem>
        )}
        <Page path={path} />
      </main>

      <nav className="nav-bottom" aria-label="Main">
        {nav}
      </nav>
      <div className="toasts" role="status">
        {toastState && (
          <p key={toastState.key} className="toast" data-kind={toastState.kind}>
            {toastState.message}
          </p>
        )}
      </div>
    </AppContext>
  );
}

function Page({ path }: { path: string }) {
  const [, section, id] = path.split("/");
  if (!section) return <Library />;
  if (section === "activity") return <Activity />;
  if (section === "rules") return <Rules />;
  if (section === "media" && id) return <FilmPage key={id} mediaId={decodeURIComponent(id)} />;
  if (section === "show" && id) return <ShowPage key={id} showKey={decodeURIComponent(id)} />;
  return (
    <Empty title="There is nothing at this address">
      <Link href="/">Go to the library</Link>
    </Empty>
  );
}
