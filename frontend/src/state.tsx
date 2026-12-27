import { createContext, useContext, useEffect, useRef } from "react";
import { isActive } from "./format";
import type { FilterProfile, Job } from "./types";

export interface AppState {
  jobs: Job[];
  refreshJobs: () => Promise<void>;
  profiles: FilterProfile[];
  refreshProfiles: () => Promise<void>;
  /** Short confirmation or problem at the bottom of the screen. */
  toast: (message: string, kind?: "ok" | "error") => void;
}

export const AppContext = createContext<AppState | null>(null);

export function useApp(): AppState {
  const state = useContext(AppContext);
  if (!state) throw new Error("useApp outside AppContext");
  return state;
}

export const errorText = (e: unknown) => (e instanceof Error ? e.message : "Something went wrong. Try again.");

/** Call `fn` whenever one of the jobs that match finishes, fails, is cancelled or has saved its check. */
export function useJobEnd(matches: (job: Job) => boolean, fn: () => void) {
  const { jobs } = useApp();
  const ended = jobs
    .filter((j) => matches(j) && (!isActive(j) || j.stage_started.make))
    .map((j) => `${j.id} ${j.status}`)
    .join();
  const last = useRef(ended);
  useEffect(() => {
    if (last.current === ended) return;
    last.current = ended;
    fn();
  });
}

export function usePageTitle(title: string) {
  useEffect(() => {
    document.title = title ? `${title} · CleanFlix` : "CleanFlix";
  }, [title]);
}
