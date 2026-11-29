import type {
  AuthStatusResponse,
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

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    credentials: "same-origin",
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    const txt = await res.text();
    let msg = `${res.status} ${res.statusText}`;
    try {
      const parsed = JSON.parse(txt);
      if (parsed?.detail) msg = String(parsed.detail);
    } catch {
      if (txt) msg = txt;
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export function posterUrl(thumbPath?: string | null, width = 360, height = 540): string | null {
  if (!thumbPath) return null;
  return `/api/library/poster?path=${encodeURIComponent(thumbPath)}&w=${width}&h=${height}`;
}

export const api = {
  authStatus: () => req<AuthStatusResponse>("/api/auth/status"),
  plexAuthStart: () => req<{ url: string }>("/api/auth/plex/start", { method: "POST" }),
  plexAuthPoll: () =>
    req<{ authenticated: boolean; user: AuthUser | null }>("/api/auth/plex/poll", { method: "POST" }),
  logout: () => req<{ ok: boolean }>("/api/auth/logout", { method: "POST" }),
  health: () => req<HealthResponse>("/api/system/status"),
  movies: (search = "") =>
    req<{ configured: boolean; items: LibraryMovie[] }>(
      `/api/library/movies?search=${encodeURIComponent(search)}`
    ),
  shows: (search = "") =>
    req<{ configured: boolean; items: LibraryShow[] }>(
      `/api/library/shows?search=${encodeURIComponent(search)}`
    ),
  showEpisodes: (showKey: string) =>
    req<{ items: LibraryEpisode[] }>(`/api/library/shows/${encodeURIComponent(showKey)}/episodes`),
  scanCollection: (profileId = "default") =>
    req<{ collection: string; found: number; queued: number }>(
      `/api/library/scan-collection?profile_id=${encodeURIComponent(profileId)}`,
      { method: "POST" }
    ),
  profiles: () => req<FilterProfile[]>("/api/profiles"),
  createProfile: (profile: FilterProfile) =>
    req<FilterProfile>("/api/profiles", {
      method: "POST",
      body: JSON.stringify(profile),
    }),
  saveProfile: (profile: FilterProfile) =>
    req<FilterProfile>(`/api/profiles/${encodeURIComponent(profile.id)}`, {
      method: "PUT",
      body: JSON.stringify(profile),
    }),
  deleteProfile: (profileId: string) =>
    req<{ deleted: boolean }>(`/api/profiles/${encodeURIComponent(profileId)}`, {
      method: "DELETE",
    }),
  manifests: () => req<ManifestSummary[]>("/api/manifests"),
  manifest: (mediaId: string) => req<FilterManifest>(`/api/manifests/${encodeURIComponent(mediaId)}`),
  plan: (mediaId: string, profileId = "default") =>
    req<RenderPlan>(
      `/api/manifests/${encodeURIComponent(mediaId)}/plan?profile_id=${encodeURIComponent(profileId)}`
    ),
  saveOverrides: (mediaId: string, overrides: UserOverride[]) =>
    req<FilterManifest>(`/api/manifests/${encodeURIComponent(mediaId)}/overrides`, {
      method: "PUT",
      body: JSON.stringify({ overrides }),
    }),
  jobs: () => req<JobRecord[]>("/api/jobs"),
  enqueueJob: (body: {
    media_id?: string;
    plex_rating_key?: string;
    source_path?: string;
    kind?: "movie" | "episode";
    job_type?: "full" | "detect_only" | "render_only";
    profile_id?: string;
    force_now?: boolean;
  }) => req<JobRecord>("/api/jobs", { method: "POST", body: JSON.stringify(body) }),
  enqueueShow: (body: {
    show_rating_key: string;
    season_number?: number;
    profile_id?: string;
    force_now?: boolean;
  }) => req<{ queued: number }>("/api/jobs/show", { method: "POST", body: JSON.stringify(body) }),
  cancelJob: (jobId: string) =>
    req<{ cancelled: boolean }>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" }),
};
