import type {
  AuthUser,
  FilmDetails,
  FilterProfile,
  Job,
  Library,
  Manifest,
  Show,
  SystemStatus,
  UserOverride,
} from "./types";

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number
  ) {
    super(message);
  }
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, {
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      ...init,
    });
  } catch {
    throw new ApiError("CleanFlix is not answering. Check your connection and try again.", 0);
  }
  if (!res.ok) {
    const detail = await res.json().then(
      (body) => body?.detail,
      () => null
    );
    throw new ApiError(
      typeof detail === "string" ? detail : "Something went wrong on the server. Try again.",
      res.status
    );
  }
  return (await res.json()) as T;
}

const post = <T>(url: string, body?: unknown) =>
  req<T>(url, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });

const seg = encodeURIComponent;

export const posterUrl = (thumbPath: string, width: number) =>
  `/api/library/poster?path=${seg(thumbPath)}&w=${width}&h=${Math.round(width * 1.5)}`;
export const clipUrl = (path: string) => `/api/assets/clips/${path}`;
export const thumbnailUrl = (path: string) => `/api/assets/thumbnails/${path}`;
export const plexUrl = (serverId: string, ratingKey: string) =>
  `https://app.plex.tv/desktop/#!/server/${serverId}/details?key=${seg(`/library/metadata/${ratingKey}`)}`;

export interface JobRequest {
  media_id?: string;
  plex_rating_key?: string | null;
  source_path?: string;
  job_type?: Job["job_type"];
  profile_id: string;
}

export const api = {
  authStatus: () =>
    req<{ auth_enabled: boolean; authenticated: boolean; user: AuthUser | null }>("/api/auth/status"),
  signInStart: () => post<{ url: string }>("/api/auth/plex/start"),
  signInPoll: () => post<{ authenticated: boolean; user: AuthUser | null }>("/api/auth/plex/poll"),
  signOut: () => post<{ ok: boolean }>("/api/auth/logout"),
  status: () => req<SystemStatus>("/api/system/status"),
  movies: () => req<Library>("/api/library/movies"),
  shows: () => req<{ configured: boolean; items: Show[] }>("/api/library/shows?limit=500"),
  episodes: (showKey: string) => req<Library>(`/api/library/shows/${seg(showKey)}/episodes`),
  film: (mediaId: string, profileId: string) =>
    req<FilmDetails>(`/api/media/${seg(mediaId)}?profile_id=${seg(profileId)}`),
  saveOverrides: (mediaId: string, scannedAt: string, overrides: UserOverride[]) =>
    req<Manifest>(`/api/manifests/${seg(mediaId)}/overrides`, {
      method: "PUT",
      body: JSON.stringify({ overrides, scanned_at: scannedAt }),
    }),
  editList: (mediaId: string) => req<unknown>(`/api/manifests/${seg(mediaId)}/export-mcf`),
  scanCollection: (profileId: string) =>
    post<{ collection: string; found: number; queued: number }>(
      `/api/library/scan-collection?profile_id=${seg(profileId)}&force_now=true`
    ),
  profiles: () => req<FilterProfile[]>("/api/profiles"),
  createProfile: (profile: FilterProfile) => post<FilterProfile>("/api/profiles", profile),
  saveProfile: (profile: FilterProfile) =>
    req<FilterProfile>(`/api/profiles/${seg(profile.id)}`, { method: "PUT", body: JSON.stringify(profile) }),
  deleteProfile: (id: string) => req<{ deleted: boolean }>(`/api/profiles/${seg(id)}`, { method: "DELETE" }),
  jobs: () => req<Job[]>("/api/jobs?limit=500"),
  startJob: (body: JobRequest) => post<Job>("/api/jobs", { ...body, force_now: true }),
  startShow: (body: { show_rating_key: string; season_number?: number; profile_id: string }) =>
    post<{ queued: number }>("/api/jobs/show", body),
  cancelJob: (id: string) => post<{ cancelled: boolean }>(`/api/jobs/${seg(id)}/cancel`),
  retryJob: (id: string) => post<Job>(`/api/jobs/${seg(id)}/retry`),
};
