import { useMemo, useState } from "react";
import {
  CheckCircle2,
  Eye,
  EyeOff,
  Film,
  RotateCcw,
  Scissors,
  Search,
  Sparkles,
  Volume2,
  VolumeX,
} from "lucide-react";
import { AUDIO_META, VISUAL_META, fmtDuration, fmtTime } from "../lib/format";
import type {
  FilterManifest,
  FilterProfile,
  ManifestSummary,
  RenderPlan,
  UserOverride,
} from "../types";

type StatusFilter = "all" | "filtered" | "kept";
type TrackFilter = "both" | "visual" | "audio";

interface CuttingRoomViewProps {
  manifests: ManifestSummary[];
  selectedMediaId: string | null;
  setSelectedMediaId: (id: string) => void;
  manifest: FilterManifest | null;
  plan: RenderPlan | null;
  profiles: FilterProfile[];
  activeProfileId: string;
  setActiveProfileId: (id: string) => void;
  onToggleOverride: (
    targetId: string,
    targetType: "audio" | "visual",
    currentlyFiltered: boolean
  ) => Promise<void>;
  onNudgeInterval: (targetId: string, startSec: number, endSec: number) => Promise<void>;
  onResetOverride: (targetId: string) => Promise<void>;
  onQueueRenderOnly: () => Promise<void>;
  onGoToLibrary: () => void;
}

function HighlightedContext({ text, word }: { text: string; word: string }) {
  if (!text) return null;
  if (!word) return <p className="script-quote">&ldquo;{text}&rdquo;</p>;
  const escaped = word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const parts = text.split(new RegExp(`(${escaped})`, "gi"));
  return (
    <p className="script-quote">
      &ldquo;
      {parts.map((part, idx) =>
        part.toLowerCase() === word.toLowerCase() ? (
          <mark key={idx} className="script-mark">
            {part}
          </mark>
        ) : (
          <span key={idx}>{part}</span>
        )
      )}
      &rdquo;
    </p>
  );
}

export function CuttingRoomView({
  manifests,
  selectedMediaId,
  setSelectedMediaId,
  manifest,
  plan,
  profiles,
  activeProfileId,
  setActiveProfileId,
  onToggleOverride,
  onNudgeInterval,
  onResetOverride,
  onQueueRenderOnly,
  onGoToLibrary,
}: CuttingRoomViewProps) {
  const [reelSearch, setReelSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("all");
  const [trackFilter, setTrackFilter] = useState<TrackFilter>("both");
  const [unblurIds, setUnblurIds] = useState<Record<string, boolean>>({});
  const [highlightedId, setHighlightedId] = useState<string | null>(null);
  const [rendering, setRendering] = useState(false);

  const filteredManifests = useMemo(() => {
    const q = reelSearch.trim().toLowerCase();
    if (!q) return manifests;
    return manifests.filter((m) => m.display_name.toLowerCase().includes(q));
  }, [manifests, reelSearch]);

  const overrideMap = useMemo(() => {
    const m = new Map<string, UserOverride>();
    for (const ov of manifest?.overrides ?? []) m.set(ov.target_id, ov);
    return m;
  }, [manifest]);

  const activeSkipIds = useMemo(() => {
    const s = new Set<string>();
    for (const sk of plan?.skip_intervals ?? []) {
      for (const id of sk.source_ids) s.add(id);
    }
    return s;
  }, [plan]);

  const activeMuteIds = useMemo(
    () => new Set((plan?.mute_windows ?? []).map((w) => w.source_id)),
    [plan]
  );

  const totalDuration = useMemo(() => {
    if (!manifest) return 1;
    const fromMedia = plan?.duration_sec || manifest.media.duration_sec || 0;
    if (fromMedia > 0) return fromMedia;
    const maxV = Math.max(0, ...manifest.visual_intervals.map((v) => v.end_sec));
    const maxA = Math.max(0, ...manifest.audio_hits.map((a) => a.end_sec));
    return Math.max(maxV, maxA, 60);
  }, [manifest, plan]);

  const visibleScenes = useMemo(() => {
    if (!manifest) return [];
    return manifest.visual_intervals.filter((iv) => {
      const isFiltered = activeSkipIds.has(iv.id);
      if (statusFilter === "filtered") return isFiltered;
      if (statusFilter === "kept") return !isFiltered;
      return true;
    });
  }, [manifest, activeSkipIds, statusFilter]);

  const visibleAudio = useMemo(() => {
    if (!manifest) return [];
    return manifest.audio_hits.filter((hit) => {
      const isFiltered = activeMuteIds.has(hit.id);
      if (statusFilter === "filtered") return isFiltered;
      if (statusFilter === "kept") return !isFiltered;
      return true;
    });
  }, [manifest, activeMuteIds, statusFilter]);

  function jumpToItem(id: string) {
    setStatusFilter("all");
    setTrackFilter("both");
    setHighlightedId(id);
    requestAnimationFrame(() => {
      const el = document.getElementById(`cut-item-${id}`);
      el?.scrollIntoView({ behavior: "smooth", block: "center" });
    });
    setTimeout(() => {
      setHighlightedId((cur) => (cur === id ? null : cur));
    }, 1800);
  }

  if (manifests.length === 0) {
    return (
      <section className="empty-stage animate-in">
        <div className="empty-icon">
          <Scissors size={24} />
        </div>
        <h3>The cutting floor is spotless</h3>
        <p>
          Once you scan a movie or TV episode from your Library, its detected scenes and audio clips
          appear right here for fine-tuning — no re-scan required when you tweak a cut.
        </p>
        <button className="btn btn-primary" onClick={onGoToLibrary}>
          <Film size={15} /> Browse Library
        </button>
      </section>
    );
  }

  const headerTitle = manifest
    ? manifest.media.show_title
      ? `${manifest.media.show_title} · S${String(manifest.media.season_number ?? 0).padStart(
          2,
          "0"
        )}E${String(manifest.media.episode_number ?? 0).padStart(2, "0")} — ${
          manifest.media.episode_title || manifest.media.title
        }`
      : `${manifest.media.title}${manifest.media.year ? ` (${manifest.media.year})` : ""}`
    : "";

  return (
    <section className="cutting-layout animate-in">
      {/* Left Reel Sidebar */}
      <aside className="reel-sidebar">
        <div className="sidebar-heading">
          <h3>Scanned Reels</h3>
          <span className="pill pill-subtle">{manifests.length}</span>
        </div>

        {manifests.length > 5 && (
          <div className="search-wrap" style={{ minWidth: 0 }}>
            <Search size={14} />
            <input
              className="input"
              placeholder="Filter reels…"
              value={reelSearch}
              onChange={(e) => setReelSearch(e.target.value)}
            />
          </div>
        )}

        <div className="reel-list">
          {filteredManifests.map((m) => (
            <button
              key={m.media_id}
              className={`reel-item ${selectedMediaId === m.media_id ? "active" : ""}`}
              onClick={() => setSelectedMediaId(m.media_id)}
            >
              <div className="reel-item-name">{m.display_name}</div>
              <div className="reel-item-meta">
                {m.clean_output_path && (
                  <span className="status-dot ok" title="Clean edition published" />
                )}
                <span>{m.kind === "episode" ? "TV" : "Movie"}</span>
                <span>·</span>
                <span>{m.visual_interval_count} scenes</span>
                <span>·</span>
                <span>{m.audio_hit_count} words</span>
              </div>
            </button>
          ))}
        </div>
      </aside>

      {/* Main Director's Table */}
      <div className="stack-md">
        {manifest && plan ? (
          <>
            {/* Header & Render Action */}
            <div className="surface stack-sm">
              <div
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  alignItems: "flex-start",
                  justifyContent: "space-between",
                  gap: 14,
                }}
              >
                <div style={{ flex: 1, minWidth: 240 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <h2 style={{ fontSize: "1.45rem" }}>{headerTitle}</h2>
                    {manifest.media.content_rating && (
                      <span className="rating-stamp">{manifest.media.content_rating}</span>
                    )}
                    {manifest.media.clean_output_path && (
                      <span className="pill pill-ok">
                        <CheckCircle2 size={12} /> Published
                      </span>
                    )}
                  </div>

                  <div
                    style={{
                      display: "flex",
                      flexWrap: "wrap",
                      gap: 8,
                      marginTop: 10,
                      alignItems: "center",
                    }}
                  >
                    <span className="pill pill-snip">
                      <Scissors size={12} /> {plan.skip_intervals.length} scene
                      {plan.skip_intervals.length === 1 ? "" : "s"} snipped (
                      {plan.total_removed_sec.toFixed(1)}s)
                    </span>
                    <span className="pill pill-accent">
                      <VolumeX size={12} /> {plan.total_muted_count} word
                      {plan.total_muted_count === 1 ? "" : "s"} hushed
                    </span>
                    {manifest.media.duration_sec ? (
                      <span className="pill pill-subtle">
                        Runtime {fmtDuration(manifest.media.duration_sec)}
                      </span>
                    ) : null}
                    {manifest.overrides.length > 0 && (
                      <span className="pill pill-subtle">
                        {manifest.overrides.length} director override
                        {manifest.overrides.length === 1 ? "" : "s"}
                      </span>
                    )}
                  </div>

                  {manifest.advisory && (
                    <div
                      style={{
                        display: "flex",
                        flexWrap: "wrap",
                        gap: 8,
                        marginTop: 8,
                        fontSize: "0.78rem",
                      }}
                      className="muted"
                    >
                      <span>IMDb Advisory:</span>
                      <span>
                        Sex/Nudity <strong>{manifest.advisory.sex_nudity_severity}</strong>
                      </span>
                      <span>·</span>
                      <span>
                        Profanity <strong>{manifest.advisory.profanity_severity}</strong>
                      </span>
                      <span>·</span>
                      <span>
                        Violence <strong>{manifest.advisory.violence_severity}</strong>
                      </span>
                    </div>
                  )}
                </div>

                <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
                  <select
                    className="select"
                    value={activeProfileId}
                    onChange={(e) => setActiveProfileId(e.target.value)}
                    aria-label="Preview with House Rules profile"
                  >
                    {profiles.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                  <button
                    className="btn btn-primary"
                    disabled={rendering}
                    onClick={async () => {
                      setRendering(true);
                      try {
                        await onQueueRenderOnly();
                      } finally {
                        setRendering(false);
                      }
                    }}
                  >
                    <Sparkles size={14} /> Splice Clean Cut
                  </button>
                </div>
              </div>
            </div>

            {/* 35mm Filmstrip Timeline Scrubber */}
            <div className="filmstrip-panel">
              <div className="filmstrip-top">
                <div>
                  <h3 style={{ fontSize: "1.02rem" }}>35mm Cut Map</h3>
                  <p className="muted small">
                    Click any mark on the reel to jump straight to that moment below.
                  </p>
                </div>
                <div className="filmstrip-legend">
                  <span className="legend-item">
                    <span className="legend-swatch snip" /> Scene Snip
                  </span>
                  <span className="legend-item">
                    <span className="legend-swatch hush" /> Word Hush
                  </span>
                  <span className="legend-item">
                    <span className="legend-swatch kept" /> Kept
                  </span>
                </div>
              </div>

              <div className="filmstrip-shell" role="region" aria-label="Filmstrip timeline">
                <div className="filmstrip-sprockets top" aria-hidden="true" />
                <div className="filmstrip-track">
                  {manifest.visual_intervals.map((iv) => {
                    const ov = overrideMap.get(iv.id);
                    const start = ov?.start_sec ?? iv.start_sec;
                    const end = ov?.end_sec ?? iv.end_sec;
                    const leftPct = Math.min(99, Math.max(0, (start / totalDuration) * 100));
                    const widthPct = Math.max(0.7, ((end - start) / totalDuration) * 100);
                    const filtered = activeSkipIds.has(iv.id);
                    return (
                      <button
                        key={iv.id}
                        className={`filmstrip-marker ${filtered ? "visual-snip" : "visual-kept"}`}
                        style={{ left: `${leftPct}%`, width: `${Math.min(100 - leftPct, widthPct)}%` }}
                        onClick={() => jumpToItem(iv.id)}
                        title={`${VISUAL_META[iv.category]?.label ?? iv.category} · ${fmtTime(
                          start
                        )}–${fmtTime(end)} (${filtered ? "Snipped" : "Kept"})`}
                        aria-label={`Jump to visual scene at ${fmtTime(start)}`}
                      />
                    );
                  })}
                  {manifest.audio_hits.map((hit) => {
                    const leftPct = Math.min(99.3, Math.max(0, (hit.start_sec / totalDuration) * 100));
                    const filtered = activeMuteIds.has(hit.id);
                    return (
                      <button
                        key={hit.id}
                        className={`filmstrip-marker ${filtered ? "audio-hush" : "audio-kept"}`}
                        style={{ left: `${leftPct}%` }}
                        onClick={() => jumpToItem(hit.id)}
                        title={`"${hit.word}" at ${fmtTime(hit.start_sec)} (${
                          filtered ? "Hushed" : "Kept"
                        })`}
                        aria-label={`Jump to audio hit at ${fmtTime(hit.start_sec)}`}
                      />
                    );
                  })}
                </div>
                <div className="filmstrip-sprockets bottom" aria-hidden="true" />
              </div>

              <div className="filmstrip-scale">
                <span>0:00</span>
                <span>{fmtTime(totalDuration * 0.25)}</span>
                <span>{fmtTime(totalDuration * 0.5)}</span>
                <span>{fmtTime(totalDuration * 0.75)}</span>
                <span>{fmtTime(totalDuration)}</span>
              </div>
            </div>

            {/* Filter Chips */}
            <div
              style={{
                display: "flex",
                flexWrap: "wrap",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 10,
              }}
            >
              <div className="filter-chips">
                {(
                  [
                    ["all", "Show All"],
                    ["filtered", "Snipped & Hushed"],
                    ["kept", "Kept Only"],
                  ] as Array<[StatusFilter, string]>
                ).map(([k, label]) => (
                  <button
                    key={k}
                    className={`chip ${statusFilter === k ? "active" : ""}`}
                    onClick={() => setStatusFilter(k)}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <div className="filter-chips">
                {(
                  [
                    ["both", "Scenes + Dialogue"],
                    ["visual", `Scenes (${manifest.visual_intervals.length})`],
                    ["audio", `Dialogue (${manifest.audio_hits.length})`],
                  ] as Array<[TrackFilter, string]>
                ).map(([k, label]) => (
                  <button
                    key={k}
                    className={`chip ${trackFilter === k ? "active" : ""}`}
                    onClick={() => setTrackFilter(k)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {/* Visual Scenes Section */}
            {trackFilter !== "audio" && (
              <div className="stack-sm">
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <Scissors size={16} style={{ color: "var(--snip)" }} />
                  <h3>Visual Scenes</h3>
                  <span className="pill pill-subtle">{visibleScenes.length}</span>
                </div>

                {manifest.visual_intervals.length === 0 ? (
                  <div className="surface small muted">
                    {manifest.visual_scan_skipped
                      ? manifest.visual_scan_skip_reason ||
                        "Visual GPU scan skipped — IMDb advisory reported no nudity or sex scenes."
                      : "All clear on the picture track — no nudity or explicit scenes spotted."}
                  </div>
                ) : visibleScenes.length === 0 ? (
                  <div className="surface small muted">
                    No visual scenes match the current filter.
                  </div>
                ) : (
                  visibleScenes.map((iv) => {
                    const filtered = activeSkipIds.has(iv.id);
                    const ov = overrideMap.get(iv.id);
                    const curStart = ov?.start_sec ?? iv.start_sec;
                    const curEnd = ov?.end_sec ?? iv.end_sec;
                    const revealed = Boolean(unblurIds[iv.id]);
                    const isOverridden = Boolean(ov);
                    const meta = VISUAL_META[iv.category];

                    return (
                      <article
                        key={iv.id}
                        id={`cut-item-${iv.id}`}
                        className={`cut-card ${filtered ? "state-snip" : ""} ${
                          highlightedId === iv.id ? "highlight-pulse" : ""
                        }`}
                      >
                        {iv.thumbnail_path && (
                          <div className="thumb-frame">
                            <img
                              src={`/api/assets/thumbnails/${iv.thumbnail_path}`}
                              alt="Blurred scene preview"
                              className={`thumb-img ${revealed ? "revealed" : ""}`}
                            />
                            <button
                              className="thumb-peek-btn"
                              onClick={() =>
                                setUnblurIds((u) => ({ ...u, [iv.id]: !u[iv.id] }))
                              }
                            >
                              {revealed ? (
                                <>
                                  <EyeOff size={12} /> Veil
                                </>
                              ) : (
                                <>
                                  <Eye size={12} /> Peek
                                </>
                              )}
                            </button>
                          </div>
                        )}

                        <div className="cut-body">
                          <div className="cut-meta-row">
                            <span className={`pill ${filtered ? "pill-snip" : "pill-subtle"}`}>
                              {filtered ? "Snipped" : "Kept"} · {meta?.label ?? iv.category}
                            </span>
                            <span className="mono">
                              {fmtTime(curStart)} → {fmtTime(curEnd)} (
                              {(curEnd - curStart).toFixed(1)}s)
                            </span>
                            <span className="muted small">
                              {(iv.confidence * 100).toFixed(0)}% conf
                            </span>
                            {isOverridden && <span className="pill pill-accent">Edited</span>}
                          </div>

                          <p className="small secondary-ink">
                            {iv.vlm_description ||
                              iv.nudenet_labels.join(", ") ||
                              meta?.hint ||
                              "Flagged by visual detector."}
                          </p>

                          <div className="cut-actions-row">
                            <div className="nudge-group">
                              <span className="nudge-label">In:</span>
                              <button
                                className="btn btn-xs"
                                onClick={() => onNudgeInterval(iv.id, curStart - 1, curEnd)}
                              >
                                -1s
                              </button>
                              <button
                                className="btn btn-xs"
                                onClick={() =>
                                  onNudgeInterval(iv.id, Math.min(curEnd - 0.5, curStart + 1), curEnd)
                                }
                              >
                                +1s
                              </button>
                              <span className="nudge-label" style={{ marginLeft: 6 }}>
                                Out:
                              </span>
                              <button
                                className="btn btn-xs"
                                onClick={() =>
                                  onNudgeInterval(iv.id, curStart, Math.max(curStart + 0.5, curEnd - 1))
                                }
                              >
                                -1s
                              </button>
                              <button
                                className="btn btn-xs"
                                onClick={() => onNudgeInterval(iv.id, curStart, curEnd + 1)}
                              >
                                +1s
                              </button>
                              {isOverridden && (
                                <button
                                  className="btn btn-ghost btn-xs"
                                  onClick={() => onResetOverride(iv.id)}
                                  title="Reset manual override for this scene"
                                >
                                  <RotateCcw size={12} /> Reset
                                </button>
                              )}
                            </div>

                            <button
                              className={`btn btn-sm ${filtered ? "" : "btn-danger-soft"}`}
                              onClick={() => onToggleOverride(iv.id, "visual", filtered)}
                            >
                              {filtered ? "Keep Scene" : "Snip Scene"}
                            </button>
                          </div>
                        </div>
                      </article>
                    );
                  })
                )}
              </div>
            )}

            {/* Audio Dialogue Section */}
            {trackFilter !== "visual" && (
              <div className="stack-sm">
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <VolumeX size={16} style={{ color: "var(--accent)" }} />
                  <h3>Dialogue &amp; Profanity</h3>
                  <span className="pill pill-subtle">{visibleAudio.length}</span>
                </div>

                {manifest.audio_hits.length === 0 ? (
                  <div className="surface small muted">
                    Squeaky-clean script — no profanity detected on the audio track.
                  </div>
                ) : visibleAudio.length === 0 ? (
                  <div className="surface small muted">
                    No dialogue moments match the current filter.
                  </div>
                ) : (
                  visibleAudio.map((hit) => {
                    const filtered = activeMuteIds.has(hit.id);
                    const isOverridden = overrideMap.has(hit.id);
                    const meta = AUDIO_META[hit.category];

                    return (
                      <div
                        key={hit.id}
                        id={`cut-item-${hit.id}`}
                        className={`audio-row ${filtered ? "state-hush" : ""} ${
                          highlightedId === hit.id ? "highlight-pulse" : ""
                        }`}
                      >
                        <div style={{ flex: 1, minWidth: 220 }}>
                          <div className="cut-meta-row" style={{ marginBottom: 4 }}>
                            <span className="mono">{fmtTime(hit.start_sec)}</span>
                            <strong>{hit.word}</strong>
                            <span className={`pill ${filtered ? "pill-accent" : "pill-subtle"}`}>
                              {filtered ? "Hushed" : "Kept"} · {meta?.label ?? hit.category}
                            </span>
                            {hit.llm_keep_reason && (
                              <span className="pill pill-ok">Context: {hit.llm_keep_reason}</span>
                            )}
                            {isOverridden && <span className="pill pill-subtle">Edited</span>}
                          </div>
                          <HighlightedContext text={hit.context_text} word={hit.word} />
                        </div>

                        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                          {hit.clip_path && (
                            <audio
                              controls
                              preload="none"
                              className="mini-audio"
                              src={`/api/assets/clips/${hit.clip_path}`}
                            />
                          )}
                          {isOverridden && (
                            <button
                              className="btn btn-ghost btn-xs"
                              onClick={() => onResetOverride(hit.id)}
                              title="Reset to profile rule"
                            >
                              <RotateCcw size={12} />
                            </button>
                          )}
                          <button
                            className={`btn btn-sm ${filtered ? "" : "btn-primary"}`}
                            onClick={() => onToggleOverride(hit.id, "audio", filtered)}
                          >
                            {filtered ? (
                              <>
                                <Volume2 size={13} /> Keep
                              </>
                            ) : (
                              <>
                                <VolumeX size={13} /> Hush
                              </>
                            )}
                          </button>
                        </div>
                      </div>
                    );
                  })
                )}
              </div>
            )}
          </>
        ) : (
          <div className="surface muted">
            Pick a reel on the left to step up to the cutting table.
          </div>
        )}
      </div>
    </section>
  );
}
