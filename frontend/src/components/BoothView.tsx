import { useMemo, useState } from "react";
import {
  CheckCircle2,
  Clock,
  Cpu,
  Disc3,
  Eye,
  Film,
  Scissors,
  XCircle,
} from "lucide-react";
import { fmtRelativeTime, jobStatusMeta } from "../lib/format";
import type { HealthResponse, JobRecord } from "../types";

type HistoryFilter = "all" | "completed" | "failed";

interface BoothViewProps {
  health: HealthResponse | null;
  jobs: JobRecord[];
  onCancelJob: (jobId: string) => Promise<void>;
  onOpenReview: (mediaId: string) => void;
  onGoToLibrary: () => void;
}

export function BoothView({
  health,
  jobs,
  onCancelJob,
  onOpenReview,
  onGoToLibrary,
}: BoothViewProps) {
  const [historyFilter, setHistoryFilter] = useState<HistoryFilter>("all");

  const activeJobs = useMemo(
    () => jobs.filter((j) => jobStatusMeta(j.status).active),
    [jobs]
  );

  const finishedJobs = useMemo(() => {
    const past = jobs.filter((j) => !jobStatusMeta(j.status).active);
    if (historyFilter === "completed") return past.filter((j) => j.status === "completed");
    if (historyFilter === "failed") return past.filter((j) => j.status === "failed");
    return past;
  }, [jobs, historyFilter]);

  const vramRatio =
    health && health.gpu.total_mib > 0
      ? Math.min(1, Math.max(0, health.gpu.used_mib / health.gpu.total_mib))
      : 0;

  return (
    <section className="stack-lg animate-in">
      <div>
        <h1 style={{ fontSize: "1.65rem" }}>Projection Booth</h1>
        <p className="secondary-ink small" style={{ marginTop: 4 }}>
          Live GPU headroom, multimodal verifier health, and every reel currently rolling through
          CleanFlix.
        </p>
      </div>

      {/* Hardware & Booth Telemetry */}
      {health && (
        <div className="booth-grid">
          <div className="surface">
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <span className="small muted" style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <Cpu size={14} /> Projector GPU
              </span>
              <span className={`pill ${health.gpu.can_run_cuda ? "pill-ok" : "pill-warn"}`}>
                {health.gpu.can_run_cuda ? "Ready" : "Yielding"}
              </span>
            </div>
            <div style={{ fontWeight: 650, fontSize: "1rem", marginTop: 8 }}>
              {health.gpu.name || "CPU Fallback"}
            </div>
            <div className="muted small" style={{ marginTop: 2 }}>
              {health.gpu.available
                ? `${health.gpu.free_mib.toLocaleString()} MiB free of ${health.gpu.total_mib.toLocaleString()} MiB`
                : health.gpu.reason}
            </div>
            {health.gpu.total_mib > 0 && (
              <div className="gauge-track" aria-label="GPU VRAM usage">
                <div
                  className={`gauge-fill ${health.gpu.can_run_cuda ? "ok" : ""}`}
                  style={{ transform: `scaleX(${Math.max(0.03, vramRatio)})` }}
                />
              </div>
            )}
          </div>

          <div className="surface">
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <span className="small muted" style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <Eye size={14} /> Director&rsquo;s Eye (VLM)
              </span>
              <span className={`pill ${health.vlm.reachable ? "pill-ok" : "pill-warn"}`}>
                {health.vlm.reachable ? "Online" : "Offline"}
              </span>
            </div>
            <div style={{ fontWeight: 650, fontSize: "1rem", marginTop: 8 }}>
              {health.vlm.model || "Disabled"}
            </div>
            <p className="muted small" style={{ marginTop: 2 }}>
              Double-checks flagged scenes and tells benign word context from profanity.
            </p>
          </div>

          <div className="surface">
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <span className="small muted" style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <Clock size={14} /> Booth Schedule
              </span>
              <span className="pill pill-subtle">v{health.version}</span>
            </div>
            <div style={{ fontWeight: 650, fontSize: "1rem", marginTop: 8 }}>
              {health.schedule.overnight_only
                ? `Night Owl (${health.schedule.window})`
                : "Open All Hours"}
            </div>
            <p className="muted small" style={{ marginTop: 2 }}>
              {health.schedule.overnight_only
                ? "Auto-runs overnight; manual Clean Now clicks bypass the clock."
                : "Runs anytime while politely yielding if GPU VRAM gets tight."}
            </p>
          </div>
        </div>
      )}

      {/* Active Reels */}
      <div className="stack-sm">
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <Disc3
            size={18}
            style={{ color: "var(--accent)" }}
            className={activeJobs.length > 0 ? "reel-spinning" : ""}
          />
          <h2 style={{ fontSize: "1.22rem" }}>Rolling Now</h2>
          <span className="pill pill-accent">{activeJobs.length}</span>
        </div>

        {activeJobs.length === 0 ? (
          <div className="empty-stage">
            <div className="empty-icon">
              <Film size={24} />
            </div>
            <h3>Projectors are cool and quiet</h3>
            <p>
              No reels are running right now. Head to the Library to queue a movie or season for
              tonight&rsquo;s feature.
            </p>
            <button className="btn btn-primary" onClick={onGoToLibrary}>
              Pick a Feature
            </button>
          </div>
        ) : (
          activeJobs.map((job) => {
            const meta = jobStatusMeta(job.status);
            const pct = Math.round(job.progress * 100);
            return (
              <div key={job.id} className="job-card is-active">
                <div className="job-main">
                  <div className="job-top">
                    <strong>{job.display_name}</strong>
                    <span className={`pill pill-${meta.tone}`}>{meta.label}</span>
                    <span className="pill pill-subtle">
                      {job.job_type === "render_only"
                        ? "Fast Splice"
                        : job.job_type === "detect_only"
                          ? "Scan Only"
                          : "Full Clean"}
                    </span>
                  </div>
                  <div className="small secondary-ink">
                    {job.stage_message || "Warming up the next stage…"}
                  </div>
                  {job.progress > 0 && (
                    <div className="job-progress-row">
                      <div className="gauge-track">
                        <div
                          className="gauge-fill"
                          style={{ transform: `scaleX(${Math.max(0.02, job.progress)})` }}
                        />
                      </div>
                      <span className="mono muted">{pct}%</span>
                    </div>
                  )}
                </div>

                {["queued", "waiting_gpu"].includes(job.status) && (
                  <button
                    className="btn btn-danger-soft btn-sm"
                    onClick={() => onCancelJob(job.id)}
                  >
                    <XCircle size={14} /> Pull from Queue
                  </button>
                )}
              </div>
            );
          })
        )}
      </div>

      {/* Past / Finished Jobs */}
      {jobs.length > activeJobs.length && (
        <div className="stack-sm">
          <div
            style={{
              display: "flex",
              flexWrap: "wrap",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 10,
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <CheckCircle2 size={17} style={{ color: "var(--ok)" }} />
              <h2 style={{ fontSize: "1.22rem" }}>Booth Log</h2>
            </div>

            <div className="filter-chips">
              {(
                [
                  ["all", "All Past"],
                  ["completed", "Ready to Watch"],
                  ["failed", "Snagged"],
                ] as Array<[HistoryFilter, string]>
              ).map(([k, label]) => (
                <button
                  key={k}
                  className={`chip ${historyFilter === k ? "active" : ""}`}
                  onClick={() => setHistoryFilter(k)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          {finishedJobs.length === 0 ? (
            <div className="surface small muted">No past jobs match this filter.</div>
          ) : (
            finishedJobs.map((job) => {
              const meta = jobStatusMeta(job.status);
              return (
                <div key={job.id} className="job-card">
                  <div className="job-main">
                    <div className="job-top">
                      <strong>{job.display_name}</strong>
                      <span className={`pill pill-${meta.tone}`}>{meta.label}</span>
                      <span className="muted small">{fmtRelativeTime(job.updated_at)}</span>
                    </div>
                    {(job.error || job.stage_message) && (
                      <div
                        className="small"
                        style={{ color: job.error ? "var(--snip)" : "var(--ink-muted)" }}
                      >
                        {job.error || job.stage_message}
                      </div>
                    )}
                  </div>

                  {job.status === "completed" && (
                    <button
                      className="btn btn-sm"
                      onClick={() => onOpenReview(job.media_id)}
                    >
                      <Scissors size={13} /> Open in Cutting Room
                    </button>
                  )}
                </div>
              );
            })
          )}
        </div>
      )}
    </section>
  );
}
