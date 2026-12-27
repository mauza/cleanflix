import { AlertTriangle, Check, ChevronDown, Film } from "lucide-react";
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { posterUrl } from "./api";
import { STAGES, about, isRunning, stageOf } from "./format";
import type { Job } from "./types";

export function Poster({ path, width }: { path?: string | null; width: number }) {
  const [failed, setFailed] = useState(false);
  return (
    <span className="poster">
      {path && !failed ? (
        <img src={posterUrl(path, width)} alt="" loading="lazy" decoding="async" onError={() => setFailed(true)} />
      ) : (
        <Film aria-hidden="true" size={28} strokeWidth={1.5} />
      )}
    </span>
  );
}

export interface Option<T extends string> {
  value: T;
  label: string;
  tone?: "clean" | "cut" | "mute";
}

/** One choice out of two to four, all visible. `value: null` shows a mixed group with nothing chosen. */
export function Segmented<T extends string>(props: {
  label: string;
  options: Option<T>[];
  value: T | null;
  onChange: (value: T) => void;
  small?: boolean;
}) {
  const name = useId();
  return (
    <span className={props.small ? "segmented small" : "segmented"} role="radiogroup" aria-label={props.label}>
      {props.options.map((o) => (
        <label key={o.value} data-tone={o.tone}>
          <input
            type="radio"
            name={name}
            checked={props.value === o.value}
            onChange={() => props.onChange(o.value)}
          />
          <span>{o.label}</span>
        </label>
      ))}
    </span>
  );
}

export function Menu({ label, icon, children }: { label: string; icon: ReactNode; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLSpanElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!open) return;
    const outside = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    const escape = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      setOpen(false);
      button.current?.focus();
    };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", escape);
    };
  }, [open]);
  return (
    <span className="menu" ref={root}>
      <button
        ref={button}
        type="button"
        className="btn icon"
        aria-label={label}
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        {icon}
      </button>
      {open && (
        <div
          className="menu-list"
          onClick={(e) => {
            if ((e.target as HTMLElement).closest("button")) setOpen(false);
          }}
        >
          {children}
        </div>
      )}
    </span>
  );
}

export function Dialog(props: { title: string; onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  const title = useId();
  useEffect(() => {
    ref.current?.showModal();
  }, []);
  return (
    <dialog
      ref={ref}
      aria-labelledby={title}
      onClose={props.onClose}
      onClick={(e) => e.target === ref.current && ref.current?.close()}
    >
      <div className="dialog-body">
        <h2 id={title}>{props.title}</h2>
        {props.children}
      </div>
    </dialog>
  );
}

export function Problem(props: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="problem" role="alert">
      <AlertTriangle aria-hidden="true" size={20} />
      <div>
        <strong>{props.title}</strong>
        {props.children && <div>{props.children}</div>}
      </div>
      {props.action}
    </div>
  );
}

/** Why a job failed, in words, with the raw error for whoever has to repair it. */
export function Failure({ job, action }: { job: Job; action?: ReactNode }) {
  return (
    <Problem title={job.stage_message || "This did not finish."} action={action}>
      {job.error && (
        <details>
          <summary>
            <ChevronDown aria-hidden="true" size={18} />
            Technical details
          </summary>
          <code>{job.error}</code>
        </details>
      )}
    </Problem>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <strong>{title}</strong>
      {children && <p>{children}</p>}
    </div>
  );
}

export function Bar({ value, label }: { value: number; label: string }) {
  const percent = Math.round(Math.min(1, Math.max(0, value)) * 100);
  return (
    <span className="bar" role="progressbar" aria-label={label} aria-valuenow={percent} aria-valuemin={0} aria-valuemax={100}>
      <span style={{ transform: `scaleX(${percent / 100})` }} />
    </span>
  );
}

export const timeLeft = (job: Job) =>
  job.eta_sec == null ? "" : isRunning(job) ? `${about(job.eta_sec)} left` : `ready in ${about(job.eta_sec)}`;

/** The steps of a running job, with the finished ones ticked off. */
export function Steps({ job }: { job: Job }) {
  const steps = STAGES.filter((s) => s.key !== "check" || job.job_type !== "render_only");
  const now = steps.findIndex((s) => s.key === stageOf(job));
  return (
    <ol className="steps">
      {steps.map((s, i) => (
        <li key={s.key} data-state={i < now ? "done" : i === now ? "now" : "next"} aria-current={i === now ? "step" : undefined}>
          <span className="step-mark" aria-hidden="true">
            {i < now && <Check size={14} strokeWidth={3} />}
          </span>
          {s.label}
        </li>
      ))}
    </ol>
  );
}

export function Rows({ count, className }: { count: number; className: string }) {
  return (
    <>
      {Array.from({ length: count }, (_, i) => (
        <span key={i} className={`skeleton ${className}`} aria-hidden="true" />
      ))}
    </>
  );
}
