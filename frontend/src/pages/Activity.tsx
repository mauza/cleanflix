import { api } from "../api";
import { ago, isActive, isRunning, isWaiting } from "../format";
import { Link, mediaPath } from "../router";
import { errorText, useApp, usePageTitle } from "../state";
import type { Job } from "../types";
import { Bar, Empty, Poster, Steps, timeLeft } from "../ui";

export function Activity() {
  usePageTitle("Activity");
  const { jobs, refreshJobs, toast } = useApp();
  const running = jobs.filter(isRunning);
  const waiting = jobs.filter(isWaiting).sort((a, b) => (a.eta_sec ?? 0) - (b.eta_sec ?? 0));
  const done = jobs.filter((j) => !isActive(j));

  async function act(what: Promise<unknown>, message: string) {
    try {
      await what;
      toast(message);
    } catch (e) {
      toast(errorText(e), "error");
    }
    await refreshJobs();
  }
  const cancel = (job: Job) => (
    <button className="btn small" onClick={() => act(api.cancelJob(job.id), `${job.display_name} cancelled.`)}>
      Cancel
    </button>
  );
  const name = (job: Job) => (
    <Link href={mediaPath(job.media_id)} className="title">
      {job.display_name}
    </Link>
  );

  return (
    <>
      <h1>Activity</h1>
      {!running.length && !waiting.length && (
        <Empty title="Nothing is being cleaned">
          <Link href="/">Pick something in the library</Link> to start.
        </Empty>
      )}

      {running.map((job) => (
        <section key={job.id} className="panel now" aria-label="In progress">
          <Poster path={job.thumb_path} width={240} />
          <div>
            <div className="now-head">
              <h2>{name(job)}</h2>
              {cancel(job)}
            </div>
            <p className="sentence">{timeLeft(job)}</p>
            <Bar value={job.progress} label={`${job.display_name} progress`} />
            <Steps job={job} />
          </div>
        </section>
      ))}

      {waiting.length > 0 && (
        <section>
          <h2>Up next</h2>
          <ul className="rows">
            {waiting.map((job) => (
              <li key={job.id} className="row">
                <Poster path={job.thumb_path} width={80} />
                <span className="row-main">
                  {name(job)}
                  <span className="muted sentence">
                    {job.status === "waiting_gpu" && job.stage_message
                      ? `Waiting for the graphics card. ${job.stage_message}`
                      : timeLeft(job)}
                  </span>
                </span>
                {cancel(job)}
              </li>
            ))}
          </ul>
        </section>
      )}

      {done.length > 0 && (
        <section>
          <h2>Finished</h2>
          <ul className="rows">
            {done.slice(0, 50).map((job) => (
              <li key={job.id} className="row">
                <Poster path={job.thumb_path} width={80} />
                <span className="row-main">
                  {name(job)}
                  <span className={job.status === "failed" ? "status failed" : "muted"}>
                    {job.status === "cancelled" ? "Cancelled" : job.stage_message || "Did not finish."}
                  </span>
                  {job.status === "failed" && <span className="muted">{job.error}</span>}
                </span>
                <time className="muted">{ago(job.finished_at ?? job.updated_at)}</time>
                {job.status !== "completed" && !jobs.some((j) => j.media_id === job.media_id && j.created_at > job.created_at) && (
                  <button
                    className="btn small"
                    onClick={() => act(api.retryJob(job.id), `${job.display_name} is in the queue again.`)}
                  >
                    Try again
                  </button>
                )}
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  );
}
