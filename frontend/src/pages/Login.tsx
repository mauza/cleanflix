import { useEffect, useState } from "react";
import { api } from "../api";
import { errorText } from "../state";
import { Problem } from "../ui";

export function Login({ onSignedIn }: { onSignedIn: () => void }) {
  const [waiting, setWaiting] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);

  useEffect(() => {
    if (!waiting) return;
    let stopped = false;
    let timer = 0;
    const poll = async () => {
      try {
        const { authenticated } = await api.signInPoll();
        if (stopped) return;
        if (authenticated) return onSignedIn();
        timer = window.setTimeout(poll, 2000);
      } catch (e) {
        if (stopped) return;
        setProblem(errorText(e));
        setWaiting(false);
      }
    };
    timer = window.setTimeout(poll, 2000);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [waiting, onSignedIn]);

  async function start() {
    setProblem(null);
    // Opened before the request: browsers block a window that opens after an await
    const popup = window.open("", "plex-sign-in", "width=620,height=760");
    try {
      const { url } = await api.signInStart();
      if (popup) popup.location.href = url;
      else window.location.href = url;
      setWaiting(true);
    } catch (e) {
      popup?.close();
      setProblem(errorText(e));
    }
  }

  return (
    <main className="login">
      <img src="/icon.svg" alt="" width={56} height={56} />
      <h1>CleanFlix</h1>
      <p>Makes family-friendly copies of the films in your Plex library. The originals stay as they are.</p>
      {problem && <Problem title="Sign-in did not work">{problem}</Problem>}
      <button className="btn primary" onClick={start}>
        {waiting ? "Open Plex again" : "Sign in with Plex"}
      </button>
      <p className="muted">
        {waiting ? "Finish signing in in the Plex window." : "Only the owner of the Plex server can sign in."}
      </p>
    </main>
  );
}
