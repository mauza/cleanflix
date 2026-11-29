import { LogIn, Sparkles } from "lucide-react";
import { BrandMark } from "./BrandMark";

interface LoginViewProps {
  checking?: boolean;
  signingIn?: boolean;
  error?: string | null;
  onSignIn?: () => void;
}

export function LoginView({ checking, signingIn, error, onSignIn }: LoginViewProps) {
  return (
    <div className="login-shell">
      <div className="ticket-booth-card animate-in">
        <div className="marquee-bulbs" aria-hidden="true">
          <span />
          <span />
          <span />
          <span />
          <span />
          <span />
          <span />
        </div>

        <BrandMark size={48} />

        <div>
          <h1 className="login-title">CleanFlix</h1>
          <p className="login-sub" style={{ marginTop: 6 }}>
            {checking
              ? "Warming up the projector and checking your pass…"
              : "Welcome to your family screening room. Flash your Plex owner pass to step into the booth."}
          </p>
        </div>

        {!checking && (
          <>
            {error && <div className="auth-error">{error}</div>}

            <button
              className="btn btn-primary login-cta"
              onClick={onSignIn}
              disabled={signingIn}
            >
              {signingIn ? (
                <>
                  <Sparkles size={16} /> Waiting on Plex window…
                </>
              ) : (
                <>
                  <LogIn size={16} /> Sign in with Plex
                </>
              )}
            </button>

            <div className="login-divider" />

            <div className="login-features">
              <div>
                <strong>Originals Safe</strong>
                Saved as Plex Editions
              </div>
              <div>
                <strong>Vocal Hush</strong>
                Score keeps playing
              </div>
              <div>
                <strong>Owner Only</strong>
                Private home booth
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
