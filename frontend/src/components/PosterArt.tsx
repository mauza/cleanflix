import { useState } from "react";
import { posterUrl } from "../api";
import { posterPalette } from "../lib/format";

interface PosterArtProps {
  title: string;
  year?: number | null;
  thumbPath?: string | null;
  subtitle?: string;
}

export function PosterArt({ title, year, thumbPath, subtitle }: PosterArtProps) {
  const [imgFailed, setImgFailed] = useState(false);
  const src = thumbPath && !imgFailed ? posterUrl(thumbPath) : null;
  const palette = posterPalette(title);

  if (src) {
    return (
      <img
        src={src}
        alt={`${title} poster`}
        loading="lazy"
        decoding="async"
        onError={() => setImgFailed(true)}
      />
    );
  }

  return (
    <div
      className="poster-fallback"
      style={{
        background: `radial-gradient(120% 90% at 15% 10%, ${palette.accent}2c, transparent 62%), ${palette.bg}`,
        color: palette.ink,
      }}
    >
      <div style={{ paddingTop: 28 }}>
        <div
          style={{
            width: 28,
            height: 3,
            borderRadius: 99,
            background: palette.accent,
            marginBottom: 10,
          }}
        />
        <div className="poster-fallback-title">{title}</div>
        {subtitle && (
          <div style={{ fontSize: "0.75rem", opacity: 0.72, marginTop: 6 }}>{subtitle}</div>
        )}
      </div>
      <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
          }}
        >
          <span className="poster-fallback-year">{year ?? "FEATURE"}</span>
          <span
            style={{
              fontSize: "0.66rem",
              letterSpacing: "0.08em",
              textTransform: "uppercase",
              color: palette.accent,
              fontWeight: 700,
            }}
          >
            Reel
          </span>
        </div>
        <div className="poster-fallback-sprockets" aria-hidden="true">
          <span />
          <span />
          <span />
          <span />
          <span />
          <span />
        </div>
      </div>
    </div>
  );
}
