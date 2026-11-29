interface BrandMarkProps {
  size?: number;
}

/** Custom CleanFlix cinema ticket-stub mark with a clean-cut sparkle punch. */
export function BrandMark({ size = 34 }: BrandMarkProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 36 36"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <rect
        x="1"
        y="1"
        width="34"
        height="34"
        rx="10"
        fill="var(--surface-elevated)"
        stroke="var(--accent-border)"
        strokeWidth="1.5"
      />
      <path
        d="M6.5 11.5A2.5 2.5 0 0 1 9 9h18a2.5 2.5 0 0 1 2.5 2.5v2.7a3.3 3.3 0 0 0 0 7.6v2.7A2.5 2.5 0 0 1 27 27H9a2.5 2.5 0 0 1-2.5-2.5v-2.7a3.3 3.3 0 0 0 0-7.6v-2.7Z"
        fill="var(--accent)"
      />
      <line
        x1="12.5"
        y1="11.2"
        x2="12.5"
        y2="24.8"
        stroke="var(--accent-ink)"
        strokeWidth="1.2"
        strokeDasharray="2 2.2"
        strokeLinecap="round"
        opacity="0.45"
      />
      <path
        d="M20.5 12.6L21.95 16.55L25.9 18L21.95 19.45L20.5 23.4L19.05 19.45L15.1 18L19.05 16.55L20.5 12.6Z"
        fill="var(--accent-ink)"
      />
    </svg>
  );
}
