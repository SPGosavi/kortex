export function KortexMark({ size = 22 }: { size?: number }) {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 32 32"
      width={size}
      height={size}
      aria-hidden="true"
      className="wordmark__mark"
    >
      <rect
        x="3"
        y="3"
        width="26"
        height="26"
        rx="4.5"
        fill="var(--color-accent)"
        transform="rotate(12 16 16)"
      />
      <path
        d="M9.5 8.5h3.4v6L18.1 8.5h4.1l-5.8 6.5 6.1 8.5h-4.2l-4.3-6.2-1.1 1.2v5H9.5z"
        fill="var(--color-accent-ink)"
      />
    </svg>
  );
}
