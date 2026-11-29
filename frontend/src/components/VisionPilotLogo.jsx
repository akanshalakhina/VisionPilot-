import { useId } from "react";

export function LogoMark({ size = 34, className = "", decorative = true }) {
  const uid = useId().replace(/:/g, "");
  const leftId = `vp-v-left-${uid}`;
  const rightId = `vp-v-right-${uid}`;
  const bar1Id = `vp-bar-1-${uid}`;
  const bar2Id = `vp-bar-2-${uid}`;
  const bar3Id = `vp-bar-3-${uid}`;

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 100 100"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden={decorative ? "true" : undefined}
      role={decorative ? undefined : "img"}
      aria-label={decorative ? undefined : "VisionPilot mark"}
    >
      <defs>
        <linearGradient id={leftId} x1="20" y1="20" x2="50" y2="90" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#087A4B" />
          <stop offset="100%" stopColor="#064E36" />
        </linearGradient>
        <linearGradient id={rightId} x1="50" y1="90" x2="85" y2="35" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#064E36" />
          <stop offset="100%" stopColor="#087A4B" />
        </linearGradient>
        <linearGradient id={bar1Id} x1="40" y1="55" x2="40" y2="72" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#087A4B" />
          <stop offset="100%" stopColor="#064E36" />
        </linearGradient>
        <linearGradient id={bar2Id} x1="50" y1="45" x2="50" y2="70" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#087A4B" />
          <stop offset="100%" stopColor="#064E36" />
        </linearGradient>
        <linearGradient id={bar3Id} x1="60" y1="36" x2="60" y2="65" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#087A4B" />
          <stop offset="100%" stopColor="#064E36" />
        </linearGradient>
      </defs>

      <path d="M24 22 L39 22 L51 75 C49 84, 43 87, 36 84 L24 35 Z" fill={`url(#${leftId})`} />
      <path d="M36 84 C43 88, 55 88, 62 76 L78 38 L65 39 L51 75 C47 80, 40 81, 36 84 Z" fill={`url(#${rightId})`} />
      <rect x="42" y="55" width="5.5" height="18" rx="1.5" fill={`url(#${bar1Id})`} />
      <rect x="50" y="44" width="5.5" height="27" rx="1.5" fill={`url(#${bar2Id})`} />
      <rect x="58" y="34" width="5.5" height="34" rx="1.5" fill={`url(#${bar3Id})`} />
      <path d="M38 48 C44 32, 60 25, 76 27 C68 29, 50 35, 41 68 Z" fill="#087A4B" opacity="0.85" />
      <path d="M40 45 C48 29, 66 23, 79 26" stroke="#064E36" strokeWidth="2.5" strokeLinecap="round" />
      <path
        d="M80 14 C80 20, 83 23, 89 24 C83 25, 80 28, 80 34 C80 28, 77 25, 71 24 C77 23, 80 20, 80 14 Z"
        fill="#D99A45"
      />
    </svg>
  );
}

export default function VisionPilotLogo({ markSize = 34, showTagline = true, className = "" }) {
  return (
    <div className={`vp-brand-lockup ${className}`}>
      <div className="vp-brand-mark-wrapper">
        <LogoMark size={markSize} decorative={true} />
      </div>
      <div className="vp-brand-text-container">
        <span className="vp-brand-name">VisionPilot</span>
        {showTagline && <span className="vp-brand-tagline">Advertising Intelligence</span>}
      </div>
    </div>
  );
}
