/**
 * Role-based color assignment keyed to variant performance rank.
 * Leading arm uses VisionPilot pine (#087A4B), runner-up takes brand ochre (#D99A45),
 * and trailing comparison arms step back into neutral stone tones.
 */
const ROLE_STOPS = [
  {
    stroke: "#087A4B",
    fill: "rgba(8, 122, 75, 0.14)",
    dot: "#087A4B",
    bar: "#087A4B",
  },
  {
    stroke: "#C78328",
    fill: "rgba(217, 154, 69, 0.14)",
    dot: "#D99A45",
    bar: "#D99A45",
  },
  {
    stroke: "#4E5A53",
    fill: "rgba(78, 90, 83, 0.10)",
    dot: "#4E5A53",
    bar: "#6E7B74",
  },
  {
    stroke: "#79857E",
    fill: "rgba(121, 133, 126, 0.09)",
    dot: "#79857E",
    bar: "#96A29B",
  },
  {
    stroke: "#A2ACA6",
    fill: "rgba(162, 172, 166, 0.08)",
    dot: "#A2ACA6",
    bar: "#C1C9C4",
  },
];

export function buildVariantColorMap(names, getScore) {
  const ordered = [...names].sort((a, b) => {
    const diff = getScore(b) - getScore(a);
    if (diff !== 0) return diff;
    return a.localeCompare(b);
  });

  const map = {};
  ordered.forEach((name, idx) => {
    map[name] = ROLE_STOPS[Math.min(idx, ROLE_STOPS.length - 1)];
  });
  return map;
}
