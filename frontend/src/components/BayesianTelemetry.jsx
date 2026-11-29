import { useState, useMemo } from "react";
import { buildVariantColorMap } from "../armColors.js";
import { percent, whole } from "../format.js";

// Lanczos log-gamma approximation to evaluate Beta PDF accurately without overflow
function logGamma(z) {
  const g = 7;
  const c = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.138571095857209,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  z -= 1;
  let base = c[0];
  for (let i = 1; i < g + 2; i++) {
    base += c[i] / (z + i);
  }
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(base);
}

function betaPdf(x, a, b) {
  if (x <= 0 || x >= 1) return 0;
  const logBeta = logGamma(a) + logGamma(b) - logGamma(a + b);
  const logPdf = (a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - logBeta;
  return Math.exp(logPdf);
}

// Deterministic Mulberry32 PRNG so Monte Carlo P(Optimal) stays reproducible across renders
function createSeededRng(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function nextNormal(rng) {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

export default function BayesianTelemetry({ state }) {
  const [selectedVariant, setSelectedVariant] = useState(null);
  const [hoverCtr, setHoverCtr] = useState(null);
  const variants = state?.variants || [];
  const level = state?.credible_interval_percent || 90;

  const seenVariants = useMemo(
    () => variants.filter((v) => v.impressions_seen > 0 && v.estimated_ctr != null),
    [variants]
  );

  const bestVariant = useMemo(() => {
    if (!seenVariants.length) return null;
    return seenVariants.reduce((best, cur) => (cur.estimated_ctr > best.estimated_ctr ? cur : best), seenVariants[0]);
  }, [seenVariants]);

  const totalImpressions = variants.reduce((s, v) => s + (v.impressions_seen || 0), 0);
  const totalClicks = variants.reduce((s, v) => s + (v.clicks_seen || 0), 0);
  const blendedCtr = totalImpressions > 0 ? totalClicks / totalImpressions : 0;

  const ctrSpread = useMemo(() => {
    if (seenVariants.length < 2) return null;
    const minCtr = Math.min(...seenVariants.map((v) => v.estimated_ctr));
    const maxCtr = Math.max(...seenVariants.map((v) => v.estimated_ctr));
    return maxCtr - minCtr;
  }, [seenVariants]);

  // Deterministic 4,000-draw Monte Carlo approximation matching BanditMemory.thompson_shares
  const optimalProbabilities = useMemo(() => {
    if (!variants.length) return {};
    const draws = 4000;
    const rng = createSeededRng(42);
    const stats = variants.map((v) => {
      const a = Math.max(1, 1 + (v.clicks_seen || 0));
      const b = Math.max(1, 1 + ((v.impressions_seen || 0) - (v.clicks_seen || 0)));
      const mean = a / (a + b);
      const variance = (a * b) / ((a + b) * (a + b) * (a + b + 1));
      return { name: v.name, mean, std: Math.sqrt(variance) };
    });

    const wins = Object.fromEntries(variants.map((v) => [v.name, 0]));
    for (let i = 0; i < draws; i++) {
      let maxVal = -Infinity;
      let winner = stats[0].name;
      for (let j = 0; j < stats.length; j++) {
        const sample = stats[j].mean + stats[j].std * nextNormal(rng);
        if (sample > maxVal) {
          maxVal = sample;
          winner = stats[j].name;
        }
      }
      wins[winner] += 1;
    }

    const probs = {};
    variants.forEach((v) => {
      probs[v.name] = wins[v.name] / draws;
    });
    return probs;
  }, [variants]);

  const variantColors = useMemo(
    () =>
      buildVariantColorMap(
        variants.map((v) => v.name),
        (name) => variants.find((v) => v.name === name)?.estimated_ctr ?? 0
      ),
    [variants]
  );

  // Domain bounding scaled cleanly around observed credible bounds
  const chartDomain = useMemo(() => {
    if (!seenVariants.length) return { minX: 0, maxX: 0.5, maxY: 6 };
    const maxHigh = Math.max(...seenVariants.map((v) => v.ctr_high || v.estimated_ctr || 0.35));
    const minLow = Math.min(...seenVariants.map((v) => v.ctr_low || v.estimated_ctr || 0.05));
    const minX = Math.max(0, Math.floor((minLow - 0.03) * 20) / 20);
    const maxX = Math.min(1, Math.ceil((maxHigh + 0.03) * 20) / 20);

    let maxY = 1;
    const steps = 120;
    variants.forEach((v) => {
      if (selectedVariant && selectedVariant !== v.name) return;
      const a = Math.max(1, 1 + (v.clicks_seen || 0));
      const b = Math.max(1, 1 + ((v.impressions_seen || 0) - (v.clicks_seen || 0)));
      for (let i = 0; i <= steps; i++) {
        const xVal = minX + (i / steps) * (maxX - minX);
        const yVal = betaPdf(xVal, a, b);
        if (Number.isFinite(yVal) && yVal > maxY) maxY = yVal;
      }
    });
    return { minX, maxX: Math.max(minX + 0.1, maxX), maxY: maxY * 1.12 };
  }, [variants, seenVariants, selectedVariant]);

  const SVG_W = 760;
  const SVG_H = 300;
  const PAD_L = 48;
  const PAD_R = 20;
  const PAD_T = 18;
  const PAD_B = 36;
  const PLOT_W = SVG_W - PAD_L - PAD_R;
  const PLOT_H = SVG_H - PAD_T - PAD_B;

  const toX = (val) =>
    PAD_L + ((val - chartDomain.minX) / (chartDomain.maxX - chartDomain.minX)) * PLOT_W;
  const toY = (val) =>
    PAD_T + PLOT_H - (val / chartDomain.maxY) * PLOT_H;

  const xTicks = useMemo(() => {
    const span = chartDomain.maxX - chartDomain.minX;
    const step = span <= 0.16 ? 0.02 : span <= 0.35 ? 0.05 : 0.1;
    const out = [];
    for (let t = Math.ceil(chartDomain.minX / step) * step; t <= chartDomain.maxX + 1e-6; t += step) {
      out.push(Number(t.toFixed(4)));
    }
    return out;
  }, [chartDomain]);

  const curves = useMemo(() => {
    const steps = 150;
    return variants.map((v) => {
      const a = Math.max(1, 1 + (v.clicks_seen || 0));
      const b = Math.max(1, 1 + ((v.impressions_seen || 0) - (v.clicks_seen || 0)));
      const points = [];
      for (let i = 0; i <= steps; i++) {
        const xVal = chartDomain.minX + (i / steps) * (chartDomain.maxX - chartDomain.minX);
        const yVal = betaPdf(xVal, a, b);
        points.push({ x: toX(xVal), y: toY(Math.min(chartDomain.maxY, yVal)) });
      }
      const pathD = points.reduce(
        (acc, pt, i) => `${acc} ${i === 0 ? "M" : "L"} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`,
        ""
      );
      const areaD = `${pathD} L ${points[points.length - 1].x.toFixed(1)} ${(PAD_T + PLOT_H).toFixed(1)} L ${points[0].x.toFixed(1)} ${(PAD_T + PLOT_H).toFixed(1)} Z`;

      const mean = v.estimated_ctr ?? a / (a + b);
      const peakX = toX(mean);
      const peakY = toY(Math.min(chartDomain.maxY, betaPdf(mean, a, b)));

      return {
        variant: v.name,
        a,
        b,
        color: variantColors[v.name] || { stroke: "#087A4B", fill: "rgba(8,122,75,0.12)" },
        pathD,
        areaD,
        peakX,
        peakY,
        lowX: v.ctr_low != null ? toX(v.ctr_low) : null,
        highX: v.ctr_high != null ? toX(v.ctr_high) : null,
      };
    });
  }, [variants, chartDomain, variantColors]);

  const handleSvgMouseMove = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * SVG_W;
    if (relX < PAD_L || relX > PAD_L + PLOT_W) {
      setHoverCtr(null);
      return;
    }
    const frac = (relX - PAD_L) / PLOT_W;
    setHoverCtr(chartDomain.minX + frac * (chartDomain.maxX - chartDomain.minX));
  };

  const focusedVariantObj = variants.find((v) => v.name === selectedVariant) || null;

  return (
    <div className="telemetry-workspace">
      <div className="section-masthead">
        <div>
          <h1 className="section-title">Bayesian Telemetry</h1>
          <p className="section-description">
            Conjugate Beta(α, β) click-rate posteriors across {variants.length} ad variants updated from SQLite
            observations
          </p>
        </div>

        <div className="masthead-badge-strip tabular-nums">
          <span className="masthead-chip">Thompson Sampling</span>
          <span className="masthead-chip">Floor {percent(state?.exploration_floor ?? 0.01, 1)}</span>
          <span className="masthead-chip">{level}% CI</span>
        </div>
      </div>

      {/* Unified Telemetry Strip */}
      <section className="portfolio-summary-strip" aria-label="Posterior summary">
        <div className="summary-cell">
          <span className="summary-label">Leading arm</span>
          <div className="summary-value-row tabular-nums">
            <span className="summary-value text-green">{bestVariant ? bestVariant.name : "—"}</span>
            {bestVariant && (
              <span className="summary-chip-green">{percent(bestVariant.estimated_ctr)} CTR</span>
            )}
          </div>
          <span className="summary-caption tabular-nums">
            {bestVariant
              ? `P(Optimal): ${percent(optimalProbabilities[bestVariant.name] || 0)} across 4,000 draws`
              : "Awaiting first run execution"}
          </span>
        </div>

        <div className="summary-cell">
          <span className="summary-label">Observed impressions</span>
          <div className="summary-value-row tabular-nums">
            <span className="summary-value">{whole(totalImpressions)}</span>
          </div>
          <span className="summary-caption">Cumulative simulated exposures across {variants.length} arms</span>
        </div>

        <div className="summary-cell">
          <span className="summary-label">Observed clicks</span>
          <div className="summary-value-row tabular-nums">
            <span className="summary-value">{whole(totalClicks)}</span>
          </div>
          <span className="summary-caption">
            Recorded in <code>visionpilot.db</code> memory store
          </span>
        </div>

        <div className="summary-cell">
          <span className="summary-label">Portfolio CTR</span>
          <div className="summary-value-row tabular-nums">
            <span className="summary-value">{totalImpressions > 0 ? percent(blendedCtr) : "—"}</span>
          </div>
          <span className="summary-caption tabular-nums">
            {ctrSpread != null
              ? `${percent(ctrSpread)} spread between top and bottom arm`
              : "Uniform prior Beta(1, 1) active"}
          </span>
        </div>
      </section>

      {/* Asymmetric Primary Visualization (~65%) + Companion Credible Interval List (~35%) */}
      <div className="telemetry-charts-grid">
        {/* LEFT: Primary Beta PDF Chart */}
        <div className="chart-panel-card">
          <div className="chart-panel-header">
            <div className="chart-header-top">
              <div>
                <h2 className="chart-title">Posterior probability density</h2>
                <p className="chart-subtitle">
                  {focusedVariantObj
                    ? `Focused on ${focusedVariantObj.name} with ${level}% credible interval shaded`
                    : "Select a variant or hover along the curve to inspect density"}
                </p>
              </div>
              {hoverCtr != null && (
                <div className="chart-hover-readout tabular-nums">
                  CTR: <span className="font-medium">{percent(hoverCtr, 1)}</span>
                </div>
              )}
            </div>

            <div className="chart-legend-pills" role="group" aria-label="Filter variants in PDF chart">
              <button
                type="button"
                className={`legend-pill ${selectedVariant === null ? "active" : ""}`}
                onClick={() => setSelectedVariant(null)}
                aria-pressed={selectedVariant === null}
              >
                All variants
              </button>
              {variants.map((v) => {
                const palette = variantColors[v.name] || { stroke: "#087A4B" };
                const isActive = selectedVariant === v.name;
                return (
                  <button
                    key={v.name}
                    type="button"
                    className={`legend-pill ${isActive ? "active" : ""}`}
                    onClick={() => setSelectedVariant(isActive ? null : v.name)}
                    aria-pressed={isActive}
                  >
                    <span className="legend-dot" style={{ backgroundColor: palette.stroke }} aria-hidden="true" />
                    <span>{v.name}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="chart-svg-container">
            <svg
              viewBox={`0 0 ${SVG_W} ${SVG_H}`}
              className="telemetry-svg"
              role="img"
              aria-label="Beta posterior probability density chart"
              onMouseMove={handleSvgMouseMove}
              onMouseLeave={() => setHoverCtr(null)}
            >
              {/* Y Gridlines + Labels */}
              {[0, 0.25, 0.5, 0.75, 1.0].map((frac) => {
                const y = PAD_T + PLOT_H * (1 - frac);
                const val = chartDomain.maxY * frac;
                return (
                  <g key={frac}>
                    {frac > 0 && (
                      <line
                        x1={PAD_L}
                        y1={y}
                        x2={PAD_L + PLOT_W}
                        y2={y}
                        stroke="rgba(23, 37, 31, 0.08)"
                        strokeDasharray="3 3"
                      />
                    )}
                    <text
                      x={PAD_L - 8}
                      y={y + 3}
                      textAnchor="end"
                      className="svg-axis-label tabular-nums"
                    >
                      {val.toFixed(0)}
                    </text>
                  </g>
                );
              })}

              {/* X Axis baseline & ticks */}
              <line
                x1={PAD_L}
                y1={PAD_T + PLOT_H}
                x2={PAD_L + PLOT_W}
                y2={PAD_T + PLOT_H}
                stroke="rgba(23, 37, 31, 0.20)"
              />
              {xTicks.map((tick) => {
                const x = toX(tick);
                return (
                  <g key={tick}>
                    <line x1={x} y1={PAD_T + PLOT_H} x2={x} y2={PAD_T + PLOT_H + 5} stroke="rgba(23, 37, 31, 0.20)" />
                    <text
                      x={x}
                      y={PAD_T + PLOT_H + 18}
                      textAnchor="middle"
                      className="svg-axis-label tabular-nums"
                    >
                      {(tick * 100).toFixed(0)}%
                    </text>
                  </g>
                );
              })}

              {/* Highlighted Credible Interval Band when 1 variant is focused */}
              {selectedVariant &&
                curves
                  .filter((c) => c.variant === selectedVariant && c.lowX != null && c.highX != null)
                  .map((c) => (
                    <g key={`ci-${c.variant}`}>
                      <rect
                        x={c.lowX}
                        y={PAD_T}
                        width={Math.max(2, c.highX - c.lowX)}
                        height={PLOT_H}
                        fill={c.color.fill}
                      />
                      <line x1={c.lowX} y1={PAD_T} x2={c.lowX} y2={PAD_T + PLOT_H} stroke={c.color.stroke} strokeDasharray="3 3" opacity="0.6" />
                      <line x1={c.highX} y1={PAD_T} x2={c.highX} y2={PAD_T + PLOT_H} stroke={c.color.stroke} strokeDasharray="3 3" opacity="0.6" />
                    </g>
                  ))}

              {/* Beta Curves */}
              {curves.map((c) => {
                if (selectedVariant && selectedVariant !== c.variant) return null;
                return (
                  <g key={c.variant}>
                    <path d={c.areaD} fill={c.color.fill} />
                    <path d={c.pathD} fill="none" stroke={c.color.stroke} strokeWidth={2} />
                    {Number.isFinite(c.peakX) && Number.isFinite(c.peakY) && (
                      <circle
                        cx={c.peakX}
                        cy={c.peakY}
                        r={3.5}
                        fill={c.color.stroke}
                        stroke="#FFFFFF"
                        strokeWidth={1.5}
                      />
                    )}
                  </g>
                );
              })}

              {/* Interactive Crosshair */}
              {hoverCtr != null && (
                <line
                  x1={toX(hoverCtr)}
                  y1={PAD_T}
                  x2={toX(hoverCtr)}
                  y2={PAD_T + PLOT_H}
                  stroke="#56615B"
                  strokeWidth={1}
                  strokeDasharray="3 3"
                />
              )}
            </svg>
          </div>

          <div className="chart-axis-caption">
            <span>X: Click-through rate</span>
            <span>Y: Posterior density</span>
          </div>
        </div>

        {/* RIGHT: Companion 90% Credible Interval List */}
        <div className="chart-panel-card">
          <div className="chart-panel-header">
            <h2 className="chart-title">{level}% credible intervals</h2>
            <p className="chart-subtitle tabular-nums">
              Domain [{(chartDomain.minX * 100).toFixed(0)}% – {(chartDomain.maxX * 100).toFixed(0)}%] · click row to
              focus curve
            </p>
          </div>

          <div className="forest-plot-container">
            {variants.map((v) => {
              const palette = variantColors[v.name] || { stroke: "#087A4B", fill: "rgba(8,122,75,0.12)" };
              const hasObs = v.impressions_seen > 0 && v.estimated_ctr != null;
              const low = v.ctr_low ?? chartDomain.minX;
              const high = v.ctr_high ?? chartDomain.maxX;
              const mean = v.estimated_ctr ?? 0.5;
              const span = chartDomain.maxX - chartDomain.minX;

              const leftPct = Math.max(0, Math.min(100, ((low - chartDomain.minX) / span) * 100));
              const rightPct = Math.max(0, Math.min(100, ((high - chartDomain.minX) / span) * 100));
              const meanPct = Math.max(0, Math.min(100, ((mean - chartDomain.minX) / span) * 100));
              const isSelected = selectedVariant === v.name;

              return (
                <button
                  key={v.name}
                  type="button"
                  className={`forest-row ${isSelected ? "selected" : ""}`}
                  onClick={() => setSelectedVariant(isSelected ? null : v.name)}
                  aria-pressed={isSelected}
                >
                  <div className="forest-label-area">
                    <span className="legend-dot" style={{ backgroundColor: palette.stroke }} aria-hidden="true" />
                    <span className="forest-variant-name">{v.name}</span>
                  </div>

                  <div className="forest-track" aria-hidden="true">
                    {hasObs && (
                      <>
                        <div
                          className="forest-interval-bar"
                          style={{
                            left: `${leftPct}%`,
                            width: `${Math.max(1.5, rightPct - leftPct)}%`,
                            backgroundColor: palette.fill,
                            borderColor: palette.stroke,
                          }}
                        />
                        <div
                          className="forest-mean-point"
                          style={{ left: `${meanPct}%`, backgroundColor: palette.stroke }}
                        />
                      </>
                    )}
                  </div>

                  <div className="forest-values-area tabular-nums">
                    <span className="forest-mean-val">{hasObs ? percent(v.estimated_ctr) : "—"}</span>
                    <span className="forest-ci-val">
                      {hasObs ? `[${percent(v.ctr_low)}–${percent(v.ctr_high)}]` : "Prior"}
                    </span>
                  </div>
                </button>
              );
            })}

            <div className="forest-axis-row">
              <span aria-hidden="true" />
              <div className="forest-scale-axis tabular-nums">
                {[0, 0.5, 1].map((f) => {
                  const v = chartDomain.minX + f * (chartDomain.maxX - chartDomain.minX);
                  return <span key={f}>{(v * 100).toFixed(0)}%</span>;
                })}
              </div>
              <span aria-hidden="true" />
            </div>
          </div>
        </div>
      </div>

      {/* Parameter & Empirical Evidence Table (No 'Calibrated' pill noise) */}
      <div className="telemetry-table-card">
        <div className="table-card-header">
          <h2 className="chart-title">Posterior parameters</h2>
          <p className="chart-subtitle">
            Conjugate counts stored in SQLite (<code>α = 1 + clicks</code>,{" "}
            <code>β = 1 + impressions − clicks</code>) with 4,000-draw Thompson Monte Carlo P(Optimal)
          </p>
        </div>

        <div className="table-responsive">
          <table className="telemetry-data-table">
            <thead>
              <tr>
                <th>Variant</th>
                <th>Posterior parameters</th>
                <th>Impressions</th>
                <th>Clicks</th>
                <th>Posterior mean</th>
                <th>{level}% credible interval</th>
                <th>P(Optimal)</th>
              </tr>
            </thead>
            <tbody>
              {variants.map((v) => {
                const palette = variantColors[v.name] || { stroke: "#087A4B" };
                const alpha = 1 + (v.clicks_seen || 0);
                const beta = 1 + ((v.impressions_seen || 0) - (v.clicks_seen || 0));
                const isBest = bestVariant?.name === v.name;
                const pOpt = optimalProbabilities[v.name] || 0;

                return (
                  <tr
                    key={v.name}
                    className={`${isBest ? "row-highlight" : ""} ${selectedVariant === v.name ? "row-focused" : ""}`}
                    onClick={() => setSelectedVariant(selectedVariant === v.name ? null : v.name)}
                    style={{ cursor: "pointer" }}
                  >
                    <td>
                      <div className="variant-cell nowrap">
                        <span className="variant-dot" style={{ backgroundColor: palette.stroke }} aria-hidden="true" />
                        <span className="variant-title-cell">{v.name}</span>
                        {isBest && <span className="best-arm-chip">Lead</span>}
                      </div>
                    </td>
                    <td>
                      <code className="distribution-code tabular-nums">
                        Beta({alpha.toLocaleString()}, {beta.toLocaleString()})
                      </code>
                    </td>
                    <td className="tabular-nums">{whole(v.impressions_seen)}</td>
                    <td className="tabular-nums clicks-val">{whole(v.clicks_seen)}</td>
                    <td className="tabular-nums">
                      {v.estimated_ctr != null ? (
                        <span className={`posterior-mean-val ${isBest ? "lead" : ""}`}>
                          {percent(v.estimated_ctr)}
                        </span>
                      ) : (
                        <span className="text-muted">—</span>
                      )}
                    </td>
                    <td className="tabular-nums ci-range-val">
                      {v.ctr_low != null ? `[${percent(v.ctr_low)} – ${percent(v.ctr_high)}]` : "Unobserved"}
                    </td>
                    <td className={`tabular-nums ${isBest ? "font-medium text-green" : ""}`}>{percent(pOpt)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
