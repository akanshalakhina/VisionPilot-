import { money, percent, whole } from "../format.js";

const W = 460;
const LEFT = 58;
const RIGHT = 12;
const ROW = 36;

const VARIANT_COLORS = {
  "Ad A": "#3b82f6",
  "Ad B": "#0ea5e9",
  "Ad C": "#10b981",
  "Ad D": "#f59e0b",
  "Ad E": "#8b5cf6",
};

function CredibleChart({ variants, level }) {
  const top = Math.max(...variants.map((v) => v.ctr_high), 0.05);
  const max = Math.ceil((top * 1.1) / 0.05) * 0.05;
  const x = (value) => LEFT + (value / max) * (W - LEFT - RIGHT);
  const ticks = Array.from({ length: Math.round(max / 0.05) + 1 }, (_, i) => i * 0.05).filter(
    (_, i, all) => all.length <= 8 || i % 2 === 0
  );
  const height = 28 + variants.length * ROW;

  return (
    <div className="chart-wrapper">
      <svg
        viewBox={`0 0 ${W} ${height}`}
        role="img"
        aria-label={`Posterior CTR estimates with ${level}% credible intervals`}
        className="scientific-chart"
      >
        {ticks.map((tick) => (
          <g key={tick}>
            <line x1={x(tick)} x2={x(tick)} y1={6} y2={height - 20} className="chart-gridline" />
            <text x={x(tick)} y={height - 6} textAnchor="middle" className="chart-axis-label">
              {Math.round(tick * 100)}%
            </text>
          </g>
        ))}
        {variants.map((variant, i) => {
          const y = 20 + i * ROW;
          const color = VARIANT_COLORS[variant.name] || "#3b82f6";
          return (
            <g key={variant.name}>
              <text x={LEFT - 8} y={y + 4} textAnchor="end" className="chart-variant-label">
                {variant.name}
              </text>
              <line
                x1={x(variant.ctr_low)}
                x2={x(variant.ctr_high)}
                y1={y}
                y2={y}
                stroke={color}
                className="chart-interval-bar"
              />
              <circle cx={x(variant.estimated_ctr)} cy={y} r={4.5} fill={color} className="chart-point" />
            </g>
          );
        })}
      </svg>
      <div className="chart-legend-row">
        <span>Point: Posterior Mean CTR</span>
        <span>Bar: {level}% Credible Range</span>
      </div>
    </div>
  );
}

export default function Learned({ state }) {
  const seen = state.variants.some((variant) => variant.impressions_seen > 0);

  let bestVariant = null;
  let maxCtr = -1;
  state.variants.forEach((v) => {
    if (v.impressions_seen > 0 && v.estimated_ctr > maxCtr) {
      maxCtr = v.estimated_ctr;
      bestVariant = v.name;
    }
  });

  return (
    <section className="card analytics-card">
      <div className="card-header">
        <div>
          <h2>Posterior Belief Distributions</h2>
          <p className="muted small">Bayesian parameters updated recursively following each round.</p>
        </div>
      </div>

      {seen ? (
        <>
          <CredibleChart variants={state.variants} level={state.credible_interval_percent} />

          <table className="data-table">
            <thead>
              <tr>
                <th>Variant</th>
                <th>Estimated CTR</th>
                <th>Observations</th>
              </tr>
            </thead>
            <tbody>
              {state.variants.map((variant) => {
                const isBest = variant.name === bestVariant;
                return (
                  <tr key={variant.name} className={isBest ? "row-highlight" : ""}>
                    <td>
                      <span className="variant-cell-name">{variant.name}</span>
                      {isBest && <span className="cell-pill">Top Performer</span>}
                    </td>
                    <td>
                      <strong>{percent(variant.estimated_ctr)}</strong>
                      <span className="muted small"> ({percent(variant.ctr_low)} - {percent(variant.ctr_high)})</span>
                    </td>
                    <td>
                      {whole(variant.clicks_seen)} / {whole(variant.impressions_seen)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </>
      ) : (
        <div className="empty-state-box">
          <p className="empty-state-title">No Observation History</p>
          <p className="muted small">Execute approved campaigns to calibrate the posterior distributions.</p>
        </div>
      )}

      {state.history.length > 0 && (
        <div className="history-block">
          <h3>Execution History</h3>
          <table className="data-table">
            <thead>
              <tr>
                <th>Round</th>
                <th>Spend</th>
                <th>Clicks</th>
                <th>Best Variant</th>
              </tr>
            </thead>
            <tbody>
              {[...state.history].reverse().map((entry) => (
                <tr key={entry.run_id}>
                  <td>#{entry.run_id}</td>
                  <td>{money(entry.spend)}</td>
                  <td><span className="text-success">{whole(entry.total_clicks)}</span></td>
                  <td><span className="cell-pill">{entry.best_variant}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
