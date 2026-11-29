import { useState } from "react";
import { api } from "../api.js";
import { money, percent, whole, when } from "../format.js";
import {
  Clock,
  CheckCircle2,
  XCircle,
  PlayCircle,
  ShieldCheck,
  ChevronDown,
  ChevronRight,
  TrendingUp,
} from "lucide-react";

const VARIANT_COLORS = {
  "Ad A": "#3b82f6", // Blue
  "Ad B": "#0ea5e9", // Electric Cyan
  "Ad C": "#10b981", // Emerald
  "Ad D": "#f59e0b", // Amber
  "Ad E": "#8b5cf6", // Purple
};

function AllocationMatrix({ plan }) {
  const rows = Object.entries(plan.allocation || {});
  const top = Math.max(...rows.map(([, share]) => share), 0.001);

  return (
    <div className="allocation-matrix">
      <div className="allocation-matrix-header">
        <span className="matrix-title">Bandit budget allocation</span>
        <span className="matrix-meta font-tabular">Thompson Sampling · 1.0% floor</span>
      </div>

      {/* Stacked Proportional Bar */}
      <div className="allocation-segmented-bar" role="img" aria-label="Proportional budget allocation bar">
        {rows.map(([name, share]) => (
          <div
            key={name}
            className="bar-segment"
            style={{
              width: `${share * 100}%`,
              backgroundColor: VARIANT_COLORS[name] || "#4b5563",
            }}
            title={`${name}: ${percent(share)} (${money(plan.amounts?.[name] || 0)})`}
          />
        ))}
      </div>

      {/* Structured Arms Data Table */}
      <div className="arms-table-wrap">
        <table className="arms-table">
          <thead>
            <tr>
              <th>Ad variant</th>
              <th className="text-right">Share</th>
              <th className="text-right">Planned capital</th>
              <th className="bar-column">Allocation distribution</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, share]) => {
              const color = VARIANT_COLORS[name] || "#4b5563";
              const amount = plan.amounts?.[name] || 0;
              return (
                <tr key={name}>
                  <td>
                    <div className="variant-cell">
                      <span className="variant-color-dot" style={{ backgroundColor: color }} aria-hidden="true"></span>
                      <span className="variant-label">{name}</span>
                    </div>
                  </td>
                  <td className="text-right font-tabular font-medium">{percent(share)}</td>
                  <td className="text-right font-tabular text-secondary">{money(amount)}</td>
                  <td className="bar-column">
                    <div className="arm-progress-track">
                      <div
                        className="arm-progress-fill"
                        style={{ width: `${(share / top) * 100}%`, backgroundColor: color }}
                      />
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function GroundingStatus({ grounding }) {
  if (!grounding) return null;
  const isClean = grounding.ok;

  return (
    <div className="grounding-badge-strip">
      <div className="grounding-info">
        <ShieldCheck size={13} className={isClean ? "text-success" : "text-warning"} aria-hidden="true" />
        <span className="grounding-text">
          {isClean
            ? `Grounding check: ${grounding.numbers_checked} numerical values verified against model trace`
            : `Grounding alert: ${grounding.ungrounded?.length} unverified values detected`}
        </span>
      </div>
      <span className="grounding-source text-muted">
        Source: {grounding.explanation_source || "deterministic template"}
      </span>
    </div>
  );
}

function ExecutionTelemetry({ result, names }) {
  if (!result || !result.impressions) return null;
  const ids = Object.keys(result.impressions);
  const totalClicks = ids.reduce((sum, id) => sum + (result.clicks[id] || 0), 0);
  const totalImpressions = ids.reduce((sum, id) => sum + (result.impressions[id] || 0), 0);
  const overallCtr = totalImpressions ? totalClicks / totalImpressions : 0;

  let bestId = null;
  let bestCtr = -1;
  ids.forEach((id) => {
    const ctr = result.impressions[id] ? result.clicks[id] / result.impressions[id] : 0;
    if (ctr > bestCtr) {
      bestCtr = ctr;
      bestId = id;
    }
  });

  return (
    <div className="execution-summary-panel">
      <div className="execution-header">
        <span className="execution-title">Realized performance telemetry</span>
        <span className="badge badge-success font-tabular">Simulated round complete</span>
      </div>

      <div className="telemetry-stats-row">
        <div className="telemetry-stat-cell">
          <span className="stat-label">Realized spend</span>
          <span className="stat-value font-tabular">{money(result.spend)}</span>
        </div>
        <div className="telemetry-stat-cell">
          <span className="stat-label">Impressions</span>
          <span className="stat-value font-tabular">{whole(totalImpressions)}</span>
        </div>
        <div className="telemetry-stat-cell">
          <span className="stat-label">Clicks</span>
          <span className="stat-value font-tabular text-success">{whole(totalClicks)}</span>
        </div>
        <div className="telemetry-stat-cell">
          <span className="stat-label">Blended CTR</span>
          <span className="stat-value font-tabular text-accent">{percent(overallCtr)}</span>
        </div>
      </div>

      <div className="execution-table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Ad variant</th>
              <th className="text-right">Impressions</th>
              <th className="text-right">Clicks</th>
              <th className="text-right">Click-through rate</th>
              <th className="text-right">Outcome</th>
            </tr>
          </thead>
          <tbody>
            {ids.map((id) => {
              const isWinner = id === bestId && totalClicks > 0;
              const impressions = result.impressions[id] || 0;
              const clicks = result.clicks[id] || 0;
              const ctr = impressions ? clicks / impressions : 0;
              const name = names[id] ?? `Ad ${Number(id) + 1}`;

              return (
                <tr key={id} className={isWinner ? "row-highlight" : ""}>
                  <td>
                    <span className="variant-name">{name}</span>
                  </td>
                  <td className="text-right font-tabular text-secondary">{whole(impressions)}</td>
                  <td className="text-right font-tabular text-accent">{whole(clicks)}</td>
                  <td className="text-right font-tabular font-semibold">
                    {impressions ? percent(ctr) : "–"}
                  </td>
                  <td className="text-right">
                    {isWinner ? (
                      <span className="tag-leader font-tabular">Leading arm</span>
                    ) : (
                      <span className="text-muted text-xs">Standard</span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function TraceDrawer({ id }) {
  const [trace, setTrace] = useState(null);
  const [isOpen, setIsOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function toggle() {
    if (!isOpen && trace === null) {
      setLoading(true);
      setError("");
      try {
        const runData = await api.run(id);
        setTrace(runData.trace || []);
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    }
    setIsOpen(!isOpen);
  }

  return (
    <div className="trace-drawer">
      <button
        type="button"
        className="trace-toggle"
        onClick={toggle}
        aria-expanded={isOpen}
      >
        {isOpen ? <ChevronDown size={13} aria-hidden="true" /> : <ChevronRight size={13} aria-hidden="true" />}
        <span>Inspect algorithmic tool trace ({trace ? `${trace.length} calls` : "Click to load"})</span>
      </button>

      {isOpen && (
        <div className="trace-body">
          {loading && <p className="text-muted text-xs font-tabular">Loading tool execution trace...</p>}
          {error && <p className="text-danger text-xs font-tabular">{error}</p>}
          {trace && (
            <div className="trace-step-feed">
              {trace.map((step, idx) => (
                <div key={step.id || idx} className="trace-step-row">
                  <div className="trace-step-top">
                    <span className="step-tool-name">{step.id}: {step.tool}</span>
                    <span className={`badge ${step.ok ? "badge-success" : "badge-danger"}`}>
                      {step.ok ? "Success" : "Failed"}
                    </span>
                  </div>
                  <pre className="trace-pre font-tabular">
                    {JSON.stringify(step.result, null, 2)}
                  </pre>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function RunCard({ run, names = [], busy, onApprove, onExecute }) {
  const isWorking = busy !== null && String(busy).endsWith(`:${run.id}`);
  const anyBusy = busy !== null;

  const STATUS_CONFIG = {
    proposed: {
      label: "Pending authorization",
      badgeCls: "badge-warning",
      icon: Clock,
    },
    approved: {
      label: "Authorized by owner",
      badgeCls: "badge-info",
      icon: CheckCircle2,
    },
    executed: {
      label: "Executed in sandbox",
      badgeCls: "badge-success",
      icon: PlayCircle,
    },
    rejected: {
      label: "Rejected by owner",
      badgeCls: "badge-danger",
      icon: XCircle,
    },
  };

  const statusMeta = STATUS_CONFIG[run.status] || {
    label: run.status,
    badgeCls: "badge-neutral",
    icon: Clock,
  };
  const StatusIcon = statusMeta.icon;

  return (
    <article className="campaign-card" aria-labelledby={`run-title-${run.id}`}>
      {/* Card Header */}
      <div className="campaign-card-header">
        <div className="header-left">
          <span className="run-sequence-tag font-tabular">Run #{run.id}</span>
          <span className={`badge ${statusMeta.badgeCls}`}>
            <StatusIcon size={12} aria-hidden="true" />
            <span>{statusMeta.label}</span>
          </span>
          <span className="uplift-tag font-tabular">
            Targeting: Top 30% (+36.4 visits / 1k)
          </span>
        </div>

        <time className="run-timestamp font-tabular text-muted" dateTime={run.ts}>
          {when(run.ts)}
        </time>
      </div>

      {/* Objective & Budget */}
      <div className="campaign-card-body">
        <div className="objective-block">
          <h3 id={`run-title-${run.id}`} className="campaign-objective">
            {run.goal}
          </h3>
          <span className="campaign-strategy-hint">
            Continuous Bayesian allocation with guaranteed exploration floor
          </span>
        </div>

        <div className="capital-block">
          <span className="capital-label">Planned capital</span>
          <span className="capital-value font-tabular">{money(run.budget)}</span>
        </div>
      </div>

      {/* Allocation breakdown */}
      <AllocationMatrix plan={run.plan} />

      {/* Grounding Status */}
      <GroundingStatus grounding={run.grounding} />

      {/* Human-in-the-loop Gate */}
      {run.status === "proposed" && (
        <div className="decision-banner banner-pending">
          <div className="banner-copy">
            <span className="banner-heading">Human authorization required</span>
            <p className="banner-subtext">
              Review the proposed allocation matrix above. No capital will be deployed without explicit sign-off.
            </p>
          </div>
          <div className="banner-actions">
            <button
              type="button"
              className="btn btn-primary"
              disabled={anyBusy}
              onClick={() => onApprove(true)}
            >
              {isWorking ? (
                "Authorizing..."
              ) : (
                <>
                  <CheckCircle2 size={13} aria-hidden="true" />
                  <span>Authorize plan</span>
                </>
              )}
            </button>
            <button
              type="button"
              className="btn btn-danger-outline"
              disabled={anyBusy}
              onClick={() => onApprove(false)}
            >
              <XCircle size={13} aria-hidden="true" />
              <span>Reject</span>
            </button>
          </div>
        </div>
      )}

      {run.status === "approved" && (
        <div className="decision-banner banner-approved">
          <div className="banner-copy">
            <span className="banner-heading">Authorized by owner</span>
            <p className="banner-subtext">
              Plan has been validated and authorized. Ready for evaluation in the AdEnvironment simulator.
            </p>
          </div>
          <div className="banner-actions">
            <button
              type="button"
              className="btn btn-primary"
              disabled={anyBusy}
              onClick={onExecute}
            >
              {isWorking ? (
                "Executing simulation..."
              ) : (
                <>
                  <PlayCircle size={13} aria-hidden="true" />
                  <span>Execute simulation</span>
                </>
              )}
            </button>
          </div>
        </div>
      )}

      {run.status === "rejected" && (
        <div className="decision-banner banner-rejected">
          <span className="banner-heading">Plan rejected by owner</span>
          <p className="banner-subtext">
            This allocation was declined during review. Zero simulated executions were dispatched.
          </p>
        </div>
      )}

      {/* Execution Results if available */}
      {run.result && <ExecutionTelemetry result={run.result} names={names} />}

      {/* Tool Trace Diagnostics */}
      <TraceDrawer id={run.id} />
    </article>
  );
}
