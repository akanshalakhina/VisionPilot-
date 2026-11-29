import { useEffect, useMemo, useRef, useState } from "react";
import {
  CheckCircle2,
  XCircle,
  PlayCircle,
  Search,
  AlertCircle,
  ChevronDown,
  ChevronRight,
  Plus,
  X,
} from "lucide-react";
import { api } from "../api.js";
import { buildVariantColorMap } from "../armColors.js";
import { money, percent, whole, when, words } from "../format.js";

function getRunAllocations(run) {
  if (!run?.plan) return [];
  if (Array.isArray(run.plan.allocations)) return run.plan.allocations;
  const alloc = run.plan.allocation || {};
  const amounts = run.plan.amounts || {};
  return Object.keys(alloc).map((variant) => ({
    variant,
    fraction: alloc[variant] || 0,
    amount: amounts[variant] || 0,
  }));
}

export default function CockpitView({
  state,
  health,
  runs = [],
  names = [],
  busy,
  selectedRunId,
  onSelectRun,
  onPlan,
  onApprove,
  onExecute,
  composerOpen,
  onToggleComposer,
}) {
  const [filterStatus, setFilterStatus] = useState("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [hoveredVariant, setHoveredVariant] = useState(null);
  const [traceByRun, setTraceByRun] = useState({});
  const [detailsOpen, setDetailsOpen] = useState(false);

  // Composer form state
  const [goal, setGoal] = useState("Scale regional audience conversions for festive sale");
  const [budget, setBudget] = useState("1000");
  const [formError, setFormError] = useState("");
  const goalInputRef = useRef(null);

  const filteredRuns = useMemo(() => {
    return runs.filter((r) => {
      if (filterStatus === "pending" && r.status !== "proposed" && r.status !== "approved") return false;
      if (filterStatus === "executed" && r.status !== "executed") return false;
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        const matchGoal = (r.goal || "").toLowerCase().includes(q);
        const matchId = `run #${r.id}`.includes(q) || String(r.id) === q;
        return matchGoal || matchId;
      }
      return true;
    });
  }, [runs, filterStatus, searchQuery]);

  const activeRun =
    runs.find((r) => r.id === selectedRunId) ||
    filteredRuns[0] ||
    runs[0] ||
    null;

  // Fetch full trace lazily for selected run so audience cohort & tool steps are 100% real
  useEffect(() => {
    if (!activeRun?.id) return;
    if (activeRun.trace) {
      setTraceByRun((prev) => ({ ...prev, [activeRun.id]: activeRun.trace }));
      return;
    }
    if (traceByRun[activeRun.id]) return;

    let cancelled = false;
    api
      .run(activeRun.id)
      .then((fullRun) => {
        if (!cancelled && fullRun?.trace) {
          setTraceByRun((prev) => ({ ...prev, [activeRun.id]: fullRun.trace }));
        }
      })
      .catch(() => {
        // leave trace empty if unreachable
      });
    return () => {
      cancelled = true;
    };
  }, [activeRun?.id, activeRun?.trace, traceByRun]);

  // Modal focus + Escape key management
  useEffect(() => {
    if (!composerOpen) return undefined;
    setFormError("");
    const prevFocus = document.activeElement;
    const t = setTimeout(() => goalInputRef.current?.focus(), 20);
    const onKeyDown = (e) => {
      if (e.key === "Escape") onToggleComposer(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      clearTimeout(t);
      window.removeEventListener("keydown", onKeyDown);
      if (prevFocus && typeof prevFocus.focus === "function") prevFocus.focus();
    };
  }, [composerOpen, onToggleComposer]);

  const activeTrace = (activeRun && (activeRun.trace || traceByRun[activeRun.id])) || [];
  const rankStep = activeTrace.find((s) => s.tool === "rank_audience" && s.ok)?.result || null;

  // Portfolio aggregates computed strictly from backend state & runs
  const executedRuns = runs.filter((r) => r.status === "executed");
  const totalSimulatedSpend = executedRuns.reduce(
    (sum, r) => sum + (r.result?.spend ?? r.plan?.budget ?? 0),
    0
  );
  const maxCap = state?.max_total_budget ?? 10000;
  const totalClicks = state?.variants?.reduce((sum, v) => sum + (v.clicks_seen || 0), 0) || 0;
  const totalImpressions = state?.variants?.reduce((sum, v) => sum + (v.impressions_seen || 0), 0) || 0;
  const blendedCtr = totalImpressions > 0 ? totalClicks / totalImpressions : null;
  const pendingCount = runs.filter((r) => r.status === "proposed" || r.status === "approved").length;

  const bestVariant = useMemo(() => {
    const seen = (state?.variants || []).filter((v) => v.impressions_seen > 0 && v.estimated_ctr != null);
    if (!seen.length) return null;
    return seen.reduce((best, cur) => (cur.estimated_ctr > best.estimated_ctr ? cur : best), seen[0]);
  }, [state]);

  const activeAllocations = useMemo(() => getRunAllocations(activeRun), [activeRun]);
  const variantColors = useMemo(() => {
    const scores = {};
    (state?.variants || []).forEach((v) => {
      scores[v.name] = v.estimated_ctr ?? 0;
    });
    const list = names.length ? names : Object.keys(scores);
    return buildVariantColorMap(list, (n) => scores[n] ?? 0);
  }, [state, names]);
  const armIndexMap = useMemo(() => {
    const m = {};
    names.forEach((name, idx) => {
      m[name] = String(idx);
    });
    return m;
  }, [names]);

  const handleSubmitPlan = async (e) => {
    e.preventDefault();
    const trimmedGoal = goal.trim();
    const numericBudget = Number(budget);
    if (!trimmedGoal) {
      setFormError("Enter a short description of your campaign objective");
      goalInputRef.current?.focus();
      return;
    }
    if (!Number.isFinite(numericBudget) || numericBudget <= 0) {
      setFormError("Enter a positive budget amount in INR");
      return;
    }
    if (numericBudget > maxCap) {
      setFormError(`Budget exceeds the ${money(maxCap)} safety cap`);
      return;
    }
    setFormError("");
    await onPlan(trimmedGoal, numericBudget);
    onToggleComposer(false);
  };

  const presetValues = [500, 1000, 2500, 5000].filter((val) => val <= maxCap);

  return (
    <div className="cockpit-workspace">
      {/* 1. UNIFIED PORTFOLIO OVERVIEW BAR */}
      <section className="portfolio-summary-strip" aria-label="Portfolio summary">
        <div className="summary-cell">
          <span className="summary-label">Simulated spend</span>
          <div className="summary-value-row tabular-nums">
            <span className="summary-value">{money(totalSimulatedSpend)}</span>
            <span className="summary-unit">/ {money(maxCap)}</span>
          </div>
          <div className="progress-track" aria-hidden="true">
            <div
              className="progress-fill"
              style={{ width: `${Math.min(100, (totalSimulatedSpend / maxCap) * 100)}%` }}
            />
          </div>
          <span className="summary-caption tabular-nums">
            {((totalSimulatedSpend / maxCap) * 100).toFixed(1)}% of single-run cap
          </span>
        </div>

        <div className="summary-cell">
          <span className="summary-label">Leading variant</span>
          <div className="summary-value-row tabular-nums">
            <span className="summary-value text-green">
              {bestVariant ? percent(bestVariant.estimated_ctr) : "—"}
            </span>
            {bestVariant && <span className="summary-chip-green">{bestVariant.name}</span>}
          </div>
          <span className="summary-caption tabular-nums">
            {bestVariant
              ? `${state?.credible_interval_percent || 90}% CI [${percent(bestVariant.ctr_low)} – ${percent(
                  bestVariant.ctr_high
                )}]`
              : "Execute a run to calibrate priors"}
          </span>
        </div>

        <div className="summary-cell">
          <span className="summary-label">Simulator outcomes</span>
          <div className="summary-value-row tabular-nums">
            <span className="summary-value">{whole(totalClicks)}</span>
            <span className="summary-unit">clicks</span>
          </div>
          <span className="summary-caption tabular-nums">
            {totalImpressions > 0
              ? `${whole(totalImpressions)} impressions (${percent(blendedCtr)} blended)`
              : "No impressions dispatched yet"}
          </span>
        </div>

        <div className="summary-cell">
          <span className="summary-label">Decision pipeline</span>
          <div className="summary-value-row tabular-nums">
            <span className="summary-value">{runs.length}</span>
            <span className="summary-unit">campaigns</span>
          </div>
          <span className="summary-caption tabular-nums">
            {pendingCount > 0
              ? `${pendingCount} pending · ${executedRuns.length} executed`
              : `${executedRuns.length} executed · ${runs.filter((r) => r.status === "rejected").length} rejected`}
          </span>
        </div>
      </section>

      {/* 2. MASTER-DETAIL WORKSPACE */}
      <section className="cockpit-master-layout" aria-label="Campaign review workspace">
        {/* LEFT PANE: Campaign Portfolio List */}
        <div className="portfolio-queue-panel">
          <div className="panel-toolbar">
            <div className="search-box">
              <Search size={16} strokeWidth={1.5} className="search-icon" aria-hidden="true" />
              <input
                type="search"
                placeholder="Filter runs"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                aria-label="Filter campaign queue"
              />
            </div>

            <div className="filter-button-group" role="group" aria-label="Filter by campaign status">
              {[
                { key: "all", label: `All (${runs.length})` },
                { key: "pending", label: `Pending (${pendingCount})` },
                { key: "executed", label: `Executed (${executedRuns.length})` },
              ].map((tab) => (
                <button
                  key={tab.key}
                  type="button"
                  className={`filter-btn tabular-nums ${filterStatus === tab.key ? "active" : ""}`}
                  onClick={() => setFilterStatus(tab.key)}
                  aria-pressed={filterStatus === tab.key}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          <div className="queue-list" role="list" aria-label="Campaign runs">
            {filteredRuns.length === 0 ? (
              <div className="queue-empty-state">
                <p className="empty-title">No campaigns match</p>
                <p className="empty-desc">
                  {runs.length === 0
                    ? "Draft your first campaign to generate a Thompson Sampling budget split"
                    : "Clear search filters or draft a new campaign"}
                </p>
                {searchQuery || filterStatus !== "all" ? (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => {
                      setSearchQuery("");
                      setFilterStatus("all");
                    }}
                  >
                    Clear filters
                  </button>
                ) : (
                  <button type="button" className="btn btn-primary btn-sm" onClick={() => onToggleComposer(true)}>
                    <Plus size={16} strokeWidth={1.5} aria-hidden="true" />
                    <span>New campaign</span>
                  </button>
                )}
              </div>
            ) : (
              filteredRuns.map((run) => {
                const isSelected = activeRun?.id === run.id;
                const allocs = getRunAllocations(run);

                return (
                  <button
                    key={run.id}
                    type="button"
                    className={`queue-item-card ${isSelected ? "selected" : ""}`}
                    onClick={() => onSelectRun(run.id)}
                    aria-current={isSelected ? "true" : undefined}
                  >
                    <div className="queue-item-header">
                      <span className="queue-item-id tabular-nums">Run #{run.id}</span>
                      {run.status === "proposed" && (
                        <span className="badge badge-amber">
                          <span className="status-dot" aria-hidden="true" />
                          <span>Pending</span>
                        </span>
                      )}
                      {run.status === "approved" && (
                        <span className="badge badge-blue">
                          <span className="status-dot" aria-hidden="true" />
                          <span>Approved</span>
                        </span>
                      )}
                      {run.status === "executed" && (
                        <span className="badge badge-green">
                          <span className="status-dot" aria-hidden="true" />
                          <span>Executed</span>
                        </span>
                      )}
                      {run.status === "rejected" && (
                        <span className="badge badge-red">
                          <span className="status-dot" aria-hidden="true" />
                          <span>Rejected</span>
                        </span>
                      )}
                    </div>

                    <h3 className="queue-item-title">{run.goal}</h3>

                    <div className="queue-item-footer tabular-nums">
                      <span className="queue-item-budget">{money(run.budget ?? run.plan?.budget ?? 0)}</span>
                      <span className="queue-item-date">{when(run.ts)}</span>
                    </div>

                    {allocs.length > 0 && (
                      <div className="queue-mini-bar" aria-hidden="true">
                        {allocs.map((a) => (
                          <div
                            key={a.variant}
                            className="queue-mini-segment"
                            style={{
                              width: `${(a.fraction || 0) * 100}%`,
                              backgroundColor: variantColors[a.variant]?.bar || "#087A4B",
                            }}
                          />
                        ))}
                      </div>
                    )}
                  </button>
                );
              })
            )}
          </div>
        </div>

        {/* RIGHT PANE: Active Campaign Inspection Console */}
        <div className="campaign-inspector-panel">
          {activeRun ? (
            <div className="inspector-card">
              {/* Top Inspection Header */}
              <div className="inspector-top-banner">
                <div className="banner-left">
                  <div className="banner-tags">
                    <span className="inspector-run-tag tabular-nums">Run #{activeRun.id}</span>
                    {rankStep ? (
                      <span className="cohort-uplift-tag tabular-nums" title={rankStep.data_source}>
                        Top {percent(rankStep.target_fraction, 0)} uplift · +
                        {rankStep.predicted_extra_visits_targeted.toFixed(1)} visits/1k ·{" "}
                        {rankStep.data_source.includes("Criteo") ? "Criteo 20k" : rankStep.data_source}
                      </span>
                    ) : (
                      <span className="cohort-uplift-tag tabular-nums">
                        Target cohort: Top {percent(activeRun.plan?.target_fraction ?? 0.3, 0)} uplift
                      </span>
                    )}
                  </div>
                  <h2 className="inspector-campaign-title">{activeRun.goal}</h2>
                  <p className="inspector-meta-line tabular-nums">
                    Created {when(activeRun.ts)} · {words(activeRun.planner || "rule_based")} planner · Sandbox
                  </p>
                </div>

                <div className="banner-budget-card tabular-nums">
                  <span className="budget-tag-label">Planned budget</span>
                  <span className="budget-tag-val">{money(activeRun.plan?.budget ?? activeRun.budget ?? 0)}</span>
                </div>
              </div>

              {/* Grounding Check Line */}
              {activeRun.grounding && (
                <div
                  className={`verification-ribbon ${activeRun.grounding.ok ? "" : "ribbon-warn"}`}
                >
                  <span
                    className={`status-dot ${activeRun.grounding.ok ? "text-green" : "text-amber"}`}
                    aria-hidden="true"
                  />
                  <div className="ribbon-text">
                    {activeRun.grounding.ok ? (
                      <>
                        <span className="font-medium">Grounding verified</span> ·{" "}
                        <span className="tabular-nums">{activeRun.grounding.numbers_checked ?? 0}</span> numbers matched
                        tool execution trace
                      </>
                    ) : (
                      <>
                        <span className="font-medium">Grounding warning</span> · Fallback template applied after trace
                        check
                      </>
                    )}
                  </div>
                  <span className="ribbon-source">
                    Source: {words(activeRun.grounding.explanation_source || "template")}
                  </span>
                </div>
              )}

              {/* Budget Allocation & Variant Breakdown */}
              <div className="allocation-section">
                <div className="section-title-row">
                  <div>
                    <h3 className="sub-heading">Thompson Sampling budget split</h3>
                    <p className="sub-description tabular-nums">
                      Allocated via Beta Monte Carlo draws with a{" "}
                      {percent(state?.exploration_floor ?? 0.01, 1)} exploration floor across {names.length || 5} ads
                    </p>
                  </div>
                </div>

                {activeAllocations.length > 0 && (
                  <div className="visual-allocation-bar" role="img" aria-label="Budget share distribution bar">
                    {activeAllocations.map((item) => {
                      const isDimmed = hoveredVariant && hoveredVariant !== item.variant;
                      return (
                        <div
                          key={item.variant}
                          className="bar-segment"
                          style={{
                            width: `${(item.fraction || 0) * 100}%`,
                            backgroundColor: variantColors[item.variant]?.bar || "#087A4B",
                            opacity: isDimmed ? 0.35 : 1,
                          }}
                          onMouseEnter={() => setHoveredVariant(item.variant)}
                          onMouseLeave={() => setHoveredVariant(null)}
                          title={`${item.variant}: ${percent(item.fraction)} (${money(item.amount)})`}
                        />
                      );
                    })}
                  </div>
                )}

                {/* Desktop/Tablet Table */}
                <div className="allocation-table-wrapper">
                  <table className="allocation-table">
                    <thead>
                      <tr>
                        <th>Variant</th>
                        <th>Share</th>
                        <th>Planned</th>
                        <th>Current CTR</th>
                        <th>{state?.credible_interval_percent || 90}% credible interval</th>
                        {activeRun.status === "executed" && activeRun.result && <th>Run outcome</th>}
                        <th className="col-weight">Weight</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeAllocations.map((item) => {
                        const vData = state?.variants?.find((v) => v.name === item.variant);
                        const color = variantColors[item.variant]?.dot || "#087A4B";
                        const barColor = variantColors[item.variant]?.bar || "#087A4B";
                        const isLead = bestVariant?.name === item.variant;
                        const sharePct = (item.fraction || 0) * 100;
                        const armIdx = armIndexMap[item.variant];
                        const runImps = armIdx != null ? activeRun.result?.impressions?.[armIdx] : null;
                        const runClicks = armIdx != null ? activeRun.result?.clicks?.[armIdx] : null;
                        const runCtr = runImps > 0 ? runClicks / runImps : null;

                        return (
                          <tr
                            key={item.variant}
                            className={hoveredVariant === item.variant ? "row-active-hover" : ""}
                            onMouseEnter={() => setHoveredVariant(item.variant)}
                            onMouseLeave={() => setHoveredVariant(null)}
                          >
                            <td>
                              <div className="variant-cell">
                                <span className="variant-dot" style={{ backgroundColor: color }} aria-hidden="true" />
                                <span className="variant-name">{item.variant}</span>
                              </div>
                            </td>
                            <td className="tabular-nums font-medium">{percent(item.fraction)}</td>
                            <td className="tabular-nums font-medium">{money(item.amount)}</td>
                            <td className="tabular-nums">
                              {vData?.estimated_ctr != null ? (
                                <span className={`ctr-value ${isLead ? "ctr-lead" : ""}`}>
                                  {percent(vData.estimated_ctr)}
                                </span>
                              ) : (
                                <span className="text-muted">Unobserved</span>
                              )}
                            </td>
                            <td className="tabular-nums ci-range">
                              {vData?.ctr_low != null
                                ? `[${percent(vData.ctr_low)} – ${percent(vData.ctr_high)}]`
                                : "Prior Beta(1, 1)"}
                            </td>
                            {activeRun.status === "executed" && activeRun.result && (
                              <td className="tabular-nums">
                                {runImps != null ? (
                                  <span className="run-outcome-cell">
                                    <span className="font-medium">{whole(runClicks)}</span> / {whole(runImps)}
                                    {runCtr != null && <span className="text-muted"> ({percent(runCtr)})</span>}
                                  </span>
                                ) : (
                                  "—"
                                )}
                              </td>
                            )}
                            <td>
                              <div className="table-share-track" aria-hidden="true">
                                <div
                                  className="table-share-fill"
                                  style={{ width: `${sharePct}%`, backgroundColor: barColor }}
                                />
                              </div>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {/* Mobile Variant Breakdown Cards (Zero horizontal table overflow under 640px) */}
                <div className="allocation-mobile-cards" aria-label="Variant allocations summary">
                  {activeAllocations.map((item) => {
                    const vData = state?.variants?.find((v) => v.name === item.variant);
                    const color = variantColors[item.variant]?.dot || "#087A4B";
                    const armIdx = armIndexMap[item.variant];
                    const runImps = armIdx != null ? activeRun.result?.impressions?.[armIdx] : null;
                    const runClicks = armIdx != null ? activeRun.result?.clicks?.[armIdx] : null;

                    return (
                      <div key={item.variant} className="mobile-variant-card">
                        <div className="mobile-variant-top">
                          <div className="variant-cell">
                            <span className="variant-dot" style={{ backgroundColor: color }} aria-hidden="true" />
                            <span className="variant-name">{item.variant}</span>
                          </div>
                          <span className="tabular-nums font-medium">
                            {percent(item.fraction)} · {money(item.amount)}
                          </span>
                        </div>
                        <div className="mobile-variant-meta tabular-nums">
                          <span>
                            CTR: {vData?.estimated_ctr != null ? percent(vData.estimated_ctr) : "Prior"}
                          </span>
                          {runImps != null && (
                            <span>
                              Run: {whole(runClicks)} / {whole(runImps)} clicks
                            </span>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* HUMAN AUTHORIZATION GATE */}
              <div className="decision-gate-card">
                {activeRun.status === "proposed" && (
                  <div className="gate-pending-box">
                    <div className="gate-left">
                      <div className="gate-badge-amber">
                        <span className="status-dot" aria-hidden="true" />
                        <span>Owner sign-off required</span>
                      </div>
                      <p className="gate-instructions">
                        Nothing deploys until authorized — rejecting records zero simulated spend
                      </p>
                    </div>

                    <div className="gate-actions">
                      <button
                        type="button"
                        className="btn btn-danger-outline"
                        disabled={busy !== null}
                        onClick={() => onApprove(activeRun.id, false)}
                      >
                        <XCircle size={16} strokeWidth={1.5} aria-hidden="true" />
                        <span>{busy === `approve:${activeRun.id}` ? "Updating" : "Reject proposal"}</span>
                      </button>

                      <button
                        type="button"
                        className="btn btn-primary"
                        disabled={busy !== null}
                        onClick={() => onApprove(activeRun.id, true)}
                      >
                        <CheckCircle2 size={16} strokeWidth={1.5} aria-hidden="true" />
                        <span>{busy === `approve:${activeRun.id}` ? "Authorizing" : "Authorize campaign"}</span>
                      </button>
                    </div>
                  </div>
                )}

                {activeRun.status === "approved" && (
                  <div className="gate-approved-box">
                    <div className="gate-left">
                      <div className="gate-badge-blue">
                        <span className="status-dot" aria-hidden="true" />
                        <span>Authorized by owner</span>
                      </div>
                      <p className="gate-instructions">
                        Deploy in sandbox to simulate impressions and update conjugate priors
                      </p>
                    </div>

                    <div className="gate-actions">
                      <button
                        type="button"
                        className="btn btn-primary"
                        disabled={busy !== null}
                        onClick={() => onExecute(activeRun.id)}
                      >
                        <PlayCircle size={16} strokeWidth={1.5} aria-hidden="true" />
                        <span>{busy === `execute:${activeRun.id}` ? "Running" : "Deploy in sandbox"}</span>
                      </button>
                    </div>
                  </div>
                )}

                {activeRun.status === "executed" && activeRun.result && (
                  <div className="gate-executed-box">
                    <div className="gate-left">
                      <div className="gate-badge-green">
                        <span className="status-dot" aria-hidden="true" />
                        <span>Executed in {activeRun.result.adapter || "sandbox"}</span>
                      </div>
                      <p className="gate-instructions">
                        Simulated outcomes updated SQLite bandit priors and recorded an audit entry
                      </p>
                    </div>
                    <div className="executed-metrics tabular-nums">
                      <div className="metric-chip">
                        <span className="chip-label">Simulated spend</span>
                        <span className="chip-val">{money(activeRun.result.spend ?? 0)}</span>
                      </div>
                      <div className="metric-chip">
                        <span className="chip-label">Total clicks</span>
                        <span className="chip-val text-green">
                          {whole(
                            Object.values(activeRun.result.clicks || {}).reduce((s, c) => s + Number(c || 0), 0)
                          )}
                        </span>
                      </div>
                    </div>
                  </div>
                )}

                {activeRun.status === "rejected" && (
                  <div className="gate-rejected-box">
                    <div className="gate-badge-red">
                      <span className="status-dot" aria-hidden="true" />
                      <span>Proposal rejected by owner</span>
                    </div>
                    <p className="gate-instructions">
                      Declined before execution · zero simulated spend deployed
                    </p>
                  </div>
                )}
              </div>

              {/* TRANSPARENT RATIONALE & TOOL TRACE DISCLOSURE */}
              <div className="trace-disclosure">
                <button
                  type="button"
                  className="trace-toggle-btn"
                  onClick={() => setDetailsOpen((v) => !v)}
                  aria-expanded={detailsOpen}
                >
                  {detailsOpen ? (
                    <ChevronDown size={16} strokeWidth={1.5} aria-hidden="true" />
                  ) : (
                    <ChevronRight size={16} strokeWidth={1.5} aria-hidden="true" />
                  )}
                  <span>Agent rationale &amp; tool trace ({activeTrace.length || 6} steps)</span>
                </button>

                {detailsOpen && (
                  <div className="trace-body">
                    {activeRun.explanation && (
                      <div className="explanation-box">
                        <h4 className="trace-subhead">Grounded explanation</h4>
                        <pre className="explanation-pre">{activeRun.explanation}</pre>
                      </div>
                    )}

                    {activeTrace.length > 0 && (
                      <div className="trace-steps-list">
                        <h4 className="trace-subhead">Tool execution trace</h4>
                        {activeTrace.map((step) => (
                          <div key={step.id} className="trace-step-row">
                            <span className="trace-step-id">{step.id}</span>
                            <code className="trace-step-name">{step.tool}</code>
                            <span className={`badge ${step.ok ? "badge-green" : "badge-red"}`}>
                              <span className="status-dot" aria-hidden="true" />
                              <span>{step.ok ? "ok" : "blocked"}</span>
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="empty-state-card">
              <h3>No campaign runs yet</h3>
              <p>Draft a campaign goal and budget to generate Thompson Sampling recommendations</p>
              <button type="button" className="btn btn-primary" onClick={() => onToggleComposer(true)}>
                <Plus size={16} strokeWidth={1.5} aria-hidden="true" />
                <span>Create first campaign</span>
              </button>
            </div>
          )}
        </div>
      </section>

      {/* 3. ACCESSIBLE NEW CAMPAIGN COMPOSER MODAL */}
      {composerOpen && (
        <div
          className="modal-backdrop"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) onToggleComposer(false);
          }}
        >
          <div
            className="modal-card"
            role="dialog"
            aria-modal="true"
            aria-labelledby="composer-modal-title"
          >
            <div className="modal-header">
              <div>
                <h2 id="composer-modal-title" className="modal-title">
                  Draft campaign proposal
                </h2>
                <p className="modal-subtitle">
                  Set an objective and budget ceiling before generating a budget split
                </p>
              </div>
              <button
                type="button"
                className="modal-close-btn"
                onClick={() => onToggleComposer(false)}
                aria-label="Close campaign dialog"
              >
                <X size={16} strokeWidth={1.5} aria-hidden="true" />
              </button>
            </div>

            <form onSubmit={handleSubmitPlan} className="modal-form" noValidate>
              {formError && (
                <div id="composer-form-error" role="alert" className="form-inline-error">
                  <AlertCircle size={16} strokeWidth={1.5} aria-hidden="true" />
                  <span>{formError}</span>
                </div>
              )}

              <div className="form-group">
                <label htmlFor="campaign-goal" className="form-label">
                  Campaign goal
                </label>
                <textarea
                  ref={goalInputRef}
                  id="campaign-goal"
                  name="goal"
                  className="form-textarea"
                  rows={3}
                  maxLength={500}
                  value={goal}
                  onChange={(e) => setGoal(e.target.value)}
                  placeholder="Describe campaign goal"
                  aria-invalid={Boolean(formError && !goal.trim())}
                  aria-describedby={formError ? "composer-form-error" : "goal-hint"}
                />
                <span id="goal-hint" className="form-hint">
                  X-Learner ranks the top 30% persuadable customers from the Criteo benchmark
                </span>
              </div>

              <div className="form-group">
                <label htmlFor="campaign-budget" className="form-label">
                  Budget limit (INR)
                </label>
                <div className="budget-input-row">
                  <input
                    id="campaign-budget"
                    name="budget"
                    type="number"
                    inputMode="decimal"
                    min="1"
                    max={maxCap}
                    step="50"
                    className="form-input tabular-nums"
                    value={budget}
                    onChange={(e) => setBudget(e.target.value)}
                    aria-invalid={Boolean(formError)}
                    aria-describedby={formError ? "composer-form-error" : "budget-hint"}
                  />
                  <div className="preset-budget-buttons" role="group" aria-label="Quick budget amounts">
                    {presetValues.map((val) => (
                      <button
                        key={val}
                        type="button"
                        className={`btn-preset tabular-nums ${Number(budget) === val ? "active" : ""}`}
                        onClick={() => setBudget(String(val))}
                      >
                        ₹{val.toLocaleString("en-IN")}
                      </button>
                    ))}
                  </div>
                </div>
                <span id="budget-hint" className="form-hint tabular-nums">
                  Maximum single-run safety cap: {money(maxCap)}
                </span>
              </div>

              <div className="modal-actions">
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => onToggleComposer(false)}
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={busy === "plan"}
                >
                  <span>{busy === "plan" ? "Generating proposal" : "Generate proposal"}</span>
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
