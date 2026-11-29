import {
  SlidersHorizontal,
  Workflow,
  BarChart2,
  ShieldCheck,
  ExternalLink,
  RotateCw,
  X,
} from "lucide-react";
import VisionPilotLogo from "./VisionPilotLogo.jsx";
import { money, percent } from "../format.js";

export default function Sidebar({
  activeTab,
  onSelectTab,
  health,
  state,
  runs = [],
  auditCount = 0,
  onRefresh,
  isRefreshing,
  mobileOpen = false,
  onCloseMobile,
}) {
  const pendingCount = runs.filter((r) => r.status === "proposed").length;
  const floorPct = percent(state?.exploration_floor ?? 0.01, 1);
  const budgetCap = money(state?.max_total_budget ?? 10000);
  const plannerMode = (health?.planner || state?.planner) === "llm" ? "LLM Planner" : "Offline Rule-Based";
  const adapterLabel = health?.adapter === "sandbox" ? "Sandbox Simulator" : health?.adapter || "Sandbox";

  return (
    <aside
      className={`app-sidebar ${mobileOpen ? "mobile-open" : ""}`}
      aria-label="Primary navigation"
    >
      <div className="sidebar-brand-area">
        <VisionPilotLogo markSize={34} showTagline={true} />
        {onCloseMobile && (
          <button
            type="button"
            className="sidebar-mobile-close"
            onClick={onCloseMobile}
            aria-label="Close navigation menu"
          >
            <X size={16} strokeWidth={1.5} aria-hidden="true" />
          </button>
        )}
      </div>

      <nav className="sidebar-nav" aria-label="Workspace modules">
        <div className="nav-section-title">Workspace</div>

        <button
          type="button"
          className={`sidebar-nav-item ${activeTab === "cockpit" ? "active" : ""}`}
          onClick={() => onSelectTab("cockpit")}
          aria-current={activeTab === "cockpit" ? "page" : undefined}
        >
          <SlidersHorizontal size={16} strokeWidth={1.5} className="nav-icon" aria-hidden="true" />
          <span className="nav-label">Campaign Cockpit</span>
          {pendingCount > 0 && (
            <span className="nav-badge-pending tabular-nums" title={`${pendingCount} awaiting authorization`}>
              {pendingCount}
            </span>
          )}
        </button>

        <button
          type="button"
          className={`sidebar-nav-item ${activeTab === "pipeline" ? "active" : ""}`}
          onClick={() => onSelectTab("pipeline")}
          aria-current={activeTab === "pipeline" ? "page" : undefined}
        >
          <Workflow size={16} strokeWidth={1.5} className="nav-icon" aria-hidden="true" />
          <span className="nav-label">Neural Pipeline</span>
        </button>

        <button
          type="button"
          className={`sidebar-nav-item ${activeTab === "telemetry" ? "active" : ""}`}
          onClick={() => onSelectTab("telemetry")}
          aria-current={activeTab === "telemetry" ? "page" : undefined}
        >
          <BarChart2 size={16} strokeWidth={1.5} className="nav-icon" aria-hidden="true" />
          <span className="nav-label">Bayesian Telemetry</span>
        </button>

        <button
          type="button"
          className={`sidebar-nav-item ${activeTab === "ledger" ? "active" : ""}`}
          onClick={() => onSelectTab("ledger")}
          aria-current={activeTab === "ledger" ? "page" : undefined}
        >
          <ShieldCheck size={16} strokeWidth={1.5} className="nav-icon" aria-hidden="true" />
          <span className="nav-label">Audit Ledger</span>
          <span className="nav-badge-count tabular-nums">{auditCount}</span>
        </button>
      </nav>

      {/* Runtime & Policy Summary */}
      <div className="sidebar-engine-box">
        <div className="engine-box-header">
          <span className="engine-live-dot" aria-hidden="true" />
          <span className="engine-box-title">Runtime policy</span>
        </div>
        <p className="engine-box-desc">
          X-Learner uplift and Thompson Sampling with mandatory owner approval
        </p>
        <div className="engine-box-metrics">
          <div className="engine-metric-row">
            <span className="engine-metric-label">Execution</span>
            <span className="engine-metric-value">{adapterLabel}</span>
          </div>
          <div className="engine-metric-row">
            <span className="engine-metric-label">Planner</span>
            <span className="engine-metric-value">{plannerMode}</span>
          </div>
          <div className="engine-metric-row">
            <span className="engine-metric-label">Floor</span>
            <span className="engine-metric-value tabular-nums">{floorPct}</span>
          </div>
          <div className="engine-metric-row">
            <span className="engine-metric-label">Budget cap</span>
            <span className="engine-metric-value tabular-nums">{budgetCap}</span>
          </div>
        </div>
      </div>

      <div className="sidebar-footer-controls">
        {onRefresh && (
          <button
            type="button"
            className={`btn-sync-engine ${isRefreshing ? "syncing" : ""}`}
            onClick={onRefresh}
            disabled={isRefreshing}
          >
            <RotateCw size={16} strokeWidth={1.5} aria-hidden="true" />
            <span>{isRefreshing ? "Syncing" : "Sync state"}</span>
          </button>
        )}

        <a
          href="/docs"
          target="_blank"
          rel="noreferrer"
          className="link-api-specs"
        >
          <span>API docs</span>
          <ExternalLink size={16} strokeWidth={1.5} aria-hidden="true" />
        </a>
      </div>
    </aside>
  );
}
