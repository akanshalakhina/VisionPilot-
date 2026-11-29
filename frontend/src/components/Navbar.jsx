import { SlidersHorizontal, Workflow, LineChart, ShieldCheck, ExternalLink, RotateCw } from "lucide-react";

export default function Navbar({ activeTab, onSelectTab, state, onRefresh, isRefreshing }) {
  return (
    <header className="site-header" role="banner">
      <div className="header-inner">
        {/* Brand identity */}
        <div className="brand-group">
          <div className="brand-badge">
            <span className="brand-glyph">VP</span>
          </div>
          <div className="brand-meta">
            <span className="brand-name">VisionPilot</span>
            <span className="brand-subtitle">Quantitative Ad Decision Platform</span>
          </div>
        </div>

        {/* Primary navigation tabs */}
        <nav className="main-nav" role="navigation" aria-label="Main application sections">
          <button
            type="button"
            className={`nav-link ${activeTab === "cockpit" ? "active" : ""}`}
            onClick={() => onSelectTab("cockpit")}
            aria-current={activeTab === "cockpit" ? "page" : undefined}
          >
            <SlidersHorizontal size={14} aria-hidden="true" />
            <span>Campaign Cockpit</span>
          </button>

          <button
            type="button"
            className={`nav-link ${activeTab === "pipeline" ? "active" : ""}`}
            onClick={() => onSelectTab("pipeline")}
            aria-current={activeTab === "pipeline" ? "page" : undefined}
          >
            <Workflow size={14} aria-hidden="true" />
            <span>Neural Pipeline</span>
          </button>

          <button
            type="button"
            className={`nav-link ${activeTab === "telemetry" ? "active" : ""}`}
            onClick={() => onSelectTab("telemetry")}
            aria-current={activeTab === "telemetry" ? "page" : undefined}
          >
            <LineChart size={14} aria-hidden="true" />
            <span>Bayesian Telemetry</span>
          </button>

          <button
            type="button"
            className={`nav-link ${activeTab === "ledger" ? "active" : ""}`}
            onClick={() => onSelectTab("ledger")}
            aria-current={activeTab === "ledger" ? "page" : undefined}
          >
            <ShieldCheck size={14} aria-hidden="true" />
            <span>Audit Ledger</span>
          </button>
        </nav>

        {/* Global status & actions */}
        <div className="header-actions">
          <div className="system-status-indicator" title="Sandbox execution environment active">
            <span className="status-dot-active" aria-hidden="true"></span>
            <span className="status-text">Simulator active</span>
          </div>

          {onRefresh && (
            <button
              type="button"
              className={`btn-header-refresh ${isRefreshing ? "refreshing" : ""}`}
              onClick={onRefresh}
              aria-label="Refresh workspace data"
              title="Refresh telemetry"
            >
              <RotateCw size={13} aria-hidden="true" />
            </button>
          )}

          <a
            href="/docs"
            target="_blank"
            rel="noreferrer"
            className="btn-header-docs"
            title="Inspect REST API OpenAPI documentation"
          >
            <span>API Docs</span>
            <ExternalLink size={12} aria-hidden="true" />
          </a>
        </div>
      </div>
    </header>
  );
}
