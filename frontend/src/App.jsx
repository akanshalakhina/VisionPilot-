import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api.js";
import Sidebar from "./components/Sidebar.jsx";
import TopBar from "./components/TopBar.jsx";
import CockpitView from "./components/CockpitView.jsx";
import AnimatedPipeline from "./components/AnimatedPipeline.jsx";
import BayesianTelemetry from "./components/BayesianTelemetry.jsx";
import AuditLedger from "./components/AuditLedger.jsx";
import { AlertCircle, CheckCircle2, SlidersHorizontal, Workflow, BarChart2, ShieldCheck, X } from "lucide-react";

const TAB_CONFIG = [
  { id: "cockpit", label: "Campaign Cockpit", shortLabel: "Cockpit", icon: SlidersHorizontal },
  { id: "pipeline", label: "Neural Pipeline", shortLabel: "Pipeline", icon: Workflow },
  { id: "telemetry", label: "Bayesian Telemetry", shortLabel: "Telemetry", icon: BarChart2 },
  { id: "ledger", label: "Audit Ledger", shortLabel: "Ledger", icon: ShieldCheck },
];

export default function App() {
  const [health, setHealth] = useState(null);
  const [state, setState] = useState(null);
  const [runs, setRuns] = useState([]);
  const [audit, setAudit] = useState([]);
  const [error, setError] = useState("");
  const [statusMessage, setStatusMessage] = useState("");
  const [loaded, setLoaded] = useState(false);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const [busy, setBusy] = useState(null);
  const [composerOpen, setComposerOpen] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [selectedRunId, setSelectedRunId] = useState(null);

  const mainRef = useRef(null);
  const statusTimerRef = useRef(null);

  const [activeTab, setActiveTab] = useState(() => {
    try {
      const params = new URLSearchParams(window.location.search);
      const tabParam = params.get("tab");
      if (tabParam && TAB_CONFIG.some((t) => t.id === tabParam)) {
        return tabParam;
      }
    } catch {
      // ignore invalid URL
    }
    return "cockpit";
  });

  useEffect(() => {
    const tabInfo = TAB_CONFIG.find((t) => t.id === activeTab);
    document.title = tabInfo ? `${tabInfo.label} — VisionPilot` : "VisionPilot — Advertising Intelligence";
  }, [activeTab]);

  const handleSelectTab = useCallback((tab) => {
    setActiveTab(tab);
    setMobileNavOpen(false);
    try {
      const url = new URL(window.location.href);
      url.searchParams.set("tab", tab);
      window.history.replaceState({}, "", url.toString());
    } catch {
      // ignore history restrictions
    }
  }, []);

  const announceStatus = useCallback((msg) => {
    setStatusMessage(msg);
    if (statusTimerRef.current) clearTimeout(statusTimerRef.current);
    statusTimerRef.current = setTimeout(() => setStatusMessage(""), 5000);
  }, []);

  const refresh = useCallback(async () => {
    setIsRefreshing(true);
    try {
      const [nextHealth, nextState, nextRuns, nextAudit] = await Promise.all([
        api.health().catch(() => null),
        api.state(),
        api.runs(),
        api.audit(),
      ]);
      setHealth(nextHealth);
      setState(nextState);
      setRuns(nextRuns);
      setAudit(nextAudit);
      setError("");
    } catch (problem) {
      setError(`Unable to reach backend engine (${problem.message}). Confirm the server is running and retry.`);
    } finally {
      setLoaded(true);
      setIsRefreshing(false);
    }
  }, []);

  useEffect(() => {
    refresh();
    return () => {
      if (statusTimerRef.current) clearTimeout(statusTimerRef.current);
    };
  }, [refresh]);

  useEffect(() => {
    if (!mobileNavOpen) return undefined;
    const onKeyDown = (e) => {
      if (e.key === "Escape") setMobileNavOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileNavOpen]);

  const act = useCallback(
    async (key, call, successText) => {
      setBusy(key);
      setError("");
      try {
        const result = await call();
        if (result?.id) {
          setSelectedRunId(result.id);
        }
        await refresh();
        if (successText) announceStatus(successText);
        return result;
      } catch (problem) {
        setError(problem.message);
        return null;
      } finally {
        setBusy(null);
      }
    },
    [refresh, announceStatus]
  );

  const handleJumpToRun = useCallback(
    (runId) => {
      setSelectedRunId(runId);
      handleSelectTab("cockpit");
    },
    [handleSelectTab]
  );

  const names = state ? state.variants.map((v) => v.name) : [];
  const pendingCount = runs.filter((r) => r.status === "proposed").length;

  return (
    <div className="platform-layout">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      {/* Mobile Drawer Backdrop */}
      {mobileNavOpen && (
        <div
          className="drawer-backdrop"
          onClick={() => setMobileNavOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Left Fixed Navigation Rail (Slide-over on tablet/mobile) */}
      <Sidebar
        activeTab={activeTab}
        onSelectTab={handleSelectTab}
        health={health}
        state={state}
        runs={runs}
        auditCount={audit.length}
        onRefresh={refresh}
        isRefreshing={isRefreshing}
        mobileOpen={mobileNavOpen}
        onCloseMobile={() => setMobileNavOpen(false)}
      />

      {/* Main Surface */}
      <div className="platform-main">
        <TopBar
          activeTab={activeTab}
          health={health}
          state={state}
          runs={runs}
          audit={audit}
          onOpenComposer={() => {
            handleSelectTab("cockpit");
            setComposerOpen(true);
          }}
          onOpenMobileNav={() => setMobileNavOpen(true)}
          onJumpToRun={handleJumpToRun}
          onSelectTab={handleSelectTab}
        />

        {/* Responsive Sub-Nav for Tablet & Mobile (no drawer hunting needed) */}
        <nav className="mobile-tab-bar" aria-label="Workspace sections">
          {TAB_CONFIG.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                className={`mobile-tab-btn ${isActive ? "active" : ""}`}
                onClick={() => handleSelectTab(tab.id)}
                aria-current={isActive ? "page" : undefined}
              >
                <Icon size={16} strokeWidth={1.5} aria-hidden="true" />
                <span>{tab.shortLabel}</span>
                {tab.id === "cockpit" && pendingCount > 0 && (
                  <span className="mobile-tab-dot tabular-nums" aria-label={`${pendingCount} pending`}>
                    {pendingCount}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Global Error Banner */}
        {error && (
          <div role="alert" className="error-banner">
            <AlertCircle size={16} strokeWidth={1.5} aria-hidden="true" />
            <span className="error-text">{error}</span>
            <button
              type="button"
              className="error-dismiss-btn"
              onClick={() => setError("")}
              aria-label="Dismiss error notification"
            >
              <X size={16} strokeWidth={1.5} aria-hidden="true" />
            </button>
          </div>
        )}

        {/* Stable Polite Live Region for Action Feedback */}
        <div role="status" aria-live="polite" className="status-region-host">
          {statusMessage && (
            <div className="status-toast">
              <CheckCircle2 size={16} strokeWidth={1.5} aria-hidden="true" />
              <span>{statusMessage}</span>
              <button
                type="button"
                className="status-toast-close"
                onClick={() => setStatusMessage("")}
                aria-label="Dismiss status message"
              >
                <X size={16} strokeWidth={1.5} aria-hidden="true" />
              </button>
            </div>
          )}
        </div>

        <main id="main-content" ref={mainRef} tabIndex={-1} className="platform-content">
          {!loaded && (
            <div className="platform-loading" role="status">
              <span className="loading-spinner" aria-hidden="true" />
              <p className="loading-caption">Connecting to VisionPilot decision engine</p>
            </div>
          )}

          {loaded && !state && (
            <div className="empty-state-card">
              <AlertCircle size={24} strokeWidth={1.5} aria-hidden="true" />
              <h2>Backend unavailable</h2>
              <p>Start the FastAPI server and retry</p>
              <button type="button" className="btn btn-primary" onClick={refresh}>
                Retry connection
              </button>
            </div>
          )}

          {state && (
            <>
              {activeTab === "cockpit" && (
                <CockpitView
                  state={state}
                  health={health}
                  runs={runs}
                  names={names}
                  busy={busy}
                  selectedRunId={selectedRunId}
                  onSelectRun={setSelectedRunId}
                  onPlan={(goal, budget) =>
                    act("plan", () => api.plan(goal, budget), "Campaign proposal drafted. Review and authorize below.")
                  }
                  onApprove={(id, approved) =>
                    act(
                      `approve:${id}`,
                      () => api.approve(id, approved),
                      approved
                        ? `Campaign #${id} authorized. Ready to deploy in simulator.`
                        : `Campaign #${id} proposal rejected.`
                    )
                  }
                  onExecute={(id) =>
                    act(
                      `execute:${id}`,
                      () => api.execute(id),
                      `Campaign #${id} executed in simulator and Beta priors updated.`
                    )
                  }
                  composerOpen={composerOpen}
                  onToggleComposer={setComposerOpen}
                />
              )}

              {activeTab === "pipeline" && <AnimatedPipeline state={state} runs={runs} />}

              {activeTab === "telemetry" && <BayesianTelemetry state={state} />}

              {activeTab === "ledger" && <AuditLedger events={audit} />}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
