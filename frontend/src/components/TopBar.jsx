import { useEffect, useMemo, useRef, useState } from "react";
import { Plus, Bell, ChevronRight, Search, Menu, Clock, CheckCircle2, X } from "lucide-react";
import { money, when } from "../format.js";

const TAB_TITLES = {
  cockpit: "Campaign Cockpit",
  pipeline: "Neural Pipeline",
  telemetry: "Bayesian Telemetry",
  ledger: "Audit Ledger",
};

export default function TopBar({
  activeTab,
  health,
  state,
  runs = [],
  audit = [],
  onOpenComposer,
  onOpenMobileNav,
  onJumpToRun,
  onSelectTab,
}) {
  const [query, setQuery] = useState("");
  const [searchFocused, setSearchFocused] = useState(false);
  const [bellOpen, setBellOpen] = useState(false);
  const searchBoxRef = useRef(null);
  const bellRef = useRef(null);

  const pendingRuns = useMemo(() => runs.filter((r) => r.status === "proposed"), [runs]);

  const searchResults = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return [];
    const matchedRuns = runs
      .filter((r) => (r.goal || "").toLowerCase().includes(q) || `run #${r.id}`.includes(q) || String(r.id) === q)
      .slice(0, 5)
      .map((r) => ({
        kind: "run",
        id: `run-${r.id}`,
        title: `Run #${r.id} · ${r.goal}`,
        meta: `${money(r.budget ?? r.plan?.budget ?? 0)} · ${r.status}`,
        onSelect: () => {
          onJumpToRun(r.id);
          setQuery("");
          setSearchFocused(false);
        },
      }));

    const matchedVariants = (state?.variants || [])
      .filter((v) => v.name.toLowerCase().includes(q))
      .slice(0, 3)
      .map((v) => ({
        kind: "variant",
        id: `var-${v.name}`,
        title: v.name,
        meta: `Posterior CTR ${(v.estimated_ctr * 100).toFixed(1)}%`,
        onSelect: () => {
          onSelectTab("telemetry");
          setQuery("");
          setSearchFocused(false);
        },
      }));

    return [...matchedRuns, ...matchedVariants];
  }, [query, runs, state, onJumpToRun, onSelectTab]);

  useEffect(() => {
    const handleOutside = (e) => {
      if (searchBoxRef.current && !searchBoxRef.current.contains(e.target)) {
        setSearchFocused(false);
      }
      if (bellRef.current && !bellRef.current.contains(e.target)) {
        setBellOpen(false);
      }
    };
    const handleEsc = (e) => {
      if (e.key === "Escape") {
        setSearchFocused(false);
        setBellOpen(false);
      }
    };
    document.addEventListener("mousedown", handleOutside);
    document.addEventListener("keydown", handleEsc);
    return () => {
      document.removeEventListener("mousedown", handleOutside);
      document.removeEventListener("keydown", handleEsc);
    };
  }, []);

  const currentTitle = TAB_TITLES[activeTab] || "Campaign Cockpit";
  const isSimulated = state?.simulated ?? true;

  return (
    <header className="platform-topbar" role="banner">
      <div className="topbar-left">
        <button
          type="button"
          className="topbar-menu-btn"
          onClick={onOpenMobileNav}
          aria-label="Open navigation menu"
        >
          <Menu size={16} strokeWidth={1.5} aria-hidden="true" />
        </button>

        <nav className="topbar-breadcrumbs" aria-label="Breadcrumb">
          <span className="breadcrumb-root">VisionPilot</span>
          <ChevronRight size={16} strokeWidth={1.5} className="breadcrumb-separator" aria-hidden="true" />
          <span className="breadcrumb-active">{currentTitle}</span>
        </nav>
      </div>

      <div className="topbar-right">
        {/* Functional Global Search */}
        <div className="topbar-search-wrapper" ref={searchBoxRef}>
          <Search size={16} strokeWidth={1.5} className="topbar-search-icon" aria-hidden="true" />
          <input
            type="search"
            className="topbar-search-input"
            placeholder="Search runs"
            value={query}
            onFocus={() => setSearchFocused(true)}
            onChange={(e) => {
              setQuery(e.target.value);
              setSearchFocused(true);
            }}
            aria-label="Jump to campaign run or ad variant"
          />
          {query && (
            <button
              type="button"
              className="topbar-search-clear"
              onClick={() => setQuery("")}
              aria-label="Clear search"
            >
              <X size={16} strokeWidth={1.5} aria-hidden="true" />
            </button>
          )}

          {searchFocused && query.trim() && (
            <div className="topbar-popover search-results-popover" role="listbox" aria-label="Quick search results">
              {searchResults.length === 0 ? (
                <div className="popover-empty">No matching runs or variants for &ldquo;{query}&rdquo;</div>
              ) : (
                searchResults.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    role="option"
                    className="popover-result-item"
                    onClick={item.onSelect}
                  >
                    <span className="popover-result-title">{item.title}</span>
                    <span className="popover-result-meta tabular-nums">{item.meta}</span>
                  </button>
                ))
              )}
            </div>
          )}
        </div>

        {/* Quiet Environment Label */}
        <div
          className="topbar-env-pill"
          title={isSimulated ? "All spend and clicks run in SandboxAdapter simulator" : "Live adapter"}
        >
          <span className="ci-live-dot" aria-hidden="true" />
          <span>{health?.adapter === "sandbox" || isSimulated ? "Sandbox" : "Live"}</span>
        </div>

        {/* Functional Notifications Menu */}
        <div className="topbar-bell-wrapper" ref={bellRef}>
          <button
            type="button"
            className="topbar-icon-btn"
            onClick={() => setBellOpen((o) => !o)}
            aria-expanded={bellOpen}
            aria-haspopup="true"
            aria-label={
              pendingRuns.length > 0
                ? `Pending approvals (${pendingRuns.length} campaigns waiting)`
                : "Recent activity notifications"
            }
          >
            <Bell size={16} strokeWidth={1.5} aria-hidden="true" />
            {pendingRuns.length > 0 && (
              <span className="bell-count-dot tabular-nums" aria-hidden="true">
                {pendingRuns.length}
              </span>
            )}
          </button>

          {bellOpen && (
            <div className="topbar-popover bell-popover" role="region" aria-label="Pending authorizations">
              <div className="popover-header">
                <span className="popover-heading">
                  {pendingRuns.length > 0
                    ? `${pendingRuns.length} pending authorization${pendingRuns.length === 1 ? "" : "s"}`
                    : "All proposals reviewed"}
                </span>
              </div>

              {pendingRuns.length > 0 ? (
                <div className="popover-list">
                  {pendingRuns.slice(0, 5).map((run) => (
                    <button
                      key={run.id}
                      type="button"
                      className="popover-result-item"
                      onClick={() => {
                        onJumpToRun(run.id);
                        setBellOpen(false);
                      }}
                    >
                      <span className="popover-item-row">
                        <Clock size={16} strokeWidth={1.5} className="text-amber" aria-hidden="true" />
                        <span className="popover-result-title">
                          Run #{run.id}: {run.goal}
                        </span>
                      </span>
                      <span className="popover-result-meta tabular-nums">
                        {money(run.budget ?? run.plan?.budget ?? 0)} · {when(run.ts)}
                      </span>
                    </button>
                  ))}
                </div>
              ) : (
                <div className="popover-empty popover-empty-ok">
                  <CheckCircle2 size={16} strokeWidth={1.5} className="text-green" aria-hidden="true" />
                  <span>No campaigns awaiting sign-off · {audit.length} audit entries</span>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Primary CTA */}
        <button
          type="button"
          className="btn btn-primary topbar-cta"
          onClick={onOpenComposer}
        >
          <Plus size={16} strokeWidth={1.5} aria-hidden="true" />
          <span className="cta-label-full">New campaign</span>
          <span className="cta-label-short">New</span>
        </button>
      </div>
    </header>
  );
}
