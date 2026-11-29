import { useState, useMemo, Fragment } from "react";
import { summarise, when } from "../format.js";
import {
  Search,
  Copy,
  Check,
  ChevronDown,
  ChevronRight,
  ArrowUpDown,
  AlertCircle,
} from "lucide-react";

const ACTION_CONFIG = {
  agent_plan_proposed: { label: "Proposal generated", badgeCls: "badge-amber" },
  agent_plan_approved: { label: "Authorized by owner", badgeCls: "badge-green" },
  agent_plan_executed: { label: "Executed in sandbox", badgeCls: "badge-blue" },
  agent_plan_rejected: { label: "Guardrail blocked", badgeCls: "badge-red" },
  agent_plan_rejected_by_owner: { label: "Rejected by owner", badgeCls: "badge-red" },
  agent_plan_execution_blocked: { label: "Execution blocked", badgeCls: "badge-red" },
  plan_rejected: { label: "Boundary violation", badgeCls: "badge-red" },
  plan_executed: { label: "Sandbox run dispatched", badgeCls: "badge-blue" },
};

export default function AuditLedger({ events = [] }) {
  const [filterAction, setFilterAction] = useState("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [sortAsc, setSortAsc] = useState(false);
  const [expandedId, setExpandedId] = useState(null);
  const [copiedId, setCopiedId] = useState(null);

  const counts = useMemo(() => {
    const c = { all: events.length, proposed: 0, approved: 0, executed: 0, rejected: 0, system: 0 };
    events.forEach((evt) => {
      if (evt.action.includes("proposed")) c.proposed += 1;
      if (evt.action.includes("approved")) c.approved += 1;
      if (evt.action.includes("executed")) c.executed += 1;
      if (evt.action.includes("rejected") || evt.action.includes("blocked")) c.rejected += 1;
      if (evt.actor.includes("api") || evt.actor.includes("system")) c.system += 1;
    });
    return c;
  }, [events]);

  const filteredEvents = useMemo(() => {
    const result = events.filter((event) => {
      if (filterAction !== "all") {
        if (filterAction === "proposed" && !event.action.includes("proposed")) return false;
        if (filterAction === "approved" && !event.action.includes("approved")) return false;
        if (filterAction === "executed" && !event.action.includes("executed")) return false;
        if (filterAction === "rejected" && !event.action.includes("rejected") && !event.action.includes("blocked")) {
          return false;
        }
        if (filterAction === "system" && !event.actor.includes("api") && !event.actor.includes("system")) return false;
      }
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        const matchActor = (event.actor || "").toLowerCase().includes(q);
        const matchAction = (event.action || "").toLowerCase().includes(q);
        const matchSummary = summarise(event.payload).toLowerCase().includes(q);
        const matchJson = JSON.stringify(event.payload || {}).toLowerCase().includes(q);
        return matchActor || matchAction || matchSummary || matchJson;
      }
      return true;
    });

    return result.sort((a, b) => {
      const timeA = new Date(a.ts).getTime();
      const timeB = new Date(b.ts).getTime();
      return sortAsc ? timeA - timeB : timeB - timeA;
    });
  }, [events, filterAction, searchQuery, sortAsc]);

  const copyPayload = async (id, payload) => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(payload, null, 2));
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 2000);
    } catch {
      // clipboard blocked in non-HTTPS contexts
    }
  };

  const toggleExpand = (id) => {
    setExpandedId((prev) => (prev === id ? null : id));
  };

  const filterCategories = [
    { key: "all", label: "All" },
    { key: "proposed", label: "Proposed" },
    { key: "approved", label: "Approved" },
    { key: "executed", label: "Executed" },
    { key: "rejected", label: "Rejected" },
    { key: "system", label: "System" },
  ];

  return (
    <div className="ledger-workspace">
      <div className="section-masthead">
        <div>
          <h1 className="section-title">Audit Ledger</h1>
          <p className="section-description">
            Append-only SQLite event log for campaign proposals, boundary refusals, sign-offs, and executions
          </p>
        </div>

        <div className="masthead-badge-strip tabular-nums">
          <span className="masthead-chip">{events.length} events</span>
          <span className="masthead-chip">SQLite WAL</span>
          <span className="masthead-chip">Monotonic ID</span>
        </div>
      </div>

      {/* Filter & Search Toolbar */}
      <div className="ledger-toolbar-card">
        <div className="toolbar-left-group">
          <div className="search-field-box">
            <Search size={16} strokeWidth={1.5} className="search-field-icon" aria-hidden="true" />
            <input
              type="search"
              className="search-field-input"
              placeholder="Filter events"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              aria-label="Filter audit events"
            />
          </div>

          <div className="filter-pill-row" role="group" aria-label="Filter events by classification">
            {filterCategories.map(({ key, label }) => (
              <button
                key={key}
                type="button"
                className={`filter-pill-btn tabular-nums ${filterAction === key ? "active" : ""}`}
                onClick={() => setFilterAction(key)}
                aria-pressed={filterAction === key}
              >
                {label} ({counts[key]})
              </button>
            ))}
          </div>
        </div>

        <div className="toolbar-right-group">
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => setSortAsc((s) => !s)}
          >
            <ArrowUpDown size={16} strokeWidth={1.5} aria-hidden="true" />
            <span>{sortAsc ? "Oldest first" : "Newest first"}</span>
          </button>
        </div>
      </div>

      {/* Financial Transaction Table */}
      <div className="ledger-table-card">
        {filteredEvents.length === 0 ? (
          <div className="ledger-empty-view">
            <AlertCircle size={24} strokeWidth={1.5} className="text-muted" aria-hidden="true" />
            <h2 className="empty-heading">No matching events</h2>
            <p className="empty-subtext">
              {searchQuery
                ? `No entries matched "${searchQuery}" across ${events.length} logged events`
                : "No events exist in this category"}
            </p>
            {(searchQuery || filterAction !== "all") && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => {
                  setSearchQuery("");
                  setFilterAction("all");
                }}
              >
                Clear filters
              </button>
            )}
          </div>
        ) : (
          <>
            {/* Desktop / Tablet Table */}
            <div className="table-responsive ledger-desktop-table">
              <table className="ledger-data-table">
                <thead>
                  <tr>
                    <th style={{ width: "44px" }} aria-label="Details" />
                    <th style={{ width: "175px" }}>Timestamp</th>
                    <th style={{ width: "185px" }}>Event</th>
                    <th style={{ width: "90px" }}>Actor</th>
                    <th>Summary</th>
                    <th style={{ width: "100px", textAlign: "right" }}>Payload</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredEvents.map((evt) => {
                    const conf = ACTION_CONFIG[evt.action] || {
                      label: evt.action,
                      badgeCls: "badge-neutral",
                    };
                    const isExpanded = expandedId === evt.id;
                    const isCopied = copiedId === evt.id;

                    return (
                      <Fragment key={evt.id}>
                        <tr className={`ledger-row ${isExpanded ? "row-expanded" : ""}`}>
                          <td>
                            <button
                              type="button"
                              className="btn-expand-chevron"
                              onClick={() => toggleExpand(evt.id)}
                              aria-expanded={isExpanded}
                              aria-label={`${isExpanded ? "Collapse" : "Expand"} payload for event ${evt.id}`}
                            >
                              {isExpanded ? (
                                <ChevronDown size={16} strokeWidth={1.5} aria-hidden="true" />
                              ) : (
                                <ChevronRight size={16} strokeWidth={1.5} aria-hidden="true" />
                              )}
                            </button>
                          </td>
                          <td className="tabular-nums">
                            <span className="timestamp-text">{when(evt.ts)}</span>
                          </td>
                          <td>
                            <span className={`badge ${conf.badgeCls}`}>
                              <span className="status-dot" aria-hidden="true" />
                              <span>{conf.label}</span>
                            </span>
                          </td>
                          <td>
                            <span className="actor-badge">{evt.actor}</span>
                          </td>
                          <td>
                            <span className="event-summary-text tabular-nums">{summarise(evt.payload)}</span>
                          </td>
                          <td style={{ textAlign: "right" }}>
                            <button
                              type="button"
                              className="btn-copy-payload"
                              onClick={() => toggleExpand(evt.id)}
                              aria-expanded={isExpanded}
                            >
                              <span>{isExpanded ? "Hide" : "Inspect"}</span>
                            </button>
                          </td>
                        </tr>

                        {isExpanded && (
                          <tr className="ledger-expanded-row">
                            <td colSpan={6}>
                              <div className="expanded-payload-panel">
                                <div className="payload-panel-header">
                                  <span className="payload-heading tabular-nums">Event #{evt.id} payload</span>
                                  <div className="payload-panel-actions">
                                    <span className="payload-actor-tag">
                                      Actor: <code>{evt.actor}</code> · Action: <code>{evt.action}</code>
                                    </span>
                                    <button
                                      type="button"
                                      className="btn-copy-payload"
                                      onClick={() => copyPayload(evt.id, evt.payload)}
                                    >
                                      {isCopied ? (
                                        <Check size={16} strokeWidth={1.5} className="text-green" aria-hidden="true" />
                                      ) : (
                                        <Copy size={16} strokeWidth={1.5} aria-hidden="true" />
                                      )}
                                      <span>{isCopied ? "Copied" : "Copy JSON"}</span>
                                    </button>
                                  </div>
                                </div>
                                <pre className="payload-code-block">
                                  <code>{JSON.stringify(evt.payload, null, 2)}</code>
                                </pre>
                              </div>
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Mobile Card List (<= 640px so no cramped horizontal scrolling) */}
            <div className="ledger-mobile-list" aria-label="Audit events list">
              {filteredEvents.map((evt) => {
                const conf = ACTION_CONFIG[evt.action] || {
                  label: evt.action,
                  badgeCls: "badge-neutral",
                };
                const isExpanded = expandedId === evt.id;

                return (
                  <div key={evt.id} className="ledger-mobile-card">
                    <div className="ledger-mobile-top">
                      <span className={`badge ${conf.badgeCls}`}>
                        <span className="status-dot" aria-hidden="true" />
                        <span>{conf.label}</span>
                      </span>
                      <span className="actor-badge">{evt.actor}</span>
                    </div>
                    <p className="event-summary-text tabular-nums">{summarise(evt.payload) || evt.action}</p>
                    <div className="ledger-mobile-bottom">
                      <span className="timestamp-text tabular-nums">{when(evt.ts)}</span>
                      <button
                        type="button"
                        className="btn-copy-payload"
                        onClick={() => toggleExpand(evt.id)}
                        aria-expanded={isExpanded}
                      >
                        {isExpanded ? "Hide" : "Inspect"}
                      </button>
                    </div>
                    {isExpanded && (
                      <pre className="payload-code-block">
                        <code>{JSON.stringify(evt.payload, null, 2)}</code>
                      </pre>
                    )}
                  </div>
                );
              })}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
