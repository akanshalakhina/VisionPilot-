import { useState } from "react";
import { summarise, when, words } from "../format.js";

const ACTION_LABELS = {
  agent_plan_proposed: { label: "Proposed", cls: "action-proposed" },
  agent_plan_approved: { label: "Approved", cls: "action-approved" },
  agent_plan_executed: { label: "Executed", cls: "action-executed" },
  agent_plan_rejected: { label: "Rejected", cls: "action-rejected" },
};

export default function AuditLog({ events }) {
  const [filterAction, setFilterAction] = useState("all");
  const [searchQuery, setSearchQuery] = useState("");

  const filtered = events.filter((event) => {
    if (filterAction !== "all" && !event.action.includes(filterAction)) {
      return false;
    }
    if (searchQuery.trim()) {
      const q = searchQuery.toLowerCase();
      const matchActor = event.actor.toLowerCase().includes(q);
      const matchAction = event.action.toLowerCase().includes(q);
      const matchSummary = summarise(event.payload).toLowerCase().includes(q);
      return matchActor || matchAction || matchSummary;
    }
    return true;
  });

  return (
    <section className="card audit-card">
      <div className="card-header">
        <div>
          <h2>Governance & Audit Ledger</h2>
          <p className="muted small">Cryptographically sequential ledger of all agent actions and decisions.</p>
        </div>
      </div>

      {/* Filter and Search Bar */}
      <div className="audit-controls-bar">
        <div className="audit-filter-pills">
          {["all", "proposed", "approved", "executed", "rejected"].map((act) => (
            <button
              key={act}
              type="button"
              className={`filter-pill-btn ${filterAction === act ? "active" : ""}`}
              onClick={() => setFilterAction(act)}
            >
              {act.charAt(0).toUpperCase() + act.slice(1)}
            </button>
          ))}
        </div>
        <input
          type="text"
          className="audit-search-input"
          placeholder="Filter ledger events..."
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
        />
      </div>

      {filtered.length === 0 ? (
        <div className="empty-state-box">
          <p className="muted small">No events matched the selected filter.</p>
        </div>
      ) : (
        <ul className="audit-ledger">
          {filtered.map((event) => {
            const meta = ACTION_LABELS[event.action] || {
              label: words(event.action),
              cls: "action-neutral",
            };
            return (
              <li key={event.id} className="ledger-entry">
                <div className="ledger-header">
                  <span className={`ledger-tag ${meta.cls}`}>{meta.label}</span>
                  <span className="ledger-time muted small">{when(event.ts)}</span>
                </div>
                <div className="ledger-body">
                  <span className="ledger-actor font-mono">{event.actor}</span>
                  <span className="ledger-summary muted">{summarise(event.payload)}</span>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
