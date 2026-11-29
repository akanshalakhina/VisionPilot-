export default function Architecture({ state }) {
  const steps = [
    {
      num: "01",
      title: "Input Validation & Boundary Checking",
      tech: "FastAPI · Pydantic v2",
      desc: "Validates incoming marketing objectives and budget bounds. Enforces non-negative finite constraints and budget ceiling rules.",
      tag: "Pre-Flight",
    },
    {
      num: "02",
      title: "Bayesian Multi-Armed Bandit",
      tech: "NumPy · SciPy Beta Distribution",
      desc: "Maintains Beta(alpha, beta) conjugate priors for each ad arm. Solves the exploration-exploitation tradeoff with a guaranteed minimum floor.",
      tag: "Bandit Policy",
    },
    {
      num: "03",
      title: "Causal Uplift Meta-Learning",
      tech: "X-Learner · HistGradientBoosting",
      desc: "Estimates Individual Treatment Effects (ITE) to isolate customer segments showing positive incremental conversion lift.",
      tag: "Causal Inference",
    },
    {
      num: "04",
      title: "Deterministic Grounding Gate",
      tech: "Regex Parser · Formal Trace Match",
      desc: "Cross-checks all numerical statements in the proposal against deterministic tool executions to prevent hallucinated figures.",
      tag: "Verification",
    },
    {
      num: "05",
      title: "Authorization Gate & Execution",
      tech: "SQLite Ledger · AdEnvironment",
      desc: "Holds plan in a pending state until explicit owner authorization. Execution evaluates synthetic context arrivals to update posteriors.",
      tag: "Human-in-the-Loop",
    },
  ];

  return (
    <section className="architecture-panel">
      <div className="architecture-heading">
        <h2>System Architecture & Execution Pipeline</h2>
        <p className="muted">
          Formal decision workflow spanning from goal intake through Bayesian parameter updating.
        </p>
      </div>

      <div className="pipeline-container">
        {steps.map((step) => (
          <div key={step.num} className="pipeline-node">
            <div className="node-top">
              <span className="node-index">{step.num}</span>
              <span className="node-tag">{step.tag}</span>
            </div>
            <h3 className="node-title">{step.title}</h3>
            <span className="node-tech">{step.tech}</span>
            <p className="node-desc">{step.desc}</p>
          </div>
        ))}
      </div>

      <div className="spec-matrix">
        <div className="card spec-box">
          <h3>Statistical & Machine Learning Engine</h3>
          <ul className="spec-table-list">
            <li>
              <span className="spec-term">Bandit Algorithm</span>
              <span className="spec-def">Thompson Sampling (Bayesian Beta priors)</span>
            </li>
            <li>
              <span className="spec-term">Exploration Floor</span>
              <span className="spec-def">{state ? `${state.exploration_floor * 100}% guaranteed allocation` : "1%"}</span>
            </li>
            <li>
              <span className="spec-term">Uplift Estimator</span>
              <span className="spec-def">X-Learner two-stage meta-algorithm</span>
            </li>
            <li>
              <span className="spec-term">Targeting Quantile</span>
              <span className="spec-def">Top 30% predicted uplift audience</span>
            </li>
            <li>
              <span className="spec-term">Runtime Dependency</span>
              <span className="spec-def">Deterministic offline execution capable</span>
            </li>
          </ul>
        </div>

        <div className="card spec-box">
          <h3>Governance & Constraint Matrix</h3>
          <ul className="spec-table-list">
            <li>
              <span className="spec-term">Execution Boundary</span>
              <span className="spec-def">Mandatory human authorization required</span>
            </li>
            <li>
              <span className="spec-term">Maximum Budget Cap</span>
              <span className="spec-def">{state ? `₹${state.max_total_budget.toLocaleString("en-IN")}` : "₹10,000"}</span>
            </li>
            <li>
              <span className="spec-term">Audit Log Format</span>
              <span className="spec-def">Immutable SQLite ledger with ISO timestamps</span>
            </li>
            <li>
              <span className="spec-term">Grounding Gate</span>
              <span className="spec-def">Exact numerical verification against tool trace</span>
            </li>
            <li>
              <span className="spec-term">Sandbox Isolation</span>
              <span className="spec-def">Closed environment simulation without external risk</span>
            </li>
          </ul>
        </div>
      </div>
    </section>
  );
}
