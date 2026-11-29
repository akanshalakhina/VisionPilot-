import { useState, useEffect, useRef } from "react";
import {
  Play,
  Pause,
  RotateCcw,
  ChevronRight,
  ChevronLeft,
} from "lucide-react";
import { money, percent, whole } from "../format.js";

const PIPELINE_STAGES = [
  {
    id: "stage-1",
    index: "01",
    name: "Client Dispatch",
    subtitle: "Input validation & budget guardrails",
    tag: "Safety boundary",
    module: "backend.agent.guardrails",
    tech: "FastAPI · Pydantic v2",
    formula: "0 < budget <= max_total_budget  &&  isfinite(budget)",
    description:
      "Validates the campaign objective string (1–500 chars) and enforces deterministic budget bounds before invoking any planning model. Rejects NaN, Inf, negative, and over-ceiling requests with HTTP 422.",
    code: `def check_budget_value(budget: float, max_total_budget: float) -> None:
    if not math.isfinite(budget) or budget <= 0:
        raise GuardrailViolation("budget must be a finite positive number")
    if budget > max_total_budget:
        raise GuardrailViolation(f"budget exceeds safety cap of {max_total_budget}")`,
    inputs: [
      "goal: string (1–500 characters)",
      "budget: finite positive float (INR)",
      "max_total_budget: configured safety cap",
    ],
    outputs: [
      "Validated planning request",
      "HTTP 422 + audit event on violation",
    ],
  },
  {
    id: "stage-2",
    index: "02",
    name: "State & History",
    subtitle: "Conjugate Beta beliefs from SQLite",
    tag: "Memory store",
    module: "backend.agent.memory",
    tech: "SQLite WAL · Beta(α, β)",
    formula: "α_k = 1 + clicks_k,   β_k = 1 + (impressions_k − clicks_k)",
    description:
      "Loads cumulative Beta(α, β) priors per ad variant from the SQLite memory store along with past executed run summaries, computing posterior means and 90% equal-tailed credible intervals.",
    code: `def estimate_variants(services: AgentServices) -> dict:
    alpha, beta = services.bandit.state()
    tail = (100 - CREDIBLE_INTERVAL_PERCENT) / 200
    for i, name in enumerate(services.variant_names):
        ctr = float(alpha[i] / (alpha[i] + beta[i]))
        low, high = beta_dist.ppf([tail, 1 - tail], alpha[i], beta[i])`,
    inputs: [
      "memory table key bandit:default",
      "history table key history:default (last 20 runs)",
    ],
    outputs: [
      "Per-variant estimated CTR and 90% credible bounds",
      "Impression & click sufficient statistics",
    ],
  },
  {
    id: "stage-3",
    index: "03",
    name: "X-Learner Uplift",
    subtitle: "CATE estimation on Criteo benchmark",
    tag: "Causal inference",
    module: "ml.uplift.models",
    tech: "HistGradientBoosting · Criteo AI Lab",
    formula: "τ(x) = g(x)·τ₀(x) + (1 − g(x))·τ₁(x)",
    description:
      "Fits response models on treated and control customers from the Criteo AI Lab Uplift dataset (20,000 real records split 70/30), models imputed counterfactual effects, and ranks the top 30% persuadable cohort.",
    code: `class XLearner:
    def fit(self, X, y, t):
        mu1 = clone(self.classifier).fit(X[t == 1], y[t == 1])
        mu0 = clone(self.classifier).fit(X[t == 0], y[t == 0])
        d1 = y[t == 1] - _p1(mu0, X[t == 1])
        d0 = _p1(mu1, X[t == 0]) - y[t == 0]
        self.tau1_ = clone(self.regressor).fit(X[t == 1], d1)
        self.tau0_ = clone(self.regressor).fit(X[t == 0], d0)`,
    inputs: [
      "Covariates f0–f11 from Criteo uplift sample",
      "Randomized treatment indicator (0 / 1)",
      "Target quantile fraction (default 0.30)",
    ],
    outputs: [
      "Individual uplift scores τ(x) on held-out slice",
      "Predicted & observed extra visits per 1,000 targeted",
    ],
  },
  {
    id: "stage-4",
    index: "04",
    name: "Thompson Bandit",
    subtitle: "Monte Carlo split with exploration floor",
    tag: "Bandit policy",
    module: "backend.agent.memory",
    tech: "NumPy Beta · 4,000 draws",
    formula: "share_k = ε + (1 − K·ε) · P(arm k wins in 4,000 Beta draws)",
    description:
      "Draws 4,000 samples from each arm's posterior Beta distribution, calculates win frequencies, and applies the exploration floor ε so every creative keeps a minimum share while winners scale.",
    code: `def thompson_shares(self, floor: float = 0.01, mc_samples: int = 4000) -> np.ndarray:
    alpha, beta = self.state()
    draws = np.random.default_rng(0).beta(alpha, beta, size=(mc_samples, self.n_arms))
    freq = np.bincount(draws.argmax(axis=1), minlength=self.n_arms) / mc_samples
    return floor + (1.0 - self.n_arms * floor) * freq`,
    inputs: [
      "Posterior (α_k, β_k) across all K arms",
      "Exploration floor ε and total budget",
    ],
    outputs: [
      "Normalized fractional split summing to 1.0",
      "Exact rounded monetary allocation in INR",
    ],
  },
  {
    id: "stage-5",
    index: "05",
    name: "Guardrails & Ledger",
    subtitle: "Owner sign-off gate & audit log",
    tag: "Human-in-the-loop",
    module: "backend.agent.service",
    tech: "State machine · SQLite WAL",
    formula: "proposed → approved → executed(SandboxAdapter) → update_priors",
    description:
      "Verifies numeric grounding against the tool trace, persists the run in 'proposed' status, and blocks execution until explicit owner approval. Executed sandbox outcomes feed back into Stage 02.",
    code: `def execute(self, run_id: int) -> dict:
    run = self.get(run_id)
    if run["status"] != "approved":
        raise ApprovalRequired("owner approval required before execution")
    result = self.sandbox.execute(self._campaign_plan(run["plan"]))
    self.bandit.update(result.clicks, result.impressions)
    update_run(db, run_id, "executed", asdict(result))`,
    inputs: [
      "Explicit owner approval POST /agent/runs/{id}/approve",
      "Grounded explanation + verified allocation plan",
    ],
    outputs: [
      "Simulated clicks & impressions per arm",
      "Append-only audit_log records in SQLite",
    ],
  },
];

const TAB_KEYS = ["overview", "math", "contract", "code"];
const TAB_LABELS = {
  overview: "Overview",
  math: "Math formula",
  contract: "Data contract",
  code: "Python code",
};

export default function AnimatedPipeline({ state, runs = [] }) {
  const [activeStageIndex, setActiveStageIndex] = useState(2);
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [activeTab, setActiveTab] = useState("overview");
  const timerRef = useRef(null);
  const tabRefs = useRef([]);

  useEffect(() => {
    if (!isPlaying) {
      if (timerRef.current) clearInterval(timerRef.current);
      return undefined;
    }
    const intervalMs = Math.round(2400 / speed);
    timerRef.current = setInterval(() => {
      setActiveStageIndex((prev) => (prev + 1) % PIPELINE_STAGES.length);
    }, intervalMs);

    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [isPlaying, speed]);

  const activeStage = PIPELINE_STAGES[activeStageIndex];
  const totalImps = (state?.variants || []).reduce((s, v) => s + (v.impressions_seen || 0), 0);
  const totalClicks = (state?.variants || []).reduce((s, v) => s + (v.clicks_seen || 0), 0);
  const pendingCount = runs.filter((r) => r.status === "proposed").length;

  const liveFactsByIndex = {
    "01": `Current ceiling: ${money(state?.max_total_budget ?? 10000)} per run`,
    "02": `Live memory: ${whole(totalImps)} impressions, ${whole(totalClicks)} clicks`,
    "03": "Trained on 14k / held-out 6k Criteo rows",
    "04": `Floor: ${percent(state?.exploration_floor ?? 0.01, 1)} across ${(state?.variants || []).length || 5} variants`,
    "05": `${runs.length} runs logged · ${pendingCount} awaiting sign-off`,
  };

  const handleTabKeyDown = (e, idx) => {
    if (e.key === "ArrowRight") {
      const next = (idx + 1) % TAB_KEYS.length;
      setActiveTab(TAB_KEYS[next]);
      tabRefs.current[next]?.focus();
    } else if (e.key === "ArrowLeft") {
      const prev = (idx - 1 + TAB_KEYS.length) % TAB_KEYS.length;
      setActiveTab(TAB_KEYS[prev]);
      tabRefs.current[prev]?.focus();
    }
  };

  return (
    <div className="pipeline-workspace">
      <div className="section-masthead">
        <div>
          <h1 className="section-title">Decision Pipeline</h1>
          <p className="section-description">
            Request validation, Criteo X-Learner uplift ranking, Thompson Sampling split, and owner sign-off
          </p>
        </div>

        <div className="pipeline-playback-toolbar" role="group" aria-label="Pipeline trace playback controls">
          <div className="playback-buttons">
            <button
              type="button"
              className="btn btn-secondary btn-icon-sq"
              onClick={() => {
                setIsPlaying(false);
                setActiveStageIndex((prev) => (prev > 0 ? prev - 1 : PIPELINE_STAGES.length - 1));
              }}
              aria-label="Previous pipeline stage"
            >
              <ChevronLeft size={16} strokeWidth={1.5} aria-hidden="true" />
            </button>

            <button
              type="button"
              className={`btn ${isPlaying ? "btn-secondary" : "btn-primary"}`}
              onClick={() => setIsPlaying((p) => !p)}
              aria-pressed={isPlaying}
            >
              {isPlaying ? (
                <Pause size={16} strokeWidth={1.5} aria-hidden="true" />
              ) : (
                <Play size={16} strokeWidth={1.5} aria-hidden="true" />
              )}
              <span>{isPlaying ? "Pause trace" : "Play live trace"}</span>
            </button>

            <button
              type="button"
              className="btn btn-secondary btn-icon-sq"
              onClick={() => {
                setIsPlaying(false);
                setActiveStageIndex((prev) => (prev + 1) % PIPELINE_STAGES.length);
              }}
              aria-label="Next pipeline stage"
            >
              <ChevronRight size={16} strokeWidth={1.5} aria-hidden="true" />
            </button>

            <button
              type="button"
              className="btn btn-secondary btn-icon-sq"
              onClick={() => {
                setIsPlaying(false);
                setActiveStageIndex(0);
              }}
              aria-label="Reset pipeline to stage 1"
            >
              <RotateCcw size={16} strokeWidth={1.5} aria-hidden="true" />
            </button>
          </div>

          <div className="speed-toggle-group" role="group" aria-label="Playback speed">
            <span className="speed-label">Speed</span>
            {[1, 2].map((s) => (
              <button
                key={s}
                type="button"
                className={`speed-pill tabular-nums ${speed === s ? "active" : ""}`}
                onClick={() => setSpeed(s)}
                aria-pressed={speed === s}
              >
                {s}.0×
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Connected 5-Station Pipeline Rail */}
      <div className="pipeline-canvas-card">
        <div className="canvas-header">
          <span className="canvas-stage-counter tabular-nums">
            Stage {activeStage.index} / 05 · {activeStage.name}
          </span>
          <span className="canvas-hint">{liveFactsByIndex[activeStage.index]}</span>
        </div>

        <div className="pipeline-signal-track" aria-hidden="true">
          <div
            className={`pipeline-signal-fill ${isPlaying ? "animating" : ""}`}
            style={{ width: `${((activeStageIndex + 1) / PIPELINE_STAGES.length) * 100}%` }}
          />
        </div>

        <div className="stages-flow-grid" role="list" aria-label="Pipeline stages">
          {PIPELINE_STAGES.map((stage, idx) => {
            const isSelected = activeStageIndex === idx;
            const isPassed = idx < activeStageIndex;

            return (
              <button
                key={stage.id}
                type="button"
                role="listitem"
                className={`stage-node-card ${isSelected ? "selected" : ""} ${isPassed ? "passed" : ""}`}
                onClick={() => {
                  setIsPlaying(false);
                  setActiveStageIndex(idx);
                }}
                aria-current={isSelected ? "step" : undefined}
              >
                <div className="stage-top-row">
                  <span className="stage-step-tag tabular-nums">{stage.index}</span>
                  <span className="stage-status-dot" aria-hidden="true" />
                </div>

                <h2 className="stage-name">{stage.name}</h2>
                <p className="stage-subtitle">{stage.subtitle}</p>
                <span className="stage-tech-label">{stage.tech}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Stage Specification Sheet */}
      <div className="inspector-panel-card">
        <div className="inspector-header">
          <div className="inspector-title-area">
            <span className="inspector-overline">Stage specification · {activeStage.tag}</span>
            <h2 className="inspector-main-title">
              {activeStage.index}. {activeStage.name}
            </h2>
            <div className="inspector-module-path">
              <code>{activeStage.module}</code> · {activeStage.tech}
            </div>
          </div>

          <div className="inspector-tabs" role="tablist" aria-label="Stage detail sections">
            {TAB_KEYS.map((key, idx) => (
              <button
                key={key}
                ref={(el) => {
                  tabRefs.current[idx] = el;
                }}
                type="button"
                role="tab"
                id={`pipeline-tab-${key}`}
                aria-selected={activeTab === key}
                aria-controls={`pipeline-panel-${key}`}
                tabIndex={activeTab === key ? 0 : -1}
                className={`inspector-tab ${activeTab === key ? "active" : ""}`}
                onClick={() => setActiveTab(key)}
                onKeyDown={(e) => handleTabKeyDown(e, idx)}
              >
                {TAB_LABELS[key]}
              </button>
            ))}
          </div>
        </div>

        <div
          className="inspector-content"
          role="tabpanel"
          id={`pipeline-panel-${activeTab}`}
          aria-labelledby={`pipeline-tab-${activeTab}`}
        >
          {activeTab === "overview" && (
            <div className="tab-pane">
              <p className="overview-text">{activeStage.description}</p>
              <div className="spec-cards-row">
                <div className="spec-card">
                  <span className="spec-card-title">Live runtime telemetry</span>
                  <span className="spec-card-val tabular-nums">{liveFactsByIndex[activeStage.index]}</span>
                </div>
                <div className="spec-card">
                  <span className="spec-card-title">Safety invariant</span>
                  <span className="spec-card-val">{activeStage.tag}</span>
                </div>
                <div className="spec-card">
                  <span className="spec-card-title">Persistence</span>
                  <span className="spec-card-val">
                    SQLite WAL (<code>visionpilot.db</code>)
                  </span>
                </div>
              </div>
            </div>
          )}

          {activeTab === "math" && (
            <div className="tab-pane">
              <div className="formula-box">
                <span className="formula-label">Governing formulation</span>
                <code className="formula-code">{activeStage.formula}</code>
              </div>
              <p className="overview-text">{activeStage.description}</p>
            </div>
          )}

          {activeTab === "contract" && (
            <div className="tab-pane">
              <div className="contract-grid">
                <div className="contract-column">
                  <h3 className="contract-col-heading">Inputs consumed</h3>
                  <ul className="contract-list">
                    {activeStage.inputs.map((inp, i) => (
                      <li key={i}>{inp}</li>
                    ))}
                  </ul>
                </div>
                <div className="contract-column">
                  <h3 className="contract-col-heading">Guaranteed outputs</h3>
                  <ul className="contract-list">
                    {activeStage.outputs.map((out, i) => (
                      <li key={i}>{out}</li>
                    ))}
                  </ul>
                </div>
              </div>
            </div>
          )}

          {activeTab === "code" && (
            <div className="tab-pane">
              <div className="code-viewer-container">
                <div className="code-viewer-header">
                  <span className="code-file-name">{activeStage.module.replace(/\./g, "/")}.py</span>
                  <span className="code-lang-tag">Python 3.11</span>
                </div>
                <pre className="code-block">
                  <code>{activeStage.code}</code>
                </pre>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
