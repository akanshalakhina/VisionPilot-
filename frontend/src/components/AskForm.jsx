import { useState } from "react";
import { money } from "../format.js";
import { ArrowRight, Check, AlertCircle } from "lucide-react";

const PRESET_GOALS = [
  "Festive season sales conversion",
  "Regional store footfall acquisition",
  "Product launch traffic acquisition",
  "Flash discount promotion",
];

const PRESET_BUDGETS = [500, 1000, 2500, 5000];

export default function AskForm({ cap = 10000, busy, onSubmit }) {
  const [goal, setGoal] = useState("Festive season sales conversion");
  const [budget, setBudget] = useState("1000");

  const amount = Number(budget);
  const budgetOk = budget.trim() !== "" && Number.isFinite(amount) && amount > 0 && amount <= cap;
  const ready = goal.trim().length > 0 && budgetOk;

  function handleSubmit(event) {
    event.preventDefault();
    if (ready && !busy) {
      onSubmit(goal.trim(), amount);
    }
  }

  return (
    <div className="panel form-panel" id="ask-form-section">
      <div className="panel-header">
        <div>
          <span className="panel-overline">New Campaign Strategy</span>
          <h2 className="panel-title">Propose budget allocation</h2>
          <p className="panel-description">
            Define the target objective and capital constraints to initiate the Bayesian bandit planner.
          </p>
        </div>
      </div>

      <form onSubmit={handleSubmit} noValidate>
        <div className="form-grid">
          {/* Objective field */}
          <div className="field-group">
            <div className="field-label-row">
              <label htmlFor="goal-input" className="field-label">
                Campaign objective
              </label>
              <span className="field-hint" aria-live="polite">
                {goal.length}/500 characters
              </span>
            </div>

            <input
              id="goal-input"
              name="goal"
              type="text"
              className="text-input"
              value={goal}
              maxLength={500}
              placeholder="e.g. Maximize festive season conversion rate across regional customer segments"
              onChange={(e) => setGoal(e.target.value)}
              required
            />

            <div className="preset-row" role="group" aria-label="Objective presets">
              <span className="preset-label">Suggestions:</span>
              {PRESET_GOALS.map((preset) => (
                <button
                  key={preset}
                  type="button"
                  className={`preset-button ${goal === preset ? "selected" : ""}`}
                  onClick={() => setGoal(preset)}
                >
                  {preset}
                </button>
              ))}
            </div>
          </div>

          {/* Budget field */}
          <div className="field-group">
            <div className="field-label-row">
              <label htmlFor="budget-input" className="field-label">
                Planned capital allocation
              </label>
              <span className="field-hint">Maximum ceiling: {money(cap)}</span>
            </div>

            <div className="currency-input-container">
              <span className="currency-prefix" aria-hidden="true">₹</span>
              <input
                id="budget-input"
                name="budget"
                type="number"
                inputMode="decimal"
                min="1"
                max={cap}
                step="any"
                className="text-input currency-input"
                value={budget}
                onChange={(e) => setBudget(e.target.value)}
                aria-invalid={!budgetOk && budget.trim() !== ""}
                aria-describedby={!budgetOk && budget.trim() !== "" ? "budget-error" : undefined}
                required
              />
            </div>

            <div className="preset-row" role="group" aria-label="Budget presets">
              <span className="preset-label">Common tiers:</span>
              {PRESET_BUDGETS.filter((b) => b <= cap).map((b) => (
                <button
                  key={b}
                  type="button"
                  className={`preset-button font-tabular ${amount === b ? "selected" : ""}`}
                  onClick={() => setBudget(String(b))}
                >
                  ₹{b.toLocaleString("en-IN")}
                </button>
              ))}
            </div>

            {!budgetOk && budget.trim() !== "" && (
              <p id="budget-error" className="field-error-message" role="alert">
                <AlertCircle size={13} aria-hidden="true" />
                <span>Enter an amount between ₹1.00 and {money(cap)}.</span>
              </p>
            )}
          </div>
        </div>

        {/* Pre-flight compliance checks */}
        <div className="compliance-summary">
          <div className="compliance-row">
            <Check size={13} className="text-success" aria-hidden="true" />
            <span>Boundary verification: Capital must not exceed {money(cap)}</span>
          </div>
          <div className="compliance-row">
            <Check size={13} className="text-success" aria-hidden="true" />
            <span>Exploration reserve: 1.0% minimum allocation guaranteed per variant arm</span>
          </div>
          <div className="compliance-row">
            <Check size={13} className="text-success" aria-hidden="true" />
            <span>Execution safety: Proposal remains locked until explicit human authorization</span>
          </div>
        </div>

        {/* Submit controls */}
        <div className="form-submit-row">
          <button
            type="submit"
            className="btn btn-primary"
            disabled={!ready || busy}
          >
            {busy ? (
              <>
                <span className="btn-spinner" aria-hidden="true"></span>
                <span>Calculating allocation matrix...</span>
              </>
            ) : (
              <>
                <span>Generate allocation plan</span>
                <ArrowRight size={14} aria-hidden="true" />
              </>
            )}
          </button>
          <span className="submit-disclaimer">
            The planner uses Thompson Sampling to draft budget shares. Nothing executes without owner approval.
          </span>
        </div>
      </form>
    </div>
  );
}
