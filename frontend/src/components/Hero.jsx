import { ArrowRight, Workflow } from "lucide-react";

export default function Hero({ onStartCampaign, onViewPipeline }) {
  return (
    <section className="cockpit-masthead" aria-labelledby="masthead-heading">
      <div className="masthead-content">
        <div className="masthead-intro">
          <span className="platform-overline">Algorithmic Decision Environment</span>
          <h1 id="masthead-heading" className="masthead-title">
            Quantitative Ad Budget Allocation & Causal Targeting
          </h1>
          <p className="masthead-description">
            VisionPilot continuously balances exploration and exploitation across ad creatives using
            Thompson Sampling priors and X-Learner causal uplift estimation calibrated against 55,000+
            Criteo AI Lab benchmark records. Every allocation proposal requires explicit human authorization
            prior to simulated sandbox execution.
          </p>
        </div>

        <div className="masthead-actions">
          <button
            type="button"
            className="btn btn-primary"
            onClick={onStartCampaign}
          >
            <span>Create campaign plan</span>
            <ArrowRight size={14} aria-hidden="true" />
          </button>

          <button
            type="button"
            className="btn btn-secondary"
            onClick={onViewPipeline}
          >
            <Workflow size={14} aria-hidden="true" />
            <span>Inspect pipeline</span>
          </button>
        </div>
      </div>

      {/* Structured Technical Parameters Grid */}
      <div className="system-parameters-grid" role="region" aria-label="System parameters">
        <div className="param-card">
          <span className="param-label">Allocation policy</span>
          <span className="param-value">Thompson Sampling</span>
          <span className="param-subtext">Beta(α, β) priors · 4k draws</span>
        </div>

        <div className="param-card">
          <span className="param-label">Exploration floor</span>
          <span className="param-value">1.0% reserve</span>
          <span className="param-subtext">Guaranteed minimum per arm</span>
        </div>

        <div className="param-card">
          <span className="param-label">Causal targeting</span>
          <span className="param-value">X-Learner Uplift</span>
          <span className="param-subtext">Top 30% (+36.4 visits / 1k)</span>
        </div>

        <div className="param-card">
          <span className="param-label">Execution gate</span>
          <span className="param-value">Owner authorization</span>
          <span className="param-subtext">Zero autonomous spend</span>
        </div>
      </div>
    </section>
  );
}
