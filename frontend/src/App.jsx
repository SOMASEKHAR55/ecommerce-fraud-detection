
import { useEffect, useState } from "react";


import {
  LayoutDashboard,
  Database,
  ChartNoAxesCombined,
  BrainCircuit,
  ReceiptText,
  ShieldCheck,
  Activity,
  Menu,
  X,
  ArrowUpRight,
  Layers3,
  FileSpreadsheet,
  Search,
  Upload,
  Download,
  LockKeyhole,
  Network,
  Target,
  TrendingUp,
  ShieldAlert,
  CheckCircle2,
  Clock3,
  Cpu,
  GitBranch,
  CircleHelp,
  ChevronUp,
ChevronDown,
} from "lucide-react";


import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  LineChart,
  Line,
  Legend,
  PieChart,
  Pie,
  Cell,
} from "recharts";

const NAV_ITEMS = [
  { id: "overview", label: "Overview", icon: LayoutDashboard, group: "MAIN" },
  { id: "dataset", label: "Dataset", icon: Database, group: "MAIN" },
  { id: "analytics", label: "Analytics", icon: ChartNoAxesCombined, group: "MAIN" },
  { id: "training", label: "Model Training & Evaluation", icon: BrainCircuit, group: "MODEL" },
  { id: "transactions", label: "Transactions", icon: ReceiptText, group: "MODEL" },
  { id: "predict", label: "Predict Fraud", icon: ShieldCheck, group: "MODEL" },
  { id: "performance", label: "Model Performance", icon: Activity, group: "MODEL" },
  { id: "live", label: "Live Prediction", icon: Network, group: "MODEL" },
];

const MODEL = {
  accuracy: 93.9577,
  precision: 39.4361,
  recall: 39.0147,
  f1: 39.2243,
  rocAuc: 81.4678,
  prAuc: 37.8211,
  threshold: 0.7532,
  annWeight: 0.1,
  dnnWeight: 0.9,
  tn: 203285,
  fp: 6616,
  fn: 6734,
  tp: 4308,
};

const DATASET_FALLBACK = {
  total_transactions: 1472952,
  fraud_transactions: 73838,
  legitimate_transactions: 1399114,
  fraud_rate: 5.01,
};

const formatNumber = (value) =>
  Number(value || 0).toLocaleString("en-IN");

const percent = (value) => `${Number(value).toFixed(2)}%`;

function MetricCard({ label, value, note, icon: Icon, accent = "blue" }) {
  return (
    <div className="metric-card">
      <div className="metric-top">
        <span>{label}</span>
        <span className={`metric-icon ${accent}`}>
          <Icon size={19} />
        </span>
      </div>
      <div className="metric-value">{value}</div>
      {note && <div className="metric-note">{note}</div>}
    </div>
  );
}

function SectionHeading({ eyebrow, title, description, icon: Icon }) {
  return (
    <div className="section-heading">
      <div className="section-heading-icon">
        <Icon size={22} />
      </div>
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h2>{title}</h2>
        {description && <p>{description}</p>}
      </div>
    </div>
  );
}

function Panel({ title, subtitle, children }) {
  return (
    <div className="panel">
      <div className="panel-heading">
        <div>
          <h3>{title}</h3>
          {subtitle && <p>{subtitle}</p>}
        </div>
      </div>
      {children}
    </div>
  );
}

function StatusTag({ children, type = "blue" }) {
  return <span className={`status-tag ${type}`}>{children}</span>;
}

function Placeholder({ icon: Icon = LockKeyhole, title, description }) {
  return (
    <div className="placeholder">
      <div className="placeholder-icon"><Icon size={28} /></div>
      <h3>{title}</h3>
      <p>{description}</p>
      <StatusTag type="orange">Backend integration pending</StatusTag>
    </div>
  );
}

// OVERVIEW PAGE

function Overview({ dataset }) {
  return (
    <>
      <div className="hero-card">
        <div className="hero-content">
          <div className="hero-label">
            <span className="live-dot" />
            MACHINE LEARNING SECURITY PLATFORM
          </div>

          <h2>Intelligent Fraud Detection</h2>

          <p>
            An experimental analysis of transaction fraud detection using
            baseline and hybrid deep learning approaches.
          </p>

          <div className="hero-tags">
            <span>ANN</span>
            <span>DNN</span>
            <span>SMOTENC</span>
            <span>LDA</span>
            <span>HYBRID MODEL</span>
          </div>
        </div>

        <div className="hero-art">
          <div className="hero-orbit orbit-one" />
          <div className="hero-orbit orbit-two" />
          <div className="hero-shield">
            <ShieldCheck size={65} />
          </div>
          <div className="hero-node node-one"><Cpu size={19} /></div>
          <div className="hero-node node-two"><Database size={19} /></div>
          <div className="hero-node node-three"><Activity size={19} /></div>
        </div>
      </div>

      <SectionHeading
        eyebrow="SYSTEM SUMMARY"
        title="Overall System Performance"
        description="Final test-set evaluation of the optimized Hybrid ANN–DNN model."
        icon={ChartNoAxesCombined}
      />

      <div className="metrics-grid">
        <MetricCard label="Accuracy" value={percent(MODEL.accuracy)} note="Test dataset" icon={Target} />
        <MetricCard label="Precision" value={percent(MODEL.precision)} note="Fraud detection" icon={ShieldCheck} accent="purple" />
        <MetricCard label="Recall" value={percent(MODEL.recall)} note="Fraud identification" icon={Search} accent="orange" />
        <MetricCard label="F1 Score" value={percent(MODEL.f1)} note="Precision-recall balance" icon={TrendingUp} accent="green" />
        <MetricCard label="ROC-AUC" value={percent(MODEL.rocAuc)} note="Classification ability" icon={Activity} accent="purple" />
        <MetricCard label="PR-AUC" value={percent(MODEL.prAuc)} note="Precision-recall area" icon={Layers3} accent="orange" />
      </div>

      <SectionHeading
        eyebrow="DATASET SNAPSHOT"
        title="Transaction Overview"
        description="Overall dataset distribution used in the experiment."
        icon={Database}
      />

      <div className="metrics-grid dataset-metrics">
        <MetricCard label="Total Transactions" value={formatNumber(dataset.total_transactions)} note="Complete dataset" icon={Database} />
        <MetricCard label="Fraud Transactions" value={formatNumber(dataset.fraud_transactions)} note={`${dataset.fraud_rate}% of dataset`} icon={ShieldAlert} accent="orange" />
        <MetricCard label="Legitimate Transactions" value={formatNumber(dataset.legitimate_transactions)} note="Non-fraud transactions" icon={CheckCircle2} accent="green" />
      </div>

      <div className="two-column">
        <Panel title="Dataset Class Distribution" subtitle="Fraud versus legitimate transactions">
          <div className="chart-wrap">
            <ResponsiveContainer width="100%" height={260}>
              <PieChart>
                <Pie
                  data={[
                    { name: "Legitimate", value: dataset.legitimate_transactions },
                    { name: "Fraud", value: dataset.fraud_transactions },
                  ]}
                  dataKey="value"
                  nameKey="name"
                  innerRadius={65}
                  outerRadius={95}
                  paddingAngle={4}
                >
                  <Cell fill="#438cf5" />
                  <Cell fill="#f06b75" />
                </Pie>
                <Tooltip formatter={(value) => formatNumber(value)} />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        <Panel title="Hybrid Model Architecture" subtitle="Optimized ensemble configuration">
          <div className="architecture-mini">
            <div className="architecture-item">
              <div className="architecture-icon purple"><BrainCircuit /></div>
              <div>
                <strong>ANN</strong>
                <span>Shallow pattern learning</span>
              </div>
              <b>10%</b>
            </div>

            <div className="architecture-item">
              <div className="architecture-icon blue"><Network /></div>
              <div>
                <strong>DNN</strong>
                <span>Deep non-linear patterns</span>
              </div>
              <b>90%</b>
            </div>

            <div className="architecture-result">
              <ShieldCheck size={20} />
              <div>
                <strong>Hybrid Prediction</strong>
                <span>Weighted ensemble output</span>
              </div>
            </div>
          </div>
        </Panel>
      </div>

      <div className="info-banner">
        <ShieldCheck size={22} />
        <div>
          <strong>Final model: Optimized Extended Hybrid ANN–DNN</strong>
          <p>ANN weight: 0.1 · DNN weight: 0.9 · Decision threshold: 0.7532</p>
        </div>
      </div>
    </>
  );
}

// DATASET PAGE

function DatasetPage({ dataset }) {
  const distribution = [
    { name: "Legitimate", count: dataset.legitimate_transactions, fill: "#438cf5" },
    { name: "Fraud", count: dataset.fraud_transactions, fill: "#f06b75" },
  ];

  return (
    <>
      <SectionHeading
        title="DATA EXPLORATION"
        
        icon={Database}
      />

      <div className="metrics-grid">
        <MetricCard label="Total Records" value={formatNumber(dataset.total_transactions)} icon={Database} />
        <MetricCard label="Fraud Records" value={formatNumber(dataset.fraud_transactions)} icon={ShieldAlert} accent="orange" />
        <MetricCard label="Legitimate Records" value={formatNumber(dataset.legitimate_transactions)} icon={CheckCircle2} accent="green" />
        <MetricCard label="Fraud Rate" value={`${dataset.fraud_rate}%`} icon={Activity} accent="purple" />
      </div>

      <div className="two-column">
        <Panel title="Class Distribution" subtitle="Transaction count by class">
          <div className="chart-wrap">
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#293241" />
                <XAxis dataKey="name" stroke="#929daf" />
                <YAxis stroke="#929daf" />
                <Tooltip formatter={(value) => formatNumber(value)} />
                <Bar dataKey="count" radius={[7, 7, 0, 0]}>
                  {distribution.map((item, index) => (
                    <Cell key={index} fill={item.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        <Panel title="Dataset Information" subtitle="Experiment data summary">
          <div className="detail-list">
            <div><span>Problem type</span><strong>Binary Classification</strong></div>
            <div><span>Target variable</span><strong>Fraud / Legitimate</strong></div>
            <div><span>Fraud percentage</span><strong>{dataset.fraud_rate}%</strong></div>
            <div><span>Training split</span><strong>70%</strong></div>
            <div><span>Validation split</span><strong>15%</strong></div>
            <div><span>Test split</span><strong>15%</strong></div>
          </div>
        </Panel>
      </div>

      <Panel title="Data Preparation" subtitle="Preprocessing steps used in the experiment">
        <div className="process-grid">
          {[
            ["01", "Data Cleaning", "Preparing transaction records"],
            ["02", "SMOTENC", "Balancing training data"],
            ["03", "LDA", "Feature transformation"],
            ["04", "Data Splitting", "Chronological 70:15:15 split"],
          ].map(([number, title, description]) => (
            <div className="process-card" key={number}>
              <span>{number}</span>
              <strong>{title}</strong>
              <p>{description}</p>
            </div>
          ))}
        </div>
      </Panel>
    </>
  );
}

// ANALYTICS PAGE

function AnalyticsPage({ dataset, thresholdData }) {
  return (
    <>
      <SectionHeading
        title="DATA INSIGHTS"

        icon={ChartNoAxesCombined}
      />

      <div className="metrics-grid">
        <MetricCard label="Fraud Rate" value={`${dataset.fraud_rate}%`} icon={ShieldAlert} accent="orange" />
        <MetricCard label="Legitimate Rate" value={`${(100 - dataset.fraud_rate).toFixed(2)}%`} icon={CheckCircle2} accent="green" />
        <MetricCard label="Total Transactions" value={formatNumber(dataset.total_transactions)} icon={Database} />
      </div>

      <div className="two-column">
        <Panel title="Transaction Class Distribution" subtitle="Actual dataset class counts">
          <div className="chart-wrap">
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={[
                { name: "Legitimate", value: dataset.legitimate_transactions },
                { name: "Fraud", value: dataset.fraud_transactions },
              ]}>
                <CartesianGrid strokeDasharray="3 3" stroke="#293241" />
                <XAxis dataKey="name" stroke="#929daf" />
                <YAxis stroke="#929daf" />
                <Tooltip formatter={(value) => formatNumber(value)} />
                <Bar dataKey="value" fill="#438cf5" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        <Panel title="Threshold Analysis" subtitle="Hybrid model validation metrics">
          {thresholdData.length ? (
            <div className="chart-wrap">
              <ResponsiveContainer width="100%" height={300}>
                <LineChart data={thresholdData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#293241" />
                  <XAxis dataKey="Threshold" stroke="#929daf" />
                  <YAxis domain={[0, 1]} stroke="#929daf" />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="Precision" stroke="#a78bfa" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="Recall" stroke="#38bdf8" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="F1" stroke="#34d399" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <Placeholder
              icon={ChartNoAxesCombined}
              title="Threshold data unavailable"
              description="The threshold analysis CSV could not be loaded."
            />
          )}
        </Panel>
      </div>

      <div className="info-banner">
        <CircleHelp size={21} />
        <div>
          <strong>Analytics note</strong>
          <p>
            Device, location and time-based patterns will be displayed only
            when the corresponding source data is available. No sample
            patterns are shown.
          </p>
        </div>
      </div>
    </>
  );
}

// MODEL TRAINING PAGE



function TrainingPage() {
  const API_BASE_URL =
    import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:5000";

  const [metrics, setMetrics] = useState(null);
  const [trainingHistory, setTrainingHistory] = useState([]);
const [historyLoading, setHistoryLoading] = useState(false);
const [historyError, setHistoryError] = useState("");
const [compareRunA, setCompareRunA] = useState("");
const [compareRunB, setCompareRunB] = useState("");
  const [trainingStatus, setTrainingStatus] = useState({
    status: "idle",
    stage: "Not started",
    progress: 0,
    message: "Model training has not started.",
    logs: [],
  });

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");


  // Fetch saved training history
useEffect(() => {
  let active = true;

  const fetchHistory = async () => {
    try {
      const response = await fetch(
        `${API_BASE_URL}/api/training/history`
      );

      if (!response.ok) {
        throw new Error("Unable to fetch training history.");
      }

      const data = await response.json();

      if (active) {
        setTrainingHistory(data.history || []);
        setHistoryError("");
      }
    } catch (err) {
      if (active) {
        setHistoryError(err.message);
      }
    } finally {
      if (active) {
        setHistoryLoading(false);
      }
    }
  };

  setHistoryLoading(true);
  fetchHistory();

  const interval = setInterval(fetchHistory, 3000);

  return () => {
    active = false;
    clearInterval(interval);
  };
}, []);
  // Fetch live training status
  useEffect(() => {
    let active = true;

    const fetchStatus = async () => {
      try {
        const response = await fetch(
          `${API_BASE_URL}/api/training/status`
        );

        if (!response.ok) {
          throw new Error("Unable to fetch training status.");
        }

        const data = await response.json();

        if (active) {
          setTrainingStatus(data);
        }
      } catch (err) {
        if (active) {
          setError(err.message);
        }
      }
    };

    fetchStatus();

    const interval = setInterval(fetchStatus, 1500);

    return () => {
      active = false;
      clearInterval(interval);
    };
  }, []);

  // Load fresh evaluation results only after evaluation completes
  useEffect(() => {
    if (trainingStatus.status !== "completed") return;

    let active = true;

    const fetchEvaluation = async () => {
      try {
        setLoading(true);

        const response = await fetch(
          `${API_BASE_URL}/api/training/evaluate`
        );

        const data = await response.json();

        if (!response.ok || data.status !== "success") {
          throw new Error(
            data.message || "Unable to load evaluation results."
          );
        }

        if (active) {
          setMetrics(data.metrics);
          setError("");
        }
      } catch (err) {
        if (active) {
          setError(err.message);
        }
      } finally {
        if (active) {
          setLoading(false);
        }
      }
    };

    fetchEvaluation();

    return () => {
      active = false;
    };
  }, [trainingStatus.status]);

  // Start actual ANN and DNN training
  const startTraining = async () => {
    try {
      setError("");
      setMetrics(null);

      const response = await fetch(
        `${API_BASE_URL}/api/training/start`,
        { method: "POST" }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.message || "Unable to start training.");
      }

      setTrainingStatus((previous) => ({
        ...previous,
        status: "running",
        stage: "Starting",
        progress: 2,
        message: data.message,
      }));
    } catch (err) {
      setError(err.message);
    }
  };

  // Start actual hybrid model evaluation
  const evaluateModels = async () => {
    try {
      setError("");
      setMetrics(null);
      setLoading(true);

      const response = await fetch(
        `${API_BASE_URL}/api/training/evaluate`,
        { method: "POST" }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.message || "Unable to start evaluation.");
      }

      setTrainingStatus((previous) => ({
        ...previous,
        status: "evaluating",
        stage: "Evaluating Hybrid Model",
        message: data.message,
      }));
    } catch (err) {
      setError(err.message);
      setLoading(false);
    }
  };

  const formatPercent = (value) => {
    const number = Number(value);
    return Number.isFinite(number)
      ? `${(number * 100).toFixed(2)}%`
      : "N/A";
  };

  const status = trainingStatus.status;
  const stage = trainingStatus.stage;

  const isRunning = status === "running";
  const isEvaluating = status === "evaluating";

  const annCompleted = [
    "Training Extended DNN",
    "Training Completed",
    "Evaluating Hybrid Model",
    "Evaluation Completed",
  ].includes(stage) || isEvaluating || status === "completed";

  const dnnCompleted = [
    "Training Completed",
    "Evaluating Hybrid Model",
    "Evaluation Completed",
  ].includes(stage) || isEvaluating || status === "completed";

  const hasTrained = [
    "trained",
    "evaluating",
    "completed",
  ].includes(status);

  const displayedMetrics = metrics
    ? [
        ["Hybrid Accuracy", metrics.accuracy],
        ["Precision", metrics.precision],
        ["Recall", metrics.recall],
        ["F1-Score", metrics.f1_score],
        ["ROC-AUC", metrics.roc_auc],
        ["PR-AUC", metrics.pr_auc],
      ]
    : [];
    const selectedRunA = trainingHistory.find(
  (run) => String(run.run_id) === compareRunA
);

const selectedRunB = trainingHistory.find(
  (run) => String(run.run_id) === compareRunB
);

const comparisonMetrics = [
  { label: "Accuracy", key: "accuracy" },
  { label: "Precision", key: "precision" },
  { label: "Recall", key: "recall" },
  { label: "F1-Score", key: "f1_score" },
  { label: "ROC-AUC", key: "roc_auc" },
  { label: "PR-AUC", key: "pr_auc" },
];

  const getModelStatus = (completed, current) => {
    if (completed) return "Completed";
    if (current) return "In Progress";
    return "Pending";
  };

  return (
    <>
      <SectionHeading
        title="MODEL TRAINING & EVALUATION"
        icon={BrainCircuit}
      />

      {/* MODEL TRAINING */}
      <Panel
        title="Model Training"
        subtitle="Live ANN and DNN training workflow"
      >
        <div className="training-control-panel">
          <div className="training-model-list">

            <div className="training-model-item">
              <BrainCircuit size={20} />
              <div>
                <strong>ANN Model</strong>
                <p>Artificial Neural Network</p>
              </div>
              <StatusTag
                type={annCompleted ? "green" : "default"}
              >
                {getModelStatus(
                  annCompleted,
                  stage === "Training ANN"
                )}
              </StatusTag>
            </div>

            <div className="training-model-item">
              <Network size={20} />
              <div>
                <strong>DNN Model</strong>
                <p>Deep Neural Network</p>
              </div>
              <StatusTag
                type={dnnCompleted ? "green" : "default"}
              >
                {getModelStatus(
                  dnnCompleted,
                  stage === "Training Extended DNN"
                )}
              </StatusTag>
            </div>

            <div className="training-model-item">
              <Layers3 size={20} />
              <div>
                <strong>Hybrid ANN–DNN</strong>
                <p>Weighted Ensemble Model</p>
              </div>
              <StatusTag
                type={status === "completed" ? "green" : "default"}
              >
                {status === "completed"
                  ? "Evaluated"
                  : "Awaiting Evaluation"}
              </StatusTag>
            </div>

          </div>

          <div className="training-action-area">
            <button
              type="button"
              onClick={startTraining}
              disabled={isRunning || isEvaluating || status === "trained"}
            >
              <BrainCircuit size={17} />

              {isRunning
                ? "Training in Progress..."
                : status === "trained"
                ? "Training Completed"
                : status === "completed"
                ? "Start Training Again"
                : "Start Training"}
            </button>

            <p>{trainingStatus.message}</p>

            <progress
              value={trainingStatus.progress || 0}
              max="100"
              style={{ width: "100%" }}
            />

            <p>
              Current Stage: <strong>{stage}</strong>
              {" | "}
              Progress: <strong>{trainingStatus.progress || 0}%</strong>
            </p>
          </div>
        </div>

        {/* LIVE TRAINING LOGS */}
        <div className="evaluation-note">
          <strong>Live Training Logs</strong>

          <div style={{ marginTop: "10px" }}>
            {trainingStatus.logs?.length > 0 ? (
              <pre
                style={{
                  whiteSpace: "pre-wrap",
                  maxHeight: "220px",
                  overflowY: "auto",
                  fontSize: "12px",
                }}
              >
                {trainingStatus.logs.join("\n")}
              </pre>
            ) : (
              <p>Training logs will appear here when training starts.</p>
            )}
          </div>
        </div>
      </Panel>

      {/* MODEL EVALUATION */}
      <Panel
        title="Model Evaluation"
        subtitle="Evaluate trained models using actual test-set results"
      >
        
<div className="evaluation-intro">
  <div>
    <strong>Model Performance Analysis</strong>
    <p>
      Review accuracy, precision, recall, F1-score,
      ROC-AUC and PR-AUC.
    </p>
  </div>

  <button
    type="button"
    onClick={evaluateModels}
    disabled={status !== "trained" || isEvaluating || loading}
  >
    <ChartNoAxesCombined size={17} />

    {isEvaluating || loading
      ? "Evaluating..."
      : status === "completed"
        ? "Evaluation Completed"
        : "Evaluate Models"}
  </button>
</div>


        {error && (
          <div className="evaluation-note">
            {error}
          </div>
        )}

        {status === "failed" && (
          <div className="evaluation-note">
            Training failed: {trainingStatus.error}
          </div>
        )}

        {status === "evaluation_failed" && (
          <div className="evaluation-note">
            Evaluation failed: {trainingStatus.error}
          </div>
        )}

        {status === "trained" && (
          <div className="evaluation-note">
            ANN and DNN training completed. You can now evaluate
            the Hybrid Model.
          </div>
        )}

        {isEvaluating && (
          <div className="evaluation-note">
            Hybrid model evaluation is running. Please wait for
            the actual results.
          </div>
        )}

        <div className="evaluation-metrics-grid">
          {displayedMetrics.length > 0 ? (
            displayedMetrics.map(([label, value]) => (
              <div className="evaluation-metric" key={label}>
                <span>{label}</span>
                <strong>{formatPercent(value)}</strong>
              </div>
            ))
          ) : (
            <div className="evaluation-note">
              {status === "idle"
                ? "Start training first to enable model evaluation."
                : "Evaluation results will appear here after successful evaluation."}
            </div>
          )}
        </div>

        {metrics && (
          <>
            <div className="evaluation-note">
              Latest evaluation results generated successfully
              by the Flask backend.
            </div>

            <div className="evaluation-note">
              ANN Weight: {Number(metrics.ann_weight).toFixed(2)}
              {" | "}
              DNN Weight: {Number(metrics.dnn_weight).toFixed(2)}
              {" | "}
              Threshold: {Number(metrics.threshold).toFixed(5)}
            </div>
          </>
        )}

         </Panel>

      {/* TRAINING HISTORY */}
      <Panel
        title="Training History"
        subtitle="Previous ANN, DNN and Hybrid model experiments"
      >
        {historyError && (
          <div className="evaluation-note">
            {historyError}
          </div>
        )}

        {historyLoading && trainingHistory.length === 0 && (
          <div className="evaluation-note">
            Loading previous training runs...
          </div>
        )}

        {!historyLoading && trainingHistory.length === 0 && !historyError && (
          <div className="evaluation-note">
            No previous training runs found.
          </div>
        )}

        {trainingHistory.map((run) => (
          <div className="evaluation-note" key={run.run_id}>
            <div style={{
              display: "flex",
              justifyContent: "space-between",
              flexWrap: "wrap",
              gap: "10px"
            }}>
              <strong>Training Run #{run.run_id}</strong>

              <StatusTag
                type={run.status === "completed" ? "green" : "default"}
              >
                {run.status.toUpperCase()}
              </StatusTag>
            </div>

            <p>
              Started: {run.started_at
                ? new Date(run.started_at).toLocaleString()
                : "N/A"}
            </p>

            <p>
              Completed: {run.completed_at
                ? new Date(run.completed_at).toLocaleString()
                : "Not completed"}
            </p>

            <p>
              Stage: <strong>{run.stage}</strong>
            </p>

            {run.results && (
              <>
                <div className="evaluation-metrics-grid">
                  {[
                    ["Accuracy", run.results.accuracy],
                    ["Precision", run.results.precision],
                    ["Recall", run.results.recall],
                    ["F1-Score", run.results.f1_score],
                    ["ROC-AUC", run.results.roc_auc],
                    ["PR-AUC", run.results.pr_auc],
                  ].map(([label, value]) => (
                    <div className="evaluation-metric" key={label}>
                      <span>{label}</span>
                      <strong>{formatPercent(value)}</strong>
                    </div>
                  ))}
                </div>

                <p>
                  ANN Weight: {Number(run.results.ann_weight).toFixed(2)}
                  {" | "}
                  DNN Weight: {Number(run.results.dnn_weight).toFixed(2)}
                  {" | "}
                  Threshold: {Number(run.results.threshold).toFixed(5)}
                </p>
              </>
            )}

            {run.error && (
              <p>Error: {run.error}</p>
            )}
          </div>
        ))}
         
<Panel
  title="Compare Training Runs"
  subtitle="Analyze and compare model performance across training experiments"
>
  <div className="run-comparison">

    <div className="run-comparison-selectors">
      <div className="run-select-group">
        <label>FIRST TRAINING RUN</label>
        <select
          value={compareRunA}
          onChange={(e) => setCompareRunA(e.target.value)}
        >
          <option value="">Select First Run</option>
          {trainingHistory
            .filter((run) => run.status === "completed" && run.results)
            .map((run) => (
              <option key={run.run_id} value={String(run.run_id)}>
                Run #{run.run_id}
              </option>
            ))}
        </select>
      </div>

      <div className="run-select-group">
        <label>SECOND TRAINING RUN</label>
        <select
          value={compareRunB}
          onChange={(e) => setCompareRunB(e.target.value)}
        >
          <option value="">Select Second Run</option>
          {trainingHistory
            .filter(
              (run) =>
                run.status === "completed" &&
                run.results &&
                String(run.run_id) !== compareRunA
            )
            .map((run) => (
              <option key={run.run_id} value={String(run.run_id)}>
                Run #{run.run_id}
              </option>
            ))}
        </select>
      </div>
    </div>

    {selectedRunA && selectedRunB ? (
      <>
        <div className="run-comparison-heading">
          <h3>Performance Comparison</h3>
          <p>Comparing results from two completed experiments</p>
        </div>

        <div className="run-comparison-table-wrapper">
          <table className="run-comparison-table">
            <thead>
              <tr>
                <th>Evaluation Metric</th>
                <th>Run #{selectedRunA.run_id}</th>
                <th>Run #{selectedRunB.run_id}</th>
                <th>Best Performance</th>
              </tr>
            </thead>
            <tbody>
              {comparisonMetrics.map(({ label, key }) => {
                const valueA = selectedRunA.results[key];
                const valueB = selectedRunB.results[key];

                return (
                  <tr key={key}>
                    <td>{label}</td>
                    <td>{formatPercent(valueA)}</td>
                    <td>{formatPercent(valueB)}</td>
                    <td>
                      <span className="run-best-result">
                        {valueA > valueB
                          ? `Run #${selectedRunA.run_id}`
                          : valueB > valueA
                          ? `Run #${selectedRunB.run_id}`
                          : "Equal"}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="run-weight-comparison">
          <h3>Hybrid Model Configuration</h3>
          <div className="run-weight-grid">
            {[selectedRunA, selectedRunB].map((run) => (
              <div className="run-weight-card" key={run.run_id}>
                <strong>Run #{run.run_id}</strong>
                <p>ANN Weight: {Number(run.results.ann_weight).toFixed(2)}</p>
                <p>DNN Weight: {Number(run.results.dnn_weight).toFixed(2)}</p>
                <p>Threshold: {Number(run.results.threshold).toFixed(5)}</p>
              </div>
            ))}
          </div>
        </div>
      </>
    ) : (
      <div className="run-comparison-empty">
        <h3>Select Two Completed Runs</h3>
        <p>Choose two training experiments to compare their evaluation metrics and hybrid configurations.</p>
      </div>
    )}
  </div>
</Panel>


      </Panel>
    </>
  );
}

// TRANSACTIONS PAGE

function TransactionsPage() {
  const API_BASE_URL =
    import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:5000";

  const [transactions, setTransactions] = useState([]);
  const [page, setPage] = useState(1);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const limit = 50;

  useEffect(() => {
    const fetchTransactions = async () => {
      try {
        setLoading(true);
        setError("");

        const response = await fetch(
          `${API_BASE_URL}/api/transactions?page=${page}&limit=${limit}`
        );

        if (!response.ok) throw new Error("Failed to fetch transactions");

        const data = await response.json();

        setTransactions(data.transactions);
        setTotal(data.total);
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    };

    fetchTransactions();
  }, [page, API_BASE_URL]);

  return (
    <>
      <SectionHeading
        
        title="TRANSACTION MONITORING"
  
        icon={ReceiptText}
      />

      <Panel
        title="Sample Transactions"
subtitle={`${total.toLocaleString()} sample transaction records from the original 1,472,952 transactions`}
      >
        {loading ? (
          <p className="history-message">Loading transactions...</p>
        ) : error ? (
          <p className="history-message">{error}</p>
        ) : (
          <>
            <div className="history-table-container">
              <table>
                <thead>
                  <tr>
                    <th>Transaction ID</th>
                    <th>Date</th>
                    <th>Amount</th>
                    <th>Payment</th>
                    <th>Category</th>
                    <th>Device</th>
                    <th>Recorded Fraud Probability</th>
                    <th>Actual Status</th>
                    <th>Dataset Prediction</th>
                  </tr>
                </thead>

                <tbody>
                  {transactions.map((item) => (
                    <tr key={item["Transaction ID"]}>
                      <td>{item["Transaction ID"]?.slice(0, 8)}...</td>
                      <td>{item["Transaction Date"]}</td>
                      <td>${Number(item["Transaction Amount"]).toFixed(2)}</td>
                      <td>{item["Payment Method"]}</td>
                      <td>{item["Product Category"]}</td>
                      <td>{item["Device Used"]}</td>
                      <td>
                        {(Number(item.fraud_probability) * 100).toFixed(2)}%
                      </td>
                      <td>
                        {Number(item.is_fraud) === 1 ? "FRAUD" : "LEGITIMATE"}
                      </td>
                      <td>
                        {Number(item.fraud_prediction) === 1
                          ? "FRAUD"
                          : "LEGITIMATE"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="history-message">
              <button
                disabled={page === 1}
                onClick={() => setPage((p) => p - 1)}
              >
                Previous
              </button>

              {" "}Page {page} of {Math.ceil(total / limit).toLocaleString()}{" "}

              <button
                disabled={page >= Math.ceil(total / limit)}
                onClick={() => setPage((p) => p + 1)}
              >
                Next
              </button>
            </div>
          </>
        )}
      </Panel>
    </>
  );
}

// PREDICTION WORKSPACE


function PredictPage() {
  const [tab, setTab] = useState("single");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
    const [bulkFile, setBulkFile] = useState(null);
    const [bulkFileInputKey, setBulkFileInputKey] = useState(0);
    const [showRequiredColumns, setShowRequiredColumns] = useState(false);
  const [bulkLoading, setBulkLoading] = useState(false);
  const [bulkResult, setBulkResult] = useState(null);
  const [bulkError, setBulkError] = useState("");

  const API_BASE_URL =
    import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:5000";

  const [historyData, setHistoryData] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");
  const [historyRefresh, setHistoryRefresh] = useState(0);

  useEffect(() => {
    if (tab !== "history") return;

    const fetchHistory = async () => {
      setHistoryLoading(true);
      setHistoryError("");

      try {
        const response = await fetch(`${API_BASE_URL}/api/history`);
        const data = await response.json();

        if (!response.ok) {
          throw new Error(data.error || "Unable to load prediction history.");
        }

        setHistoryData(data.history || []);
      } catch (err) {
        setHistoryError(
          err.message === "Failed to fetch"
            ? "Cannot connect to Flask API. Please check the backend."
            : err.message
        );
      } finally {
        setHistoryLoading(false);
      }
    };

    fetchHistory();
  }, [tab, API_BASE_URL, historyRefresh]);

  const [form, setForm] = useState({
    "Transaction Amount": "",
    "Transaction Hour": "",
    "Transaction Date": "",
    "Quantity": "",
    "Customer Age": "",
    "Account Age Days": "",
    "Shipping Address": "",
    "Billing Address": "",
    "Payment Method": "",
    "Product Category": "",
    "Device Used": "",
  });

  const handleChange = (event) => {
    const { name, value } = event.target;
    setForm((previous) => ({ ...previous, [name]: value }));
  };

  const handleSubmit = async (event) => {
    event.preventDefault();

    setLoading(true);
    setError("");
    setResult(null);

    const payload = {
      ...form,
      "Transaction Amount": Number(form["Transaction Amount"]),
      "Transaction Hour": Number(form["Transaction Hour"]),
      "Quantity": Number(form["Quantity"]),
      "Customer Age": Number(form["Customer Age"]),
      "Account Age Days": Number(form["Account Age Days"]),
    };

    try {
      const response = await fetch(`${API_BASE_URL}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const data = await response.json();
      console.log("PREDICTION API RESPONSE:", data);

      if (!response.ok) {
        throw new Error(data.error || "Prediction request failed");
      }

      setResult(data.result);
    } catch (err) {
      setError(
        err.message === "Failed to fetch"
          ? "Cannot connect to Flask API. Please check whether the backend is running."
          : err.message
      );
    } finally {
      setLoading(false);
    }
  };

const handleDownloadSampleCSV = () => {
  const headers = [
    "Transaction Amount",
    "Transaction Hour",
    "Transaction Date",
    "Quantity",
    "Customer Age",
    "Account Age Days",
    "Shipping Address",
    "Billing Address",
    "Payment Method",
    "Product Category",
    "Device Used"
  ];

  const sampleRows = [
    [250, 10, "2026-11-27", 1, 25, 100, "Address A", "Address A", "credit card", "electronics", "mobile"],
    [1200, 14, "2026-11-27", 2, 32, 250, "Address B", "Address B", "bank transfer", "clothing", "desktop"],
    [450, 18, "2026-11-27", 1, 28, 180, "Address C", "Address C", "debit card", "electronics", "tablet"],
    [3200, 2, "2026-11-27", 3, 24, 15, "Address D", "Address E", "credit card", "electronics", "mobile"],
    [800, 12, "2026-11-27", 2, 40, 500, "Address F", "Address F", "bank transfer", "clothing", "mobile"]
  ];

  const csvContent = [
    headers.join(","),
    ...sampleRows.map(row => row.join(","))
  ].join("\n");

  const blob = new Blob(
    ["\uFEFF" + csvContent],
    { type: "text/csv;charset=utf-8;" }
  );

  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");

  link.href = url;
  link.download = "fraud_detection_sample.csv";
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);

  URL.revokeObjectURL(url);
};

  const handleRemoveBulkFile = () => {
  setBulkFile(null);
  setBulkError("");
  setBulkFileInputKey(prev => prev + 1);
};
const handleClearBulkPrediction = () => {
  setBulkFile(null);
  setBulkResult(null);
  setBulkError("");
  setBulkFileInputKey(prev => prev + 1);
};
  const handleBulkSubmit = async (event) => {
    event.preventDefault();

    if (!bulkFile) {
      setBulkError("Please select a CSV file.");
      return;
    }

if (!bulkFile.name.toLowerCase().endsWith(".csv")) {
  setBulkError("Invalid file format. Please upload a CSV file (.csv).");
  return;
}

if (bulkFile.size === 0) {
  setBulkError("Your CSV file is empty. Please upload a file containing transaction records.");
  return;
}

if (bulkFile.size > 10 * 1024 * 1024) {
  setBulkError("File is too large. Please upload a CSV under 10 MB.");
  return;
}

    
const requiredColumns = [
  "Transaction Amount",
  "Transaction Hour",
  "Transaction Date",
  "Quantity",
  "Customer Age",
  "Account Age Days",
  "Shipping Address",
  "Billing Address",
  "Payment Method",
  "Product Category",
  "Device Used"
];

const csvText = await bulkFile.text();
const headerLine = csvText.split(/\r?\n/)[0];

const uploadedColumns = headerLine
  .replace(/^\uFEFF/, "")
  .split(",")
  .map(column => column.trim().replace(/^"|"$/g, ""));

const missingColumns = requiredColumns.filter(
  column => !uploadedColumns.includes(column)
);

if (missingColumns.length > 0) {
  setBulkError(
    `Required columns are missing: ${missingColumns.join(", ")}. Please check the CSV template.`
  );
  return;
}

    setBulkLoading(true);
    setBulkError("");
    setBulkResult(null);

    try {
      const formData = new FormData();
      formData.append("file", bulkFile);

      const response = await fetch(
        `${API_BASE_URL}/api/predict/bulk`,
        {
          method: "POST",
          body: formData,
        }
      );

      const data = await response.json();
      console.log("BULK API RESPONSE:", data);

      if (!response.ok) {
        throw new Error(data.error || "Bulk prediction failed.");
      }

      setBulkResult(data);
    } catch (err) {
      setBulkError(
        err.message === "Failed to fetch"
          ? "Cannot connect to Flask API. Please check whether the backend is running."
          : err.message
      );
    } finally {
      setBulkLoading(false);
    }
  };
  const scorePercent = (value) =>
    `${(Number(value) * 100).toFixed(2)}%`;

  return (
    <>
      <SectionHeading
        
        title="FRAUD PREDICTION WORKSPACE"
        
        icon={ShieldCheck}
      />

      <div className="tab-bar">
        {[
          ["single", "Single Prediction"],
          ["bulk", "Bulk Prediction"],
          ["history", "Prediction History"],
        ].map(([id, label]) => (
          <button
            className={tab === id ? "tab active" : "tab"}
            onClick={() => setTab(id)}
            key={id}
          >
            {label}
          </button>
        ))}
      </div>

      {tab === "single" && (
        <Panel
          title="Transaction Details"
          subtitle="Enter transaction information to assess its fraud risk."
        >
          <form onSubmit={handleSubmit} className="prediction-panel">
            <div className="prediction-form-grid">

              <div className="prediction-field">
                <label>Transaction Amount</label>
                <input
                  type="number"
                  name="Transaction Amount"
                  value={form["Transaction Amount"]}
                  onChange={handleChange}
                  min="0"
                  step="0.01"
                  placeholder="Enter amount"
                  required
                />
              </div>

              <div className="prediction-field">
                <label>Transaction Hour (0–23)</label>
                <input
                  type="number"
                  name="Transaction Hour"
                  value={form["Transaction Hour"]}
                  onChange={handleChange}
                  min="0"
                  max="23"
                  placeholder="e.g. 14"
                  required
                />
              </div>

              <div className="prediction-field">
                <label>Transaction Date</label>
                <input
                  type="date"
                  name="Transaction Date"
                  value={form["Transaction Date"]}
                  onChange={handleChange}
                  required
                />
              </div>

              <div className="prediction-field">
                <label>Quantity</label>
                <input
                  type="number"
                  name="Quantity"
                  value={form["Quantity"]}
                  onChange={handleChange}
                  min="1"
                  placeholder="Enter quantity"
                  required
                />
              </div>

              <div className="prediction-field">
                <label>Customer Age</label>
                <input
                  type="number"
                  name="Customer Age"
                  value={form["Customer Age"]}
                  onChange={handleChange}
                  min="1"
                  placeholder="Enter customer age"
                  required
                />
              </div>

              <div className="prediction-field">
                <label>Account Age (Days)</label>
                <input
                  type="number"
                  name="Account Age Days"
                  value={form["Account Age Days"]}
                  onChange={handleChange}
                  min="0"
                  placeholder="e.g. 120"
                  required
                />
              </div>

              <div className="prediction-field">
                <label>Payment Method</label>
                <select
                  name="Payment Method"
                  value={form["Payment Method"]}
                  onChange={handleChange}
                  required
                >
                  <option value="">Select payment method</option>
                  <option value="bank transfer">Bank Transfer</option>
                  <option value="credit card">Credit Card</option>
                  <option value="debit card">Debit Card</option>
                  <option value="paypal">PayPal</option>
                </select>
              </div>

              <div className="prediction-field">
                <label>Product Category</label>
                <select
                  name="Product Category"
                  value={form["Product Category"]}
                  onChange={handleChange}
                  required
                >
                  <option value="">Select category</option>
                  <option value="clothing">Clothing</option>
                  <option value="electronics">Electronics</option>
                  <option value="health & beauty">Health & Beauty</option>
                  <option value="home & garden">Home & Garden</option>
                  <option value="toys & games">Toys & Games</option>
                </select>
              </div>

              <div className="prediction-field">
                <label>Device Used</label>
                <select
                  name="Device Used"
                  value={form["Device Used"]}
                  onChange={handleChange}
                  required
                >
                  <option value="">Select device</option>
                  <option value="desktop">Desktop</option>
                  <option value="mobile">Mobile</option>
                  <option value="tablet">Tablet</option>
                </select>
              </div>

              <div className="prediction-field">
                <label>Shipping Address</label>
                <input
                  type="text"
                  name="Shipping Address"
                  value={form["Shipping Address"]}
                  onChange={handleChange}
                  placeholder="Enter shipping address"
                  required
                />
              </div>

              <div className="prediction-field">
                <label>Billing Address</label>
                <input
                  type="text"
                  name="Billing Address"
                  value={form["Billing Address"]}
                  onChange={handleChange}
                  placeholder="Enter billing address"
                  required
                />
              </div>
            </div>

            <button
              type="submit"
              className="prediction-submit"
              disabled={loading}
            >
              {loading ? "Analyzing Transaction..." : "Predict Fraud"}
            </button>
          </form>

          {error && (
            <div className="prediction-error">{error}</div>
          )}

        {result && (
  <div
    className={`quick-result ${
      String(result.prediction).toUpperCase() === "FRAUD"
        ? "quick-fraud"
        : "quick-legitimate"
    }`}
  >
    <div className="quick-result-top">
      <div>
        <span className="quick-result-label">
          QUICK CLASSIFICATION
        </span>

        <h2>
          {String(result.prediction).toUpperCase()}
        </h2>

        <p>
          {String(result.prediction).toUpperCase() === "FRAUD"
            ? "This transaction has been classified as potentially fraudulent."
            : "This transaction has been classified as legitimate."}
        </p>
      </div>

      <div className="quick-result-icon">
        {String(result.prediction).toUpperCase() === "FRAUD"
          ? <ShieldAlert size={30} />
          : <ShieldCheck size={30} />}
      </div>
    </div>

    <div className="quick-result-footer">
      <span>Model</span>
      <strong>Hybrid ANN–DNN</strong>
      <span className="quick-result-status">
        Analysis Completed
      </span>
    </div>
  </div>
)}
        </Panel>
      )}

            {tab === "bulk" && (
        <Panel>
          <div className="section-header">
            <div>
              <h2>Bulk CSV Prediction</h2>
              <p>Upload a transaction CSV file to analyze multiple transactions.</p>
            </div>
          </div>

          <form onSubmit={handleBulkSubmit}>
            

<div className="bulk-guidelines">
  <div className="bulk-guidelines-heading">
    <div className="bulk-guidelines-icon">
      <FileSpreadsheet size={20} />
    </div>
    <div>
      <h3>CSV Upload Guidelines</h3>
      <p>Review these requirements before uploading your transaction data.</p>
    </div>
  </div>

  <div className="bulk-guidelines-grid">
    <div className="bulk-guideline-item">
      <span>File Format</span>
      <strong>CSV (.csv) only</strong>
    </div>
    <div className="bulk-guideline-item">
      <span>Maximum File Size</span>
      <strong>10 MB</strong>
    </div>
    <div className="bulk-guideline-item">
      <span>Maximum Records</span>
      <strong>10,000 transactions</strong>
    </div>
    <div className="bulk-guideline-item">
      <span>Required Columns</span>
      <strong>All 11 input fields</strong>
    </div>
  </div>

  <div className="bulk-guidelines-note">
    <strong>Important:</strong>
    <span>
      Ensure all required columns are present, numeric values are valid,
      and transaction records are not empty. Invalid data may prevent
      predictions from being processed.
    </span>
  </div>
  
<div className="bulk-required-columns">
  <button
    type="button"
    className="bulk-columns-toggle"
    onClick={() => setShowRequiredColumns(!showRequiredColumns)}
  >
    <span>
      <strong>View Required Columns</strong>
      <small>Check the exact column names needed in your CSV</small>
    </span>
    {showRequiredColumns
      ? <ChevronUp size={18} />
      : <ChevronDown size={18} />}
  </button>

  {showRequiredColumns && (
    <div className="bulk-columns-list">
      {[
        "Transaction Amount",
        "Transaction Hour",
        "Transaction Date",
        "Quantity",
        "Customer Age",
        "Account Age Days",
        "Shipping Address",
        "Billing Address",
        "Payment Method",
        "Product Category",
        "Device Used"
      ].map((column, index) => (
        <div className="bulk-column-item" key={column}>
          <span>{index + 1}</span>
          {column}
        </div>
      ))}
    </div>
  )}
</div>

</div>


<div className="bulk-template-action">
  <div>
    <strong>Need a sample CSV?</strong>
    <p>Download our template and fill in your transaction details.</p>
  </div>

  <button
    type="button"
    className="bulk-download-btn"
    onClick={handleDownloadSampleCSV}
  >
    <Download size={16} />
    Download Sample CSV
  </button>
</div>

<div className="form-group">
  <input
    key={bulkFileInputKey}
    id="bulk-file"
    className="bulk-file-input"
    type="file"
    accept=".csv"
    onChange={(event) => {
      setBulkFile(event.target.files[0] || null);
      setBulkResult(null);
      setBulkError("");
    }}
  />

  <label htmlFor="bulk-file" className="bulk-upload-dropzone">
    <div className="bulk-upload-icon">
      <Upload size={28} />
    </div>

    <strong>
      {bulkFile ? "CSV file selected" : "Upload your transaction dataset"}
    </strong>

    <span>
      {bulkFile
        ? bulkFile.name
        : "Click here to browse and select your CSV file"}
    </span>

    <small>CSV format only · Maximum file size depends on server configuration</small>
  </label>
</div>


            {bulkFile && (
              <p>Selected file: {bulkFile.name}</p>
            )}
            {bulkFile && (
  <button
    type="button"
    className="bulk-remove-file-btn"
    onClick={handleRemoveBulkFile}
  >
    Remove Selected File
  </button>
)}
<button
  type="button"
  className="bulk-clear-all-btn"
  onClick={handleClearBulkPrediction}
  disabled={bulkLoading}
>
  Clear All
</button>

            <button type="submit" disabled={bulkLoading || !bulkFile}>
              {bulkLoading ? "Analyzing Transactions..." : "Run Bulk Prediction"}
            </button>
          </form>

          {bulkError && (
            <p className="error-message">{bulkError}</p>
          )}

         {bulkResult && (
  <div className="bulk-results">

    <div className="bulk-results-heading">
      <div>
        <span className="bulk-results-eyebrow">
          ANALYSIS COMPLETED
        </span>
        <h3>Bulk Prediction Summary</h3>
        <p>Overview of transaction classification results.</p>
      </div>

      <span className="bulk-completed-badge">
        Completed
      </span>
    </div>

    <div className="bulk-summary-grid">

      <div className="bulk-summary-card">
        <span>Total Transactions</span>
        <strong>{bulkResult.total}</strong>
        <small>Uploaded records</small>
      </div>

      <div className="bulk-summary-card bulk-success-card">
        <span>Successful</span>
        <strong>{bulkResult.successful}</strong>
        <small>Predictions completed</small>
      </div>

      <div className="bulk-summary-card bulk-failed-card">
        <span>Failed</span>
        <strong>{bulkResult.failed}</strong>
        <small>Records not processed</small>
      </div>

    </div>

    <div className="bulk-table-heading">
      <div>
        <h3>Transaction Results</h3>
        <p>Individual prediction output for each CSV record.</p>
      </div>
    </div>

    <div className="table-container">
      <table>
        <thead>
          <tr>
            <th>CSV Row</th>
            <th>Status</th>
            <th>Prediction</th>
            <th>Hybrid Score</th>
          </tr>
        </thead>

        <tbody>
          {bulkResult.results.map((item, index) => (
            <tr key={index}>
              <td>#{item.row}</td>

              <td>
                {item.status === "success"
                  ? "Success"
                  : "Failed"}
              </td>

              <td>
                {item.status === "success"
                  ? item.result.prediction
                  : item.error || "Failed"}
              </td>

              <td>
                {item.status === "success"
                  ? `${(item.result.hybrid_score * 100).toFixed(2)}%`
                  : "—"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>

  </div>
)}
        </Panel>
      )}

      
      {tab === "history" && (
        <Panel>
          <div className="section-header">
            <div>
              <h2>Prediction History</h2>
              <p>Review previously analyzed transactions and model predictions.</p>
            </div>

            <button
              className="prediction-submit"
              onClick={() => setHistoryRefresh((previous) => previous + 1)}
            >
              Refresh History
            </button>
          </div>

          {historyLoading && (
            <p className="history-message">Loading prediction history...</p>
          )}

          {historyError && (
            <p className="prediction-error">{historyError}</p>
          )}

          {!historyLoading && !historyError && historyData.length === 0 && (
            <div className="history-empty">
              <Clock3 size={34} />
              <h3>No prediction history yet</h3>
              <p>Completed predictions will appear here.</p>
            </div>
          )}

          {!historyLoading && historyData.length > 0 && (
            <>
              <div className="history-summary">
                <div>
                  <span>Total Predictions</span>
                  <strong>{historyData.length}</strong>
                </div>
                <div>
                  <span>Fraud Detected</span>
                  <strong>
                    {historyData.filter(
                      (item) => item.result?.prediction === "FRAUD"
                    ).length}
                  </strong>
                </div>
                <div>
                  <span>Legitimate</span>
                  <strong>
                    {historyData.filter(
                      (item) => item.result?.prediction === "LEGITIMATE"
                    ).length}
                  </strong>
                </div>
              </div>

              <div className="table-container history-table-container">
                <table>
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>Date & Time</th>
                      <th>Amount</th>
                      <th>Source</th>
                      <th>ANN Score</th>
                      <th>DNN Score</th>
                      <th>Hybrid Score</th>
                      <th>Prediction</th>
                    </tr>
                  </thead>

                  <tbody>
                    {historyData.map((item) => (
                      <tr key={item.id}>
                        <td>#{item.id}</td>
                        <td>
                          {new Date(item.created_at).toLocaleString()}
                        </td>
                        <td>
                          {item.payload?.["Transaction Amount"] != null
                            ? Number(
                                item.payload["Transaction Amount"]
                              ).toFixed(2)
                            : "—"}
                        </td>
                        <td>{item.source || "single"}</td>
                        <td>
                          {item.result?.ann_score != null
                            ? `${(item.result.ann_score * 100).toFixed(2)}%`
                            : "—"}
                        </td>
                        <td>
                          {item.result?.dnn_score != null
                            ? `${(item.result.dnn_score * 100).toFixed(2)}%`
                            : "—"}
                        </td>
                        <td>
                          {item.result?.hybrid_score != null
                            ? `${(item.result.hybrid_score * 100).toFixed(2)}%`
                            : "—"}
                        </td>
                        <td>
                          <span
                            className={
                              item.result?.prediction === "FRAUD"
                                ? "history-fraud"
                                : "history-legitimate"
                            }
                          >
                            {item.result?.prediction || "—"}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </Panel>
      )}

    </>
  );
}

// MODEL PERFORMANCE PAGE
function PerformancePage({ thresholdData, rocData })  {
  return (
    <>
      <SectionHeading
       
        title="MODEL EVALUATION"
        
        icon={Activity}
      />

      <div className="metrics-grid">
        <MetricCard label="Accuracy" value={percent(MODEL.accuracy)} icon={Target} />
        <MetricCard label="Precision" value={percent(MODEL.precision)} icon={ShieldCheck} accent="purple" />
        <MetricCard label="Recall" value={percent(MODEL.recall)} icon={Search} accent="orange" />
        <MetricCard label="F1 Score" value={percent(MODEL.f1)} icon={TrendingUp} accent="green" />
        <MetricCard label="ROC-AUC" value={percent(MODEL.rocAuc)} icon={Activity} accent="purple" />
        <MetricCard label="PR-AUC" value={percent(MODEL.prAuc)} icon={Layers3} accent="orange" />
      </div>

      <Panel title="Confusion Matrix" subtitle="Optimized hybrid model — test dataset">
        <div className="confusion-wrap">
          <div className="confusion-axis">ACTUAL CLASS</div>

          <div className="confusion-grid">
            <div className="confusion-cell tn">
              <span>True Negative</span>
              <strong>{formatNumber(MODEL.tn)}</strong>
            </div>
            <div className="confusion-cell fp">
              <span>False Positive</span>
              <strong>{formatNumber(MODEL.fp)}</strong>
            </div>
            <div className="confusion-cell fn">
              <span>False Negative</span>
              <strong>{formatNumber(MODEL.fn)}</strong>
            </div>
            <div className="confusion-cell tp">
              <span>True Positive</span>
              <strong>{formatNumber(MODEL.tp)}</strong>
            </div>
          </div>

          <div className="confusion-legend">
            <span>Predicted: Legitimate</span>
            <span>Predicted: Fraud</span>
          </div>
        </div>
      </Panel>

      <Panel
        title="ROC Curve"
        subtitle="Optimized Extended Hybrid ANN–DNN model — test dataset"
      >
        {rocData.length ? (
          <div className="chart-wrap">
            <ResponsiveContainer width="100%" height={320}>
              <LineChart data={rocData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#293241" />
                <XAxis
                  dataKey="False Positive Rate"
                  type="number"
                  domain={[0, 1]}
                  stroke="#929daf"
                  label={{
                    value: "False Positive Rate",
                    position: "insideBottom",
                    offset: -5,
                    fill: "#929daf",
                  }}
                />
                <YAxis
                  dataKey="True Positive Rate"
                  type="number"
                  domain={[0, 1]}
                  stroke="#929daf"
                  label={{
                    value: "True Positive Rate",
                    angle: -90,
                    position: "insideLeft",
                    fill: "#929daf",
                  }}
                />
                <Tooltip />
                <Line
                  type="linear"
                  dataKey="True Positive Rate"
                  stroke="#38bdf8"
                  strokeWidth={2}
                  dot={false}
                  name="ROC Curve"
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <Placeholder
            title="ROC curve unavailable"
            description="Could not load the optimized hybrid ROC curve CSV."
          />
        )}
      </Panel>
      <Panel title="Threshold Analysis" subtitle="Validation-set precision, recall and F1 values">
        {thresholdData.length ? (
          <div className="chart-wrap">
            <ResponsiveContainer width="100%" height={320}>
              <LineChart data={thresholdData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#293241" />
                <XAxis dataKey="Threshold" stroke="#929daf" />
                <YAxis domain={[0, 1]} stroke="#929daf" />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="Precision" stroke="#a78bfa" strokeWidth={2} />
                <Line type="monotone" dataKey="Recall" stroke="#38bdf8" strokeWidth={2} />
                <Line type="monotone" dataKey="F1" stroke="#34d399" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <Placeholder
            title="Threshold analysis unavailable"
            description="Could not load the threshold analysis CSV."
          />
        )}
      </Panel>
      
      <div className="info-banner">
        <Target size={21} />
        <div>
          <strong>Selected decision threshold: 0.7532</strong>
          <p>Optimized using validation data. Metrics above represent test-set performance.</p>
        </div>
      </div>
    </>
  );
}

// LIVE PREDICTION PAGE


function LivePage() {
  const [form, setForm] = useState({
    "Transaction Amount": "",
    "Transaction Hour": "",
    "Transaction Date": "",
    Quantity: "",
    "Customer Age": "",
    "Account Age Days": "",
    "Shipping Address": "",
    "Billing Address": "",
    "Payment Method": "",
    "Product Category": "",
    "Device Used": "",
  });

  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const API_BASE_URL =
    import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:5000";

  const handleChange = (event) => {
    const { name, value } = event.target;
    setForm((previous) => ({ ...previous, [name]: value }));
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);

    const payload = {
      ...form,
      "Transaction Amount": Number(form["Transaction Amount"]),
      "Transaction Hour": Number(form["Transaction Hour"]),
      Quantity: Number(form.Quantity),
      "Customer Age": Number(form["Customer Age"]),
      "Account Age Days": Number(form["Account Age Days"]),
    };

    try {
      const response = await fetch(`${API_BASE_URL}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Live prediction failed.");
      }

      setResult(data.result);
    } catch (err) {
      setError(
        err.message === "Failed to fetch"
          ? "Cannot connect to Flask API. Check whether the backend is running."
          : err.message
      );
    } finally {
      setLoading(false);
    }
  };
const handleReset = () => {
  setForm({
    "Transaction Amount": "",
    "Transaction Hour": "",
    "Transaction Date": "",
    Quantity: "",
    "Customer Age": "",
    "Account Age Days": "",
    "Shipping Address": "",
    "Billing Address": "",
    "Payment Method": "",
    "Product Category": "",
    "Device Used": "",
  });

  setResult(null);
  setError("");
};
  return (
    <>
      <SectionHeading
       
        title="REAL-TIME LIVE WORKSPACE"
       
        icon={Network}
      />

      <Panel
        title="Live Transaction Analysis"
        subtitle="Enter transaction details to generate an instant model prediction."
      >
        <form onSubmit={handleSubmit} className="prediction-panel">
          <div className="prediction-form-grid">
            {[
              ["Transaction Amount", "number", "Enter amount"],
              ["Transaction Hour", "number", "0–23"],
              ["Transaction Date", "date", ""],
              ["Quantity", "number", "Enter quantity"],
              ["Customer Age", "number", "Enter customer age"],
              ["Account Age Days", "number", "Account age in days"],
            ].map(([name, type, placeholder]) => (
              <div className="prediction-field" key={name}>
                <label>{name}</label>
                <input
                  type={type}
                  name={name}
                  value={form[name]}
                  onChange={handleChange}
                  placeholder={placeholder}
                  min={type === "number" ? "0" : undefined}
                  max={name === "Transaction Hour" ? "23" : undefined}
                  step={name === "Transaction Amount" ? "0.01" : "1"}
                  required
                />
              </div>
            ))}

            {[
              {
                name: "Payment Method",
                options: [
                  "bank transfer",
                  "credit card",
                  "debit card",
                  "paypal",
                ],
              },
              {
                name: "Product Category",
                options: [
                  "clothing",
                  "electronics",
                  "health & beauty",
                  "home & garden",
                  "toys & games",
                ],
              },
              {
                name: "Device Used",
                options: ["mobile", "desktop", "tablet"],
              },
            ].map(({ name, options }) => (
              <div className="prediction-field" key={name}>
                <label>{name}</label>
                <select
                  name={name}
                  value={form[name]}
                  onChange={handleChange}
                  required
                >
                  <option value="">Select {name}</option>
                  {options.map((option) => (
                    <option value={option} key={option}>
                      {option}
                    </option>
                  ))}
                </select>
              </div>
            ))}

       {["Shipping Address", "Billing Address"].map((name) => (
  <div className="prediction-field" key={name}>
    <label>{name}</label>
    <input
      type="text"
      name={name}
      value={form[name]}
      onChange={handleChange}
      placeholder={`Enter ${name.toLowerCase()}`}
      required
    />
  </div>
))}
          </div>

          <div className="prediction-actions">
  <button
    type="submit"
    className="prediction-submit"
    disabled={loading}
  >
    {loading ? "Analyzing Transaction..." : "Run Live Prediction"}
  </button>

  <button
    type="button"
    className="prediction-reset"
    onClick={handleReset}
    disabled={loading}
  >
    Reset Form
  </button>
</div>
        </form>

       

{result && (
  <div className={`prediction-result ${
  result.prediction === "FRAUD" ? "fraud-theme" : "legitimate-theme"
}`}>
    <div className="result-header">
      <div>
        <span className="result-eyebrow">ANALYSIS COMPLETE</span>
        <h2>Live Prediction Result</h2>
        
      </div>

      <span className={`result-status ${
        result.prediction === "FRAUD" ? "fraud" : "legitimate"
      }`}>
        {result.prediction === "FRAUD" ? "FRAUD DETECTED" : "LEGITIMATE"}
      </span>
    </div>

    <div className="hybrid-result-card">
      <div className="hybrid-result-top">
        <div>
          <span>HYBRID FRAUD PROBABILITY</span>
          <h1>{(Number(result.hybrid_score) * 100).toFixed(2)}%</h1>
        </div>
        <span className="hybrid-label">HYBRID MODEL</span>
      </div>

      <div className="result-progress">
        <div
          style={{
            width: `${Math.min(100, Math.max(0, Number(result.hybrid_score) * 100))}%`
          }}
        />
      </div>

      <p>
        Decision threshold: {(Number(result.threshold) * 100).toFixed(2)}%
      </p>
    </div>

    <h3 className="model-section-title">Model Score Comparison</h3>

    <div className="model-score-grid">
      {[
        ["ANN MODEL", result.ann_score],
        ["DNN MODEL", result.dnn_score],
        ["HYBRID MODEL", result.hybrid_score],
        ["DECISION THRESHOLD", result.threshold],
      ].map(([name, score]) => (
        <div className="model-score-card" key={name}>
          <span>{name}</span>
          <strong>
            {(Number(score) * 100).toFixed(2)}%
          </strong>
          <div className="model-mini-progress">
            <div style={{
              width: `${Math.min(100, Math.max(0, Number(score) * 100))}%`
            }} />
          </div>
        </div>
      ))}
    </div>
  </div>
)}


      </Panel>
    </>
  );
}


// MAIN APPLICATION

export default function App() {
  const [activePage, setActivePage] = useState("overview");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [dataset, setDataset] = useState(DATASET_FALLBACK);
  const [thresholdData, setThresholdData] = useState([]);
    const [rocData, setRocData] = useState([]);

  useEffect(() => {
    fetch("/data/dataset_summary.json")
      .then((response) => {
        if (!response.ok) throw new Error("Dataset summary not found");
        return response.json();
      })
      .then((data) => setDataset(data))
      .catch(() => setDataset(DATASET_FALLBACK));

  fetch("/data/hybrid_threshold_analysis.csv")
  .then((response) => {
    if (!response.ok) throw new Error("Threshold CSV not found");
    return response.text();
  })
  .then((csv) => {
    const rows = csv.trim().split(/\r?\n/);
    const headers = rows[0].split(",");

    const parsed = rows.slice(1).map((row) => {
      const values = row.split(",");
      const item = {};

      headers.forEach((header, index) => {
        item[header.trim()] = Number(values[index]);
      });

      return item;
    });

    setThresholdData(parsed);
  })
  .catch(() => setThresholdData([]));

fetch("/data/optimized_extended_hybrid_roc_curve.csv")
  .then((response) => {
    if (!response.ok) throw new Error("ROC curve CSV not found");
    return response.text();
  })
  .then((csv) => {
    const rows = csv.trim().split(/\r?\n/);
    const headers = rows[0].split(",");

    const parsed = rows.slice(1).map((row) => {
      const values = row.split(",");
      const item = {};

      headers.forEach((header, index) => {
        item[header.trim()] = Number(values[index]);
      });

      return item;
    });

    setRocData(parsed);
  })
  .catch(() => setRocData([]));

}, []);

  const activeItem = NAV_ITEMS.find((item) => item.id === activePage);

  const renderPage = () => {
    switch (activePage) {
      case "dataset":
        return <DatasetPage dataset={dataset} />;

      case "analytics":
        return <AnalyticsPage dataset={dataset} thresholdData={thresholdData} />;

      case "training":
        return <TrainingPage />;

      case "transactions":
        return <TransactionsPage />;

      case "predict":
        return <PredictPage />;

      case "performance":
  return <PerformancePage thresholdData={thresholdData} rocData={rocData} />;

      case "live":
        return <LivePage />;

      default:
        return <Overview dataset={dataset} />;
    }
  };

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="brand">
          <div className="brand-mark">
            <ShieldCheck size={23} />
          </div>
          <div>
            <strong>TRANSACTION</strong>
            <small>SECURITY SYSTEM</small>
          </div>
        </div>

        {["MAIN", "MODEL"].map((group) => (
          <div key={group}>
            <div className="nav-label">{group}</div>

            {NAV_ITEMS.filter((item) => item.group === group).map((item) => {
              const Icon = item.icon;

              return (
                <button
                  key={item.id}
                  className={`nav-item ${activePage === item.id ? "active" : ""}`}
                  onClick={() => {
                    setActivePage(item.id);
                    setSidebarOpen(false);
                    window.scrollTo({ top: 0, behavior: "smooth" });
                  }}
                >
                  <Icon size={17} />
                  <span>{item.label}</span>
                  {activePage === item.id && <ArrowUpRight size={14} />}
                </button>
              );
            })}
          </div>
        ))}

        <div className="sidebar-bottom">
          <div className="model-status">
            <span className="status-light" />
            <div>
              Model evaluation data
              <small>Local project results loaded</small>
            </div>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="mobile-menu"
              onClick={() => setSidebarOpen(!sidebarOpen)}
            >
              {sidebarOpen ? <X size={19} /> : <Menu size={19} />}
            </button>

            <div>
              <h1>{activeItem?.label || "Overview"}</h1>
              <p>
                E-Commerce Transaction Security / Fraud Detection Using Machine Learning
              </p>
            </div>
          </div>

          <div className="topbar-right">
            <span className="top-pill">HYBRID ANN–DNN</span>
            <span className="top-pill">EXPERIMENTAL PROJECT</span>
          </div>
        </header>

        <div className="content">
          <div style={{ display: activePage === "overview" ? "block" : "none" }}>
  <Overview dataset={dataset} />
</div>

<div style={{ display: activePage === "dataset" ? "block" : "none" }}>
  <DatasetPage dataset={dataset} />
</div>

<div style={{ display: activePage === "analytics" ? "block" : "none" }}>
  <AnalyticsPage dataset={dataset} thresholdData={thresholdData} />
</div>

<div style={{ display: activePage === "training" ? "block" : "none" }}>
  <TrainingPage />
</div>

<div style={{ display: activePage === "transactions" ? "block" : "none" }}>
  <TransactionsPage />
</div>

<div style={{ display: activePage === "predict" ? "block" : "none" }}>
  <PredictPage />
</div>

<div style={{ display: activePage === "performance" ? "block" : "none" }}>
  <PerformancePage thresholdData={thresholdData} rocData={rocData} />
</div>

<div style={{ display: activePage === "live" ? "block" : "none" }}>
  <LivePage />
</div>

          <footer
            style={{
              borderTop: "1px solid #243144",
              marginTop: 40,
              paddingTop: 18,
              display: "flex",
              justifyContent: "space-between",
              gap: 12,
              flexWrap: "wrap",
              color: "#65748a",
              fontSize: 10,
            }}
          >
            <span>E-COMMERCE TRANSACTION SECURITY</span>
            <span>Hybrid ANN–DNN · SMOTENC · LDA</span>
          </footer>
        </div>
      </main>

      {sidebarOpen && (
        <div
          onClick={() => setSidebarOpen(false)}
          style={{
            position: "fixed",
            inset: 0,
            background: "#0008",
            zIndex: 10,
          }}
        />
      )}
    </div>
  );
}
