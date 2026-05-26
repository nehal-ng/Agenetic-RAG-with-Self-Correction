import { useEffect, useMemo, useState } from "react";
import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

type NodeTraceEntry = {
  node: string;
  latency_ms: number;
  retry_count: number;
  retrieved_count: number;
  filtered_count: number;
  hallucination_score: number | null;
  answer_quality_score: number | null;
  final_status: string;
  latest_log: string;
};

type QueryResponse = {
  answer: string;
  cited_sources: string[];
  final_status: string;
  retry_count: number;
  correction_log: string[];
  node_trace: NodeTraceEntry[];
  hallucination_score: number | null;
  answer_quality_score: number | null;
  latency_ms: number;
};

type MetricsResponse = {
  total_queries: number;
  average_latency_ms: number;
  retry_rate: number;
  low_confidence_rate: number;
  average_hallucination_score: number;
  average_answer_quality_score: number;
  query_volume: number[];
};

const API_URL = "http://localhost:8000";
const steps = ["retrieve", "grade_documents", "generate", "grade_hallucination", "grade_answer_quality", "rewrite_query", "low_confidence", "finalize"];

export default function App() {
  const [query, setQuery] = useState("What principle guides grant of bail in non-bailable offences?");
  const [response, setResponse] = useState<QueryResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [activeStep, setActiveStep] = useState(0);
  const [loading, setLoading] = useState(false);
  const [url, setUrl] = useState("");
  const [uploading, setUploading] = useState(false);
  const [ingestSummary, setIngestSummary] = useState("");
  const [liveTrace, setLiveTrace] = useState<NodeTraceEntry[]>([]);

  useEffect(() => {
    fetch(`${API_URL}/metrics`).then((res) => res.json()).then(setMetrics).catch(() => undefined);
  }, []);

  async function askQuestion() {
    setLoading(true);
    setResponse(null);
    setLiveTrace([]);

    await new Promise<void>((resolve, reject) => {
      const streamUrl = `${API_URL}/query/stream?query=${encodeURIComponent(query)}`;
      const source = new EventSource(streamUrl);

      source.addEventListener("node", (event) => {
        const data = JSON.parse((event as MessageEvent).data) as NodeTraceEntry;
        setLiveTrace((prev) => [...prev, data]);
        const index = steps.indexOf(data.node);
        if (index >= 0) {
          setActiveStep(index);
        }
      });

      source.addEventListener("final", async (event) => {
        const data = JSON.parse((event as MessageEvent).data) as QueryResponse;
        setResponse(data);
        setLiveTrace(data.node_trace);
        const metricsRes = await fetch(`${API_URL}/metrics`);
        setMetrics(await metricsRes.json());
        setLoading(false);
        source.close();
        resolve();
      });

      source.onerror = () => {
        source.close();
        setLoading(false);
        reject(new Error("Streaming query failed"));
      };
    });
  }

  async function ingestUrl() {
    setUploading(true);
    setIngestSummary("");
    try {
      const form = new FormData();
      const target = `${API_URL}/ingest?url=${encodeURIComponent(url)}`;
      const res = await fetch(target, { method: "POST", body: form });
      const data = await res.json();
      setIngestSummary(`Indexed ${data.chunks_indexed} chunks successfully.`);
    } finally {
      setUploading(false);
    }
  }

  async function ingestFile(file: File) {
    setUploading(true);
    setIngestSummary("");
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch(`${API_URL}/ingest`, { method: "POST", body: form });
      const data = await res.json();
      setIngestSummary(`Indexed ${data.chunks_indexed} chunks successfully.`);
    } finally {
      setUploading(false);
    }
  }

  const confidence = useMemo(() => {
    const hallucination = response?.hallucination_score ?? 0;
    const quality = response?.answer_quality_score ?? 0;
    return Math.round(((hallucination + quality) / 2) * 100);
  }, [response]);

  return (
    <div className="min-h-screen bg-[radial-gradient(circle_at_top,_#fff8ec_0%,_#f0e3cf_50%,_#d7c5a6_100%)] text-ink">
      <div className="mx-auto max-w-6xl px-6 py-10">
        <header className="mb-10 rounded-[2rem] border border-black/10 bg-white/70 p-8 shadow-xl backdrop-blur">
          <p className="text-sm uppercase tracking-[0.35em] text-terracotta">Agentic RAG with Self-Correction</p>
          <h1 className="mt-4 font-display text-5xl leading-tight">Legal reasoning with retrieval, grading, and transparent retries.</h1>
          <p className="mt-4 max-w-3xl text-lg text-black/70">
            Ask a legal question, watch the graph repair weak retrieval, and inspect every correction decision before the answer reaches you.
          </p>
        </header>

        <div className="grid gap-6 lg:grid-cols-[1.6fr_1fr]">
          <section className="rounded-[2rem] bg-white/80 p-6 shadow-lg">
            <h2 className="font-display text-3xl">Query Interface</h2>
            <div className="mt-5 flex flex-col gap-4 md:flex-row">
              <textarea
                className="min-h-28 flex-1 rounded-3xl border border-black/10 bg-parchment p-4 text-lg outline-none"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
              <button className="rounded-3xl bg-terracotta px-6 py-4 text-lg font-semibold text-white" onClick={askQuestion} disabled={loading}>
                {loading ? "Thinking..." : "Ask"}
              </button>
            </div>

            <div className="mt-6 grid gap-3 md:grid-cols-5">
              {steps.map((step, index) => (
                <div key={step} className={`rounded-2xl border p-3 text-center text-sm ${activeStep === index ? "border-terracotta bg-terracotta text-white" : "border-black/10 bg-white"}`}>
                  {step}
                </div>
              ))}
            </div>

            {response && (
              <div className="mt-8 rounded-[1.5rem] bg-parchment p-5">
                <div className="flex items-center justify-between gap-4">
                  <h3 className="font-display text-2xl">Answer</h3>
                  <span className="rounded-full bg-moss px-4 py-2 text-sm text-white">{response.final_status}</span>
                </div>
                <p className="mt-4 text-lg leading-8">{response.answer}</p>
                <div className="mt-4 flex flex-wrap gap-2">
                  {response.cited_sources.map((source) => (
                    <span key={source} className="rounded-full border border-brass px-3 py-1 text-sm">{source}</span>
                  ))}
                </div>
                <div className="mt-6">
                  <div className="mb-2 flex justify-between text-sm">
                    <span>Confidence meter</span>
                    <span>{confidence}%</span>
                  </div>
                  <div className="h-3 rounded-full bg-white">
                    <div className="h-3 rounded-full bg-gradient-to-r from-terracotta to-moss" style={{ width: `${confidence}%` }} />
                  </div>
                </div>
                <details className="mt-6 rounded-2xl bg-white p-4">
                  <summary className="cursor-pointer text-lg font-semibold">Correction Log</summary>
                  <ul className="mt-3 space-y-2 text-sm text-black/70">
                    {response.correction_log.map((line, idx) => (
                      <li key={`${line}-${idx}`}>{line}</li>
                    ))}
                  </ul>
                </details>
              </div>
            )}
            {loading && liveTrace.length > 0 && (
              <div className="mt-6 rounded-2xl bg-white p-4">
                <h3 className="text-lg font-semibold">Live Graph Trace</h3>
                <ul className="mt-3 space-y-2 text-sm text-black/70">
                  {liveTrace.map((entry, idx) => (
                    <li key={`${entry.node}-${idx}`}>
                      {entry.node}: {entry.latest_log || "completed"} ({entry.latency_ms} ms)
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </section>

          <div className="space-y-6">
            <section className="rounded-[2rem] bg-white/80 p-6 shadow-lg">
              <h2 className="font-display text-3xl">Document Ingestion</h2>
              <label className="mt-5 flex cursor-pointer items-center justify-center rounded-[1.5rem] border border-dashed border-black/20 bg-parchment p-8 text-center">
                <input type="file" accept=".pdf,.txt" className="hidden" onChange={(e) => e.target.files?.[0] && ingestFile(e.target.files[0])} />
                <span>Drop or choose a PDF/TXT file</span>
              </label>
              <div className="mt-4 flex gap-3">
                <input className="flex-1 rounded-2xl border border-black/10 bg-parchment px-4 py-3" placeholder="Paste legal document URL" value={url} onChange={(e) => setUrl(e.target.value)} />
                <button className="rounded-2xl bg-ink px-4 py-3 text-white" onClick={ingestUrl} disabled={uploading || !url}>
                  {uploading ? "Uploading..." : "Ingest URL"}
                </button>
              </div>
              {uploading && <div className="mt-4 h-2 overflow-hidden rounded-full bg-parchment"><div className="h-full w-2/3 animate-pulse bg-terracotta" /></div>}
              {ingestSummary && <p className="mt-4 text-sm text-moss">{ingestSummary}</p>}
            </section>

            <section className="rounded-[2rem] bg-white/80 p-6 shadow-lg">
              <h2 className="font-display text-3xl">System Metrics</h2>
              {metrics && (
                <>
                  <div className="mt-5 grid grid-cols-2 gap-3">
                    <MetricCard label="Queries" value={metrics.total_queries} />
                    <MetricCard label="Avg Latency" value={`${metrics.average_latency_ms} ms`} />
                    <MetricCard label="Retry Rate" value={metrics.retry_rate} />
                    <MetricCard label="Low Confidence" value={metrics.low_confidence_rate} />
                    <MetricCard label="Hallucination" value={metrics.average_hallucination_score} />
                    <MetricCard label="Answer Quality" value={metrics.average_answer_quality_score} />
                  </div>
                  <div className="mt-6 h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={metrics.query_volume.map((value, index) => ({ index: index + 1, value }))}>
                        <XAxis dataKey="index" />
                        <YAxis />
                        <Tooltip />
                        <Line type="monotone" dataKey="value" stroke="#c96f4a" strokeWidth={3} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </>
              )}
            </section>
          </div>
        </div>
      </div>
    </div>
  );
}

function MetricCard({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="rounded-2xl bg-parchment p-4">
      <p className="text-xs uppercase tracking-[0.2em] text-black/50">{label}</p>
      <p className="mt-2 text-2xl font-semibold">{value}</p>
    </div>
  );
}
