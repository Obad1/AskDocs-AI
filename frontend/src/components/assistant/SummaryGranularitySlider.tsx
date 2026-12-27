import React, { useCallback, useState } from "react";
import { useModelEngine } from "../../context/ModelEngineContext";
import { useWorkspace } from "../../context/WorkspaceContext";
import { chunkText } from "../../lib/parsing/chunker";
import { sourceOverview } from "../../lib/llm/sourceStudy";
import { summarize, type RoleProfile } from "../../lib/llm/engine";

const PROFILES: RoleProfile[] = [
  "General",
  "Student",
  "Researcher",
  "Executive",
  "Legal",
];

const LEVEL_LABEL = ["", "One passage", "Three passages", "Up to six passages"];

export function SummaryGranularitySlider({
  sourceText,
}: {
  /** Text to summarize. Falls back to the first ingested document. */
  sourceText?: string;
}) {
  const { state } = useModelEngine();
  const { ws, activeDocId, setSummaryGranularity } = useWorkspace();
  const [useAI, setUseAI] = useState(false);
  const selectedText = (activeDocId && ws.documents[activeDocId]) || Object.values(ws.documents)[0] || "";

  const [profile, setProfile] = useState<RoleProfile>("General");
  const [busy, setBusy] = useState(false);
  const [output, setOutput] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  const run = useCallback(async () => {
    const text = sourceText ?? selectedText;
    if (!text) {
      setError("No document text available to summarize.");
      return;
    }
    setBusy(true);
    setError(null);
    setOutput("");
    try {
      const out = useAI ? await summarize(text, ws.summary_granularity, profile, {
        backend: state.active_backend,
        modelId: state.llm_model,
      }) : sourceOverview(chunkText(text), ws.summary_granularity)
        .map((passage) => `${passage.page ? `Page ${passage.page} · ` : ""}${passage.text}`).join("\n\n");
      if (!out) throw new Error("No readable passages found in this document.");
      setOutput(out);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, [sourceText, selectedText, ws.summary_granularity, profile, state, useAI]);

  const sourceTitle = sourceText
    ? "Provided text"
    : (() => {
        const t = selectedText;
        return t ? `${t.replace(/\s+/g, " ").trim().slice(0, 48)}…` : "";
      })();

  return (
    <div className="surface-card p-3">
      <label className="mb-3 flex items-center gap-2 text-sm">
        <input type="checkbox" checked={useAI} disabled={busy} onChange={e => { setUseAI(e.target.checked); setError(null); setOutput(""); }} />
        Use configured AI model
      </label>
      {!useAI && <p className="mb-2 text-xs text-[var(--fg-muted)]">Source overview from passages in this document.</p>}
      {useAI && <div className="mb-2 flex items-center justify-between gap-2">
        <label htmlFor="summary-profile" className="text-sm font-medium">
          Summarize for
        </label>
        <select
          id="summary-profile"
          aria-label="Audience for the summary"
          className="field px-2 py-1.5 text-xs"
          value={profile}
          disabled={busy}
          onChange={(e) => setProfile(e.target.value as RoleProfile)}
        >
          {PROFILES.map((p) => (
            <option key={p} value={p}>
              {p}
            </option>
          ))}
        </select>
      </div>}

      <label htmlFor="summary-granularity" className="block text-xs text-[var(--fg-muted)]">
        Granularity: {useAI ? ["", "Short", "Medium", "Outline"][ws.summary_granularity] : LEVEL_LABEL[ws.summary_granularity]}
      </label>
      <input
        id="summary-granularity"
        type="range"
        min={1}
        max={3}
        step={1}
        value={ws.summary_granularity}
        disabled={busy}
        onChange={(e) => setSummaryGranularity(Number(e.target.value))}
        className="w-full accent-[var(--accent)]"
      />

      {sourceTitle && (
        <div className="mt-1 truncate text-xs text-[var(--fg-muted)]">
          Source: {sourceTitle}
        </div>
      )}

      <button
        className="btn-primary mt-2 w-full px-3 py-2 text-sm"
        onClick={run}
        disabled={busy}
      >
        {busy ? "Generating…" : "Generate summary"}
      </button>

      {error && (
        <div className="mt-2 rounded-md border border-[var(--danger)] bg-[var(--danger-soft)] p-2 text-xs text-[var(--danger-fg)]">
          {error}
        </div>
      )}
      {output && (
        <div className="mt-3 whitespace-pre-wrap rounded-md bg-[var(--bg-sunken)] p-3 text-sm">
          {output}
        </div>
      )}
    </div>
  );
}
