import { chunkText } from "../../lib/parsing/chunker";
import React, { useCallback, useEffect, useRef, useState } from "react";
import { useModelEngine } from "../../context/ModelEngineContext";
import { useWorkspace } from "../../context/WorkspaceContext";
import { useUserProfile } from "../../context/UserProfileContext";
import { answerQuery } from "../../lib/llm/engine";
import { sourceOverview } from "../../lib/llm/sourceStudy";
import { personaInstruction } from "../../lib/personas";
import { ConfidenceBadge } from "./ConfidenceBadge";
import { CitationDrawer } from "./CitationDrawer";
import PersonaPicker from "./PersonaPicker";
import DeckEditor from "./DeckEditor";
import Drawer from "../layout/Drawer";
import type { CONFIDENCE_LEVEL, RetrievedChunk } from "../../types/schema";

type Intent = "chat" | "slides";

const INTENTS: { id: Intent; label: string }[] = [
  { id: "chat", label: "Chat with docs" },
  { id: "slides", label: "Generate slides" },
];

const PLACEHOLDERS: Record<Intent, string> = {
  chat: "Ask your documents…",
  slides: "Optional title for your slides…",
};

interface Msg {
  id: string;
  role: "user" | "assistant";
  content: string;
  confidence?: CONFIDENCE_LEVEL;
  score?: number;
  chunks?: RetrievedChunk[];
  /** Assistant message that produced a deck; offers a "Open deck" action. */
  deckReady?: boolean;
}

type Slide = [string, string[]];

export function ChatPane({ slideRequest = 0 }: { slideRequest?: number }) {
  const { state } = useModelEngine();
  const { ws, activeDocId } = useWorkspace();
  const { profile } = useUserProfile();

  const [messages, setMessages] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [intent, setIntent] = useState<Intent>("chat");
  const [busy, setBusy] = useState(false);
  useEffect(() => { if (slideRequest) setIntent("slides"); }, [slideRequest]);
  const [error, setError] = useState<string | null>(null);
  const [deckOpen, setDeckOpen] = useState(false);
  const [deckTitle, setDeckTitle] = useState("");
  const [deckSlides, setDeckSlides] = useState<Slide[]>([]);
  const scrollRef = useRef<HTMLDivElement>(null);
  const cancelRef = useRef(false);

  const [engine,setEngine] = useState("source");
  const [thinking,setThinking] = useState(false);
  const compact = useRef<Worker | null>(null);
  const stopModel = useRef<(() => void) | null>(null);
  React.useEffect(() => () => {
    stopModel.current?.();
    compact.current?.terminate();
  }, []);
  function chooseEvidence(question:string, passage:string) {
    return new Promise<string>((resolve,reject)=>{
      const worker = compact.current ??= new Worker(new URL("../../workers/compact.worker.ts",import.meta.url),{type:"module"});
      const fail = () => {
        clearTimeout(timer);
        stopModel.current = null;
        worker.terminate();
        compact.current = null;
        reject(new Error("Model unavailable"));
      };
      const timer = setTimeout(fail,180000);
      stopModel.current = fail;
      worker.onerror = fail;
      worker.onmessage = ({data}) => {
        if (data.error) return fail();
        clearTimeout(timer);
        stopModel.current = null;
        worker.onerror = worker.onmessage = null;
        resolve(String(data.answer || "").trim());
      };
      worker.postMessage({question:question.slice(0,350),passage:passage.slice(0,1300)});
    });
  }

  const persona = personaInstruction(profile.personaId, profile.customPersonas);

  const answerConfig = {
    mode: ws.active_mode,
    useReranker: state.reranker_enabled,
    backend: state.active_backend,
    modelId: state.llm_model,
    threshold: ws.confidence_threshold,
    personaInstruction: persona,
  };

  const reveal = useCallback(
    async (
      assistantId: string,
      text: string,
      onProgress?: (content: string) => void,
    ) => {
      const tokens = text.split(/(\s+)/);
      for (let i = 0; i < tokens.length; i++) {
        if (cancelRef.current) break;
        await new Promise((r) => setTimeout(r, 8));
        setMessages((m) => {
          const next = m.map((msg) =>
            msg.id === assistantId
              ? { ...msg, content: msg.content + tokens[i] }
              : msg,
          );
          if (onProgress) {
            const cur = next.find((msg) => msg.id === assistantId);
            onProgress(cur?.content ?? "");
          }
          return next;
        });
      }
    },
    [],
  );

  const scrollEnd = useCallback(() => {
    requestAnimationFrame(() =>
      scrollRef.current?.scrollTo({ top: 1e9, behavior: "smooth" }),
    );
  }, []);

  const send = useCallback(
    async (raw: string) => {
      const query = raw.trim();
      if (!query) return;
      cancelRef.current = false;
      setError(null);
      setMessages((m) => [
        ...m,
        { id: `u-${Date.now()}`, role: "user", content: query },
      ]);
      setInput("");
      setBusy(true);

      const assistantId = `a-${Date.now()}`;
      setMessages((m) => [
        ...m,
        { id: assistantId, role: "assistant", content: "" },
      ]);
      try {
        let { text, result } = await answerQuery(query, {
          ...answerConfig,
          activeDocId: activeDocId ?? undefined,
          modelId: ws.active_mode === "StrictDocumentOnly" && engine !== "configured"
            ? ("" as typeof state.llm_model) : state.llm_model,
          // Rebuild from page markers so documents imported before the overlap fix
          // cannot cite text copied from an adjacent page.
          workspaceChunks: ws.active_mode === "StrictDocumentOnly" ?
            Object.entries(ws.documents).flatMap(([docId, text]) =>
              chunkText(text).map((c, i) => ({ ...c, docId, id: docId + "::chunk-" + i }))) : undefined,
        });
        if (engine === "compact" && ws.active_mode === "StrictDocumentOnly" && result.chunks?.length && !cancelRef.current) {
          setThinking(true);
          try {
            const passage = result.chunks.map(c=>c.text).join("\n").slice(0,1300);
            const span = (await chooseEvidence(query, passage)).toLowerCase();
            // Keep the full source sentence, including units, conditions and dates.
            const hits = result.chunks.filter(c=>span.length >= 2 && c.text.toLowerCase().includes(span));
            if (hits.length === 1 && passage.toLowerCase().includes(span)) {
              const hit = hits[0];
              text = "AI-selected quote · " + hit.text + (hit.page ? " (Page " + hit.page + ")" : "");
              result.chunks = [hit,...result.chunks.filter(c=>c!==hit)];
            } else text += "\n\nShowing the closest quote. AI could not isolate a unique answer.";
          } catch {
            text += "\n\nShowing the closest quote. Browser AI could not load or finish.";
          } finally { setThinking(false); }
        }
        if (cancelRef.current) {
          setMessages(m=>m.filter(msg=>msg.id!==assistantId));
          return;
        }
        await reveal(assistantId, text);
        setMessages((m) =>
          m.map((msg) =>
            msg.id === assistantId
              ? {
                  ...msg,
                  confidence: result.confidence,
                  score: result.score,
                  chunks: result.chunks,
                }
              : msg,
          ),
        );
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        setBusy(false);
        scrollEnd();
      }
    },
    [answerConfig, reveal, scrollEnd, ws.documents, activeDocId, engine, state.llm_model],
  );

  const makeSlides = useCallback((raw: string) => {
    const selected = (activeDocId && ws.documents[activeDocId]) || Object.values(ws.documents)[0] || "";
    const passages = sourceOverview(chunkText(selected), 3);
    if (!passages.length) {
      setError("Open a document with readable text before creating slides.");
      return;
    }
    const title = raw.trim() || "Document study notes";
    setError(null);
    setDeckTitle(title);
    setDeckSlides(passages.map((passage, index) => [
      index === 0 ? title : passage.page ? `Source page ${passage.page}` : `Study point ${index + 1}`,
      [passage.text, ...(index === 0 && passage.page ? [`Source page ${passage.page}`] : [])],
    ]));
    setDeckOpen(true);
  }, [activeDocId, ws.documents]);

  const exportDeck = useCallback(async () => {
    if (!deckSlides.length) return;
    try {
      const { default: PptxGenJS } = await import("pptxgenjs");
      const deck = new PptxGenJS();
      deck.layout = "LAYOUT_WIDE";
      deck.title = deckTitle;
      for (const [title, bullets] of deckSlides) {
        const slide = deck.addSlide();
        slide.background = { color: "F4F7F3" };
        slide.addText(title, { x: 0.7, y: 0.6, w: 11.8, h: 1.0, fontSize: 30, bold: true, color: "124E40", fit: "shrink" });
        slide.addText(bullets.join("\n\n"), { x: 0.7, y: 1.9, w: 11.8, h: 4.8, fontSize: 23, color: "173E34", valign: "top", fit: "shrink" });
      }
      await deck.writeFile({ fileName: "askdocs-deck.pptx" });
    } catch {
      setError("Could not export the PowerPoint file. Reopen the deck and try again.");
    }
  }, [deckSlides, deckTitle]);

  const run = useCallback(() => {
    if (busy) return;
    if (intent === "slides") void makeSlides(input);
    else void send(input);
  }, [busy, intent, input, makeSlides, send]);

  const cancel = useCallback(() => {
    cancelRef.current = true;
    stopModel.current?.();
    setError(null);
    setBusy(false);
  }, []);

  return (
    <div data-tour="chat" className="surface-card flex h-full flex-col">
      {/* Messages */}
      <div ref={scrollRef} className="flex-1 space-y-3 overflow-y-auto p-3">
        {messages.length === 0 && (
          <section className="rounded-2xl bg-[var(--accent-soft)] p-5">
            <h2 className="mb-2 text-lg font-semibold">{Object.keys(ws.documents).length ? "Ask about your reading" : "Start with a document"}</h2>
            <p className="text-sm leading-relaxed">{Object.keys(ws.documents).length ? "Use a name, date or key term from your document. Check the source passages before quoting an answer." : "Open the library and choose Add documents. Your reading and questions will appear side by side on larger screens."}</p>
          </section>
        )}
        {messages.map((m) => (
          <div
            key={m.id}
            className={`rounded-lg p-3 text-sm ${
              m.role === "user"
                ? "msg-user ml-auto max-w-[85%]"
                : "msg-ai mr-auto max-w-[90%]"
            }`}
          >
            {m.content || (busy ? "Thinking…" : "")}
            {m.role === "assistant" && m.confidence && (
              <div className="mt-2">
                <ConfidenceBadge level={m.confidence} score={m.score} />
              </div>
            )}
            {m.role === "assistant" && m.chunks && (
              <div className="mt-2">
                <CitationDrawer chunks={m.chunks} confidence={m.confidence} />
              </div>
            )}
            {m.role === "assistant" && m.deckReady && (
              <button
                type="button"
                onClick={() => setDeckOpen(true)}
                className="btn-ghost mt-2 px-3 py-1 text-xs"
              >
                Open slide deck
              </button>
            )}
          </div>
        ))}
        {error && (
          <div
            className="rounded-md border border-[var(--danger)] bg-[var(--danger-soft)] p-2 text-xs text-[var(--danger-fg)]"
            role="alert"
          >
            {error}
          </div>
        )}
      </div>

      {/* Intent-mode prompt bar */}
      <div className="shrink-0 border-t border-[var(--border)] p-3">
        <div className="mb-2 flex flex-wrap items-center gap-1">
          <div role="group" aria-label="Task to run" className="flex flex-wrap gap-1">
            {INTENTS.map((i) => (
              <button
                key={i.id}
                onClick={() => setIntent(i.id)}
                aria-pressed={intent === i.id}
                className={`rounded-md px-3 py-1.5 text-xs ${
                  intent === i.id
                    ? "bg-[var(--accent)] text-[var(--accent-fg)]"
                    : "text-[var(--fg-muted)] hover:bg-[var(--bg-sunken)]"
                }`}
              >
                {i.label}
              </button>
            ))}
          </div>
          {intent === "chat" && <div className="ml-auto"><PersonaPicker /></div>}
        </div>
        {intent==="chat" && ws.active_mode==="StrictDocumentOnly" && (
          <div className="mb-2 text-xs">
            <select aria-label="Answer engine" className="field w-full px-2 py-1.5" disabled={busy}
              value={engine} onChange={e=>setEngine(e.target.value)}>
              <option value="source">Source quotes · no model needed</option>
              <option value="compact">Browser AI · ~100 MB first download</option>
              <option value="configured">Use configured local model</option>
            </select>
            {thinking && <p role="status">Loading or running AI on this device…</p>}
          </div>
        )}
        <div className="flex gap-2">
          <input
            className="field flex-1 px-3 py-2 text-sm"
            placeholder={PLACEHOLDERS[intent]}
            value={input}
            disabled={busy}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") run();
            }}
          />
          <button
            className="btn-primary px-4 py-2 text-sm"
            onClick={busy ? cancel : run}
          >
            {busy ? "Cancel" : intent === "slides" ? "Create slides" : "Run"}
          </button>
        </div>
      </div>

      {/* Live slide deck editor (artifact studio) */}
      <Drawer
        open={deckOpen}
        title={deckTitle ? `Slide deck — ${deckTitle}` : "Slide deck"}
        onClose={() => setDeckOpen(false)}
      >
        <DeckEditor
          slides={deckSlides}
          busy={busy}
          onChange={setDeckSlides}
          onExport={exportDeck}
        />
      </Drawer>
    </div>
  );
}