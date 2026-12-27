import React, { Suspense, lazy, useEffect, useState } from "react";

import { UserProfileProvider } from "./context/UserProfileContext";
import { ModelEngineProvider } from "./context/ModelEngineContext";
import { WorkspaceProvider, useWorkspace } from "./context/WorkspaceContext";
import { AudioProvider } from "./context/AudioContext";

import ThemeProvider from "./components/layout/ThemeProvider";
import TopNavigation from "./components/layout/TopNavigation";
import WorkspaceSplitter from "./components/layout/WorkspaceSplitter";
import ZenOverlay from "./components/layout/ZenOverlay";
import DocsSidebar from "./components/layout/DocsSidebar";
import SettingsDrawer from "./components/layout/SettingsDrawer";
import SummaryDrawer from "./components/layout/SummaryDrawer";

import HardwareBenchmarkModal from "./components/onboarding/HardwareBenchmarkModal";
import ProductTour from "./components/onboarding/ProductTour";
import InteractiveDemoModal from "./components/onboarding/InteractiveDemoModal";

// ---- Heavy sibling components (lazy-loaded to keep initial bundle small) ----
// Owned by sibling subsystems; all expose named exports, so map them for React.lazy.
const lazyNamed = <M extends Record<string, any>>(
  loader: () => Promise<M>,
  name: keyof M,
) =>
  lazy(() =>
    loader().then((m) => ({ default: m[name] as React.ComponentType<any> })),
  );

const PDFViewer = lazyNamed(() => import("./components/document/PDFViewer"), "PDFViewer");
const TextCleanerModal = lazyNamed(
  () => import("./components/document/TextCleanerModal"),
  "TextCleanerModal",
);
const MultiDocMatrix = lazyNamed(
  () => import("./components/document/MultiDocMatrix"),
  "MultiDocMatrix",
);

const AudioBrief = lazy(() => import("./components/audio/AudioBrief"));
const ChatPane = lazyNamed(() => import("./components/assistant/ChatPane"), "ChatPane");
const ConfidenceBadge = lazyNamed(
  () => import("./components/assistant/ConfidenceBadge"),
  "ConfidenceBadge",
);

const FlashcardDeck = lazyNamed(
  () => import("./components/study/FlashcardDeck"),
  "FlashcardDeck",
);
const AdaptiveQuiz = lazyNamed(
  () => import("./components/study/AdaptiveQuiz"),
  "AdaptiveQuiz",
);
const FocusTopicAnalytics = lazyNamed(
  () => import("./components/study/FocusTopicAnalytics"),
  "FocusTopicAnalytics",
);
const KnowledgeGraphView = lazyNamed(
  () => import("./components/study/KnowledgeGraphView"),
  "KnowledgeGraphView",
);
const TacticalStudioView = lazy(
  () => import("./components/studio/TacticalStudioView"),
);

const MiniMediaDock = lazy(() => import("./components/audio/MiniMediaDock"));
const KaraokeTranscript = lazy(
  () => import("./components/audio/KaraokeTranscript"),
);
const VoiceInterrupter = lazy(
  () => import("./components/audio/VoiceInterrupter"),
);

const SocialCardExporter = lazy(
  () => import("./components/sharing/SocialCardExporter"),
);
const SharedWorkspaceModal = lazy(
  () => import("./components/sharing/SharedWorkspaceModal"),
);
const EmbedWidgetGenerator = lazy(
  () => import("./components/sharing/EmbedWidgetGenerator"),
);

// ---------------------------------------------------------------------------
// Error boundary so a single sibling component failing doesn't blank the app.
// ---------------------------------------------------------------------------
// After a redeploy the Vite chunk graph changes; a tab on a stale shell can
// fetch a hashed chunk that no longer exists (404). React.lazy handles its own
// promise rejections internally, so installChunkReload (unhandledrejection)
// never sees these — reload once here instead of stranding the user on the
// "{name} hit an error" overlay until they discover the button.
let boundaryReloadedChunk = false;

function isChunkLoadError(error: unknown): boolean {
  const msg = error instanceof Error ? error.message : String(error);
  return /dynamically imported module|Loading chunk .* failed|ChunkLoadError|Importing a module script failed/i.test(
    msg,
  );
}

class SafeBoundary extends React.Component<
  { name: string; overlay?: boolean; children: React.ReactNode },
  { hasError: boolean }
> {
  constructor(props: { name: string; overlay?: boolean; children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false };
  }
  static getDerivedStateFromError() {
    return { hasError: true };
  }
  componentDidCatch(error: unknown) {
    if (!boundaryReloadedChunk && isChunkLoadError(error)) {
      boundaryReloadedChunk = true;
      window.setTimeout(() => window.location.reload(), 250);
    }
  }
  render() {
    if (this.state.hasError) {
      if (this.props.overlay) {
        return (
          <OverlayMessage
            icon="⚠"
            title={`${this.props.name} hit an error`}
            body="The app is still running — reload to restore this panel."
            action="Reload app"
          />
        );
      }
      return (
        <div className="flex h-full w-full items-center justify-center p-4 text-center text-sm text-[var(--fg-muted)]">
          {this.props.name} is temporarily unavailable. Reload the page to bring it back.
        </div>
      );
    }
    return this.props.children;
  }
}

function OverlayMessage({
  icon,
  title,
  body,
  action,
}: {
  icon: string;
  title: string;
  body: string;
  action?: string;
}) {
  return (
    <div
      role="alertdialog"
      aria-label={title}
      aria-describedby="safe-error-body"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4"
    >
      <div className="w-full max-w-md rounded-2xl border border-[var(--border)] bg-[var(--bg-elevated)] p-6 text-center shadow-xl">
        <div className="mx-auto mb-2 flex h-10 w-10 items-center justify-center rounded-full bg-[var(--danger)]/10 text-lg text-[var(--danger)]">
          {icon}
        </div>
        <h2 className="text-base font-semibold text-[var(--fg)]">{title}</h2>
        <p id="safe-error-body" className="mt-1 text-sm text-[var(--fg-muted)]">
          {body}
        </p>
        {action && (
          <button
            type="button"
            className="btn-primary mt-4 w-full px-4 py-2"
            onClick={() => window.location.reload()}
          >
            {action}
          </button>
        )}
      </div>
    </div>
  );
}

function Safe({
  name,
  children,
  overlay = false,
}: {
  name: string;
  children: React.ReactNode;
  overlay?: boolean;
}) {
  return (
    <SafeBoundary name={name} overlay={overlay}>
      <Suspense
        fallback={
          overlay ? (
            <OverlayMessage
              icon="⋯"
              title={`Loading ${name}…`}
              body="Starting up a heavy module; this only takes a moment."
            />
          ) : (
            <div className="flex h-full w-full items-center justify-center text-sm text-[var(--fg-muted)]">
              Loading {name}…
            </div>
          )
        }
      >
        {children}
      </Suspense>
    </SafeBoundary>
  );
}

type LeftTab =
  | "document"
  | "studio"
  | "matrix"
  | "graph"
  | "analytics"
  | "quiz"
  | "flashcards"
  | "audio";

const LEFT_TABS: { id: LeftTab; label: string }[] = [
  { id: "document", label: "Document" },
  { id: "studio", label: "Studio" },
  { id: "matrix", label: "Matrix" },
  { id: "graph", label: "Graph" },
  { id: "analytics", label: "Topics" },
  { id: "quiz", label: "Quiz" },
  { id: "flashcards", label: "Cards" },
  { id: "audio", label: "Convert to audio" },
];

// ---------------------------------------------------------------------------
// Main shell
// ---------------------------------------------------------------------------
import { useIngest } from "./lib/parsing/ingestClient";

const samplePages = [
  "Registration closes on 15 March 2027. Bring your university ID to the workshop.",
  "The database workshop takes place in Room B214. Bring a laptop for the group exercise.",
];
const sampleQuestions = [
  "When does registration close?",
  "Where is the database workshop?",
  "What is the instructor email address?",
];

function Welcome({ enter, tour }: { enter: () => void; tour: () => void }) {
  const ingest = useIngest();
  const input = React.useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [progress, setProgress] = useState("");
  const [over, setOver] = useState(false);
  const [example, setExample] = useState<{
    question: string; passages: { text: string; page?: number }[];
  } | null>(null);
  const [examplePage, setExamplePage] = useState<number | null>(null);
  async function tryQuestion(question: string) {
    setExamplePage(null);
    try {
      const { answerQuery } = await import("./lib/llm/engine");
      const { result } = await answerQuery(question, {
        mode: "StrictDocumentOnly",
        backend: "Ollama_Local",
        modelId: "",
        workspaceChunks: samplePages.map((text, index) => ({
          id: `sample-${index}`, docId: "workshop-sample", page: index + 1, text,
        })),
      });
      setExample({ question, passages: result.chunks });
    } catch {
      setExample(null);
      setError("The sample could not start. Open the workspace or try again.");
    }
  }
  async function read(file?: File) {
    if (!file || busy) return;
    if (!/\.(pdf|docx|pptx|epub|txt|md)$/i.test(file.name)) {
      setError("Choose a PDF, Word document, PowerPoint, EPUB, TXT or Markdown file.");
      return;
    }
    setBusy(true);
    setError("");
    setProgress("Opening " + file.name);
    try {
      await ingest(file, p => setProgress(p.message || p.stage), { sourceQuotesOnly: true });
      enter();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not read this file. Try a different document.");
    } finally {
      setBusy(false);
      setProgress("");
    }
  }
  return <div className="ad-start" onDragOver={e=>{e.preventDefault();setOver(true)}}
    onDragLeave={e=>{if(!(e.relatedTarget instanceof Node) || !e.currentTarget.contains(e.relatedTarget)) setOver(false)}}
    onDrop={e=>{e.preventDefault();setOver(false);void read(e.dataTransfer.files[0])}}>
    <div className="ad-wrap">
      <header>
        <div className="ad-logo"><svg width="37" height="37" viewBox="0 0 40 40" aria-hidden="true">
          <rect width="40" height="40" rx="12" fill="#134f43"/>
          <path d="M9 11q7-1 11 3 4-4 11-3v17q-6-1-11 3-5-4-11-3Z" fill="#eeffcb"/>
          <path d="M20 14v17" stroke="#134f43" strokeWidth="2"/></svg>AskDocs</div>
        <button disabled={busy} onClick={enter}>Open workspace <span aria-hidden="true">↗</span></button>
      </header>
      <main>
        <section className="ad-intro">
          <h1>Ask your PDF.<br/><em>Check the page.</em></h1>
          <p>Find a passage in your course notes and open the page it came from. Source Quotes starts in your browser without an account or an AI model download.</p>
          <input hidden ref={input} type="file" accept=".pdf,.docx,.pptx,.epub,.txt,.md" onChange={e=>{void read(e.target.files?.[0]);e.target.value=""}}/>
          <div className="ad-actions">
            <button disabled={busy} className="ad-add" onClick={()=>input.current?.click()}>
              <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M12 16V3m-6 6 6-6 6 6M4 15v6h16v-6"/></svg>
              {busy?"Reading…":over?"Drop your file":"Add a document"}
            </button>
            <button disabled={busy} onClick={() => void read(new File(
              [samplePages.map((page, index) => `<<<PAGE ${index + 1}>>>\n${page}`).join("\n")],
              "Workshop sample.txt", { type: "text/plain" },
            ))}>Open sample workspace</button>
            <button disabled={busy} onClick={tour}>Take a tour →</button>
          </div>
          <div role="status" className="ad-formats">{progress || "PDF · DOCX · PPTX · EPUB · TXT · MD"}</div>
          <p className="ad-note">Scanned PDFs may need extra processing. Clearing browser data removes locally stored documents.</p>
          {error && <div role="alert">{error}</div>}
        </section>
        <section className="ad-proof" aria-labelledby="askdocs-proof-title">
          <p className="ad-proof-kicker">Workshop handout · 2 sample pages</p>
          <h2 id="askdocs-proof-title">Try a source check</h2>
          <div className="ad-proof-questions">
            {sampleQuestions.map(question => (
              <button key={question} aria-pressed={example?.question === question}
                onClick={() => void tryQuestion(question)}>{question}</button>
            ))}
          </div>
          <div className="ad-proof-answer" aria-live="polite">
            {example ? example.passages.length ? (
              <>
                <blockquote>{example.passages[0].text}</blockquote>
                {example.passages[0].page && <button className="ad-source-page"
                  aria-expanded={examplePage !== null}
                  onClick={() => setExamplePage(examplePage === null ? example.passages[0].page! : null)}>
                  {examplePage === null ? "Open" : "Close"} page {example.passages[0].page}
                </button>}
                {examplePage !== null && <p className="ad-proof-page">{samplePages[examplePage - 1]}</p>}
              </>
            ) : <p>No supporting passage was found in this handout.</p>
              : <p>Pick a question to see the passage AskDocs finds.</p>}
          </div>
        </section>
      </main>
      <section className="ad-guide" aria-label="Using AskDocs">
        <article><small>01</small><div><h2>Read on your device</h2><p>Your library is saved in this browser. No account needed.</p></div></article>
        <article><small>02</small><div><h2>Check the source</h2><p>Open the passages behind an answer and read them in context.</p></div></article>
        <article><small>03</small><div><h2>Practise what you read</h2><p>Switch to Quiz or Cards to test what you remember.</p></div></article>
      </section>
    </div>
  </div>;
}

function Shell() {
  const { ws, setZenMode, activeDocId, setActiveDocId, focusRequest } = useWorkspace();

  const [leftTab, setLeftTab] = useState<LeftTab>("document");
  const [sidebarOpen, setSidebarOpen] = useState(() => window.innerWidth >= 1024);
  const [asking, setAsking] = useState(false);
  const [toolsOpen, setToolsOpen] = useState(false);
  const [slideRequest, setSlideRequest] = useState(0);
  const [quizOutcomes, setQuizOutcomes] = useState<{ topic?: string; correct: boolean }[]>([]);
  const touch = React.useRef<[number,number] | null>(null);
  const changePane = (tab: LeftTab | "ask") => {
    setToolsOpen(false);
    setSidebarOpen(false);
    setAsking(tab === "ask");
    if (tab !== "ask") setLeftTab(tab);
  };
  const [entered, setEntered] = useState(false);
  const [showWelcome, setShowWelcome] = useState(
    () => new URLSearchParams(window.location.search).get("demo") === "1",
  );
  const enterWorkspace = () => {
    const url = new URL(window.location.href);
    if (url.searchParams.has("demo")) {
      url.searchParams.delete("demo");
      window.history.replaceState(window.history.state, "", url);
    }
    setShowWelcome(false);
    setEntered(true);
  };
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [summaryOpen, setSummaryOpen] = useState(false);
  const [modals, setModals] = useState({
    benchmark: false,
    tour: false,
    demo: false,
    share: false,
    social: false,
    embed: false,
    textCleaner: false,
  });

  const open = (k: keyof typeof modals) =>
    setModals((m) => ({ ...m, [k]: true }));
  const close = (k: keyof typeof modals) =>
    setModals((m) => ({ ...m, [k]: false }));

  // Opening a document from the sidebar/Matrix/Graph jumps to Document tab.
  const openDocument = (id: string) => {
    setAsking(false);
    setActiveDocId(id);
    setLeftTab("document");
    if (window.innerWidth < 1024) setSidebarOpen(false);
  };

  // Opening a document from the Matrix/Graph jumps to the Document tab.
  useEffect(() => {
    if (activeDocId) setLeftTab("document");
  }, [activeDocId]);

  // Citation chip → source jump: open the cited doc (switching tabs if needed);
  // PDFViewer listens for the transient focusRequest to scroll to the page.
  useEffect(() => {
    if (focusRequest) {
      setAsking(false);
      setToolsOpen(false);
      setActiveDocId(focusRequest.docId);
      setLeftTab("document");
    }
  }, [focusRequest, setActiveDocId]);

  // Hash deep-linking (#matrix, #document:<docId>, …): bookmarkable views that
  // survive reload, plus meaningful Back/Forward navigation between views.
  useEffect(() => {
    const views = new Set<LeftTab>([
      "document",
      "studio",
      "matrix",
      "graph",
      "analytics",
      "quiz",
      "flashcards",
    ]);
    const applyHash = () => {
      const hash = window.location.hash.replace(/^#/, "");
      const [view, doc] = hash.split(":");
      if (view && views.has(view as LeftTab)) {
        setLeftTab(view as LeftTab);
        if (doc) setActiveDocId(doc);
      }
    };
    applyHash();
    window.addEventListener("hashchange", applyHash);
    return () => window.removeEventListener("hashchange", applyHash);
  }, [setActiveDocId]);

  // Mirror the current view into the URL (replaceState keeps history tidy).
  useEffect(() => {
    const frag = activeDocId ? `${leftTab}:${activeDocId}` : leftTab;
    const expected = `#${frag}`;
    if (window.location.hash !== expected) {
      history.replaceState(null, "", expected);
    }
  }, [leftTab, activeDocId]);

  // Auto-select the first ingested document so the Document tab greets the
  // workspace instead of an empty "No document selected" state.
  useEffect(() => {
    if (!activeDocId) {
      const first = Object.keys(ws.documents)[0];
      if (first) setActiveDocId(first);
    }
  }, [ws.documents, activeDocId, setActiveDocId]);

  // Ctrl/Cmd+Shift+Z toggles Zen focus mode.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "z") {
        e.preventDefault();
        setZenMode(!ws.zen_mode_enabled);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [ws.zen_mode_enabled, setZenMode]);

  // Tour steps spotlight the sidebar (+ Add) and the audio strip — open the
  // sidebar first so the spotlight can find its anchors.
  useEffect(() => {
    if (modals.tour) setSidebarOpen(true);
  }, [modals.tour]);

  if ((showWelcome || (!entered && !Object.keys(ws.documents).length && !ws.zen_mode_enabled)) && !modals.tour) {
    return <Welcome enter={enterWorkspace} tour={() => { enterWorkspace(); open("tour"); }} />;
  }
  const leftPane = (
    <div className="flex h-full flex-col bg-[var(--bg)]">
      <nav
        data-tour="tabs"
        className="flex shrink-0 gap-1 border-b border-[var(--border)] bg-[var(--bg-elevated)] px-2 py-1 text-xs"
      >
        {LEFT_TABS.map((t) => (
          <button
            key={t.id}
            onClick={() => setLeftTab(t.id)}
            aria-pressed={leftTab === t.id}
            className={`rounded px-3 py-1.5 ${
              leftTab === t.id
                ? "bg-[var(--accent)] text-[var(--accent-fg)]"
                : "text-[var(--fg-muted)] hover:text-[var(--fg)]"
            }`}
          >
            {t.label}
          </button>
        ))}
      </nav>
      <div className={`min-h-0 flex-1 reading-surface ${leftTab === "document" ? "overflow-hidden" : "overflow-auto"}`}>
        {leftTab === "document" && (
          <Safe name="Document">
            <PDFViewer docId={activeDocId} />
          </Safe>
        )}
        {leftTab === "studio" && (
          <Safe name="TacticalStudioView">
            <TacticalStudioView />
          </Safe>
        )}
        {leftTab === "matrix" && (
          <Safe name="MultiDocMatrix">
            <MultiDocMatrix />
          </Safe>
        )}
        {leftTab === "graph" && (
          <Safe name="KnowledgeGraphView">
            <KnowledgeGraphView />
          </Safe>
        )}
        {leftTab === "analytics" && (
          <Safe name="FocusTopicAnalytics">
            <FocusTopicAnalytics results={quizOutcomes} />
          </Safe>
        )}
        {leftTab === "quiz" && (
          <Safe name="AdaptiveQuiz">
            <AdaptiveQuiz onOutcome={(outcome: { topic?: string; correct: boolean }) => setQuizOutcomes(previous => [...previous, outcome])} />
          </Safe>
        )}
        {leftTab === "audio" && <Safe name="AudioBrief"><AudioBrief /></Safe>}
        {leftTab === "flashcards" && (
          <Safe name="FlashcardDeck">
            <FlashcardDeck />
          </Safe>
        )}
      </div>
    </div>
  );

  const rightPane = (
    <div className="flex h-full flex-col bg-[var(--bg-elevated)]">
      <div className="min-h-0 flex-[1.2] overflow-hidden">
        <Safe name="ChatPane">
          <ChatPane slideRequest={slideRequest} />
        </Safe>
      </div>

      {/* Audio studio: contextual to the chat/artifact column, not a global bar. */}
      <div
        data-tour="audio"
        className="flex shrink-0 items-center gap-3 border-t border-[var(--border)] bg-[var(--bg-elevated)] px-3 py-2"
      >
        <Safe name="MiniMediaDock">
          <MiniMediaDock />
        </Safe>
        <div className="min-w-0 flex-1">
          <Safe name="KaraokeTranscript">
            <KaraokeTranscript />
          </Safe>
        </div>
        <Safe name="VoiceInterrupter">
          <VoiceInterrupter />
        </Safe>
      </div>
    </div>
  );

  return (
    <div data-panel={asking ? "ask" : "read"} className="ad-work flex h-screen w-screen flex-col overflow-hidden">
      {!ws.zen_mode_enabled && (
        <TopNavigation
          onHome={() => setShowWelcome(true)}
          sidebarOpen={sidebarOpen}
          onToggleSidebar={() => setSidebarOpen((v) => !v)}
        />
      )}

      <div className="flex min-h-0 flex-1">
        {!ws.zen_mode_enabled && (
          <DocsSidebar
            open={sidebarOpen}
            onClose={() => setSidebarOpen(false)}
            onOpenSettings={() => setSettingsOpen(true)}
            onOpenSummarize={() => setSummaryOpen(true)}
            onOpenBenchmark={() => open("benchmark")}
            onOpenTour={() => open("tour")}
            onOpenDemo={() => open("demo")}
            onOpenDocument={openDocument}
          />
        )}

        <main className="min-h-0 min-w-0 flex-1"
          onTouchStart={e=>{
            touch.current=null;
            if(window.innerWidth>820 || e.touches.length!==1 || ws.zen_mode_enabled ||
               (e.target as Element).closest("input,button,textarea,select,nav,canvas,[data-tour=audio]")) return;
            const t=e.touches[0];
            touch.current=[t.clientX,t.clientY];
          }}
          onTouchEnd={e=>{
            const start=touch.current;
            touch.current=null;
            if(!start || window.getSelection()?.toString()) return;
            const t=e.changedTouches[0], dx=t.clientX-start[0];
            if(Math.abs(dx)<80 || Math.abs(dx)<2*Math.abs(t.clientY-start[1])) return;
            changePane(dx<0?"ask":"document");
          }}>
          {ws.zen_mode_enabled ? (
            <div className="h-full">
              {leftTab === "document" ? (
                <Safe name="Document">
                  <PDFViewer docId={activeDocId} />
                </Safe>
              ) : (
                leftPane
              )}
            </div>
          ) : (
            <WorkspaceSplitter left={leftPane} right={rightPane} initial={58} />
          )}
        </main>
        {!ws.zen_mode_enabled && !sidebarOpen && !modals.tour && <>
          {toolsOpen && <div className="ad-tools">
            <button className="ad-shade" aria-label="Dismiss study tools" onClick={()=>setToolsOpen(false)}/>
            <section aria-label="Study tools">
              <h2>Study tools</h2>
              <button onClick={() => { setToolsOpen(false); setSummaryOpen(true); }}>Summarize documents ↗</button>
              <button onClick={() => { setSlideRequest(n => n + 1); changePane("ask"); }}>Generate slides ↗</button>
              {LEFT_TABS.slice(1).map(t=><button key={t.id} onClick={()=>changePane(t.id)}>{t.label} ↗</button>)}
            </section>
          </div>}
          <nav className="ad-dock" aria-label="Mobile workspace">
            {[
              ["Library","M4 4h4v16H4zM11 4v16M15 5l5 14"],
              ["Read","M3 5q5-2 9 1 4-3 9-1v14q-5-2-9 1-4-3-9-1zM12 6v14"],
              ["Ask","M5 4h14q2 0 2 2v9q0 2-2 2h-8l-6 4v-4q-2 0-2-2V6q0-2 2-2M7 9h10M7 13h6"],
              ["Tools","M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z"]
            ].map(([label,path],i)=><button key={label}
              aria-pressed={i===1?!asking&&leftTab==="document"&&!toolsOpen:i===2?asking&&!toolsOpen:i===3&&(toolsOpen||(!asking&&leftTab!=="document"))}
              onClick={()=>{
                if(i===0){setToolsOpen(false);setSidebarOpen(true)}
                else if(i===3)setToolsOpen(v=>!v);
                else changePane(i===2?"ask":"document");
              }}>
              <svg viewBox="0 0 24 24" width="21" height="21" stroke="currentColor" fill="none" strokeWidth="1.8" strokeLinejoin="round" strokeLinecap="round" aria-hidden="true"><path d={toolsOpen&&i===3?"M5 5l14 14M5 19L19 5":path}/></svg>
              {label}
            </button>)}
          </nav>
        </>}
      </div>

      {ws.zen_mode_enabled && (
        <ZenOverlay
          onExit={() => setZenMode(false)}
          onOpenDemo={() => open("demo")}
        />
      )}

      {/* ---- Modals ---- */}
      {modals.benchmark && (<Safe name="HardwareBenchmarkModal" overlay>
        <HardwareBenchmarkModal
          open={modals.benchmark}
          onClose={() => close("benchmark")}
        />
      </Safe>)}
      {modals.tour && (<Safe name="ProductTour" overlay>
        <ProductTour
          open={modals.tour}
          onClose={() => close("tour")}
          onOpenDemo={() => open("demo")}
        />
      </Safe>)}
      {modals.demo && (<Safe name="InteractiveDemoModal" overlay>
        <InteractiveDemoModal open={modals.demo} onClose={() => close("demo")} />
      </Safe>)}

      {modals.textCleaner && (<Safe name="TextCleanerModal" overlay>
        <TextCleanerModal
          open={modals.textCleaner}
          onClose={() => close("textCleaner")}
        />
      </Safe>)}
      {modals.share && (<Safe name="SharedWorkspaceModal" overlay>
        <SharedWorkspaceModal
          open={modals.share}
          onClose={() => close("share")}
        />
      </Safe>)}
      {modals.social && (<Safe name="SocialCardExporter" overlay>
        <SocialCardExporter
          open={modals.social}
          onClose={() => close("social")}
        />
      </Safe>)}
      {modals.embed && (<Safe name="EmbedWidgetGenerator" overlay>
        <EmbedWidgetGenerator
          open={modals.embed}
          onClose={() => close("embed")}
        />
      </Safe>)}

      {settingsOpen && (<Safe name="SettingsDrawer" overlay>
        <SettingsDrawer open={settingsOpen} onClose={() => setSettingsOpen(false)} />
      </Safe>)}
      {summaryOpen && (<Safe name="SummaryDrawer" overlay>
        <SummaryDrawer open={summaryOpen} onClose={() => setSummaryOpen(false)} />
      </Safe>)}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Provider composition.
// Ordering note (assumption): AudioProvider depends on useModelEngine(), so it
// must sit inside ModelEngineProvider. ThemeProvider depends on
// useUserProfile(), so it sits inside UserProfileProvider.
// ---------------------------------------------------------------------------
export default function App() {
  return (
    <UserProfileProvider>
      <ThemeProvider>
        <ModelEngineProvider>
          <WorkspaceProvider>
            <AudioProvider>
              <Shell />
            </AudioProvider>
          </WorkspaceProvider>
        </ModelEngineProvider>
      </ThemeProvider>
    </UserProfileProvider>
  );
}
