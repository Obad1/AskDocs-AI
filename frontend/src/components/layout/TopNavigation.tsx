import React from "react";
import { useWorkspace } from "../../context/WorkspaceContext";

interface TopNavigationProps {
  onHome?: () => void;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
}

/**
 * Slim top bar (workspace-split layout). Only brand, workspace identity and the
 * sidebar toggle live here; ingestion, theme, RAG settings and global actions
 * moved into the knowledge sidebar to cut the toolbar overload.
 */
export default function TopNavigation({
  onHome,
  sidebarOpen,
  onToggleSidebar,
}: TopNavigationProps) {
  const { ws } = useWorkspace();
  const docCount = Object.keys(ws.documents).length;

  return (
    <header className="flex shrink-0 items-center gap-3 border-b border-[var(--border)] bg-[var(--bg-elevated)] px-4 py-2 text-sm">
      <button disabled={docCount>0} onClick={onHome} aria-label={docCount ? "AskDocs" : "AskDocs home"} className="flex items-center gap-2 text-xl font-bold tracking-tight">
        <svg width="37" height="37" viewBox="0 0 40 40" aria-hidden="true">
          <rect width="40" height="40" rx="12" fill="#134f43"/>
          <path d="M9 11q7-1 11 3 4-4 11-3v17q-6-1-11 3-5-4-11-3Z" fill="#eeffcb"/>
          <path d="M20 14v17" stroke="#134f43" strokeWidth="2"/></svg>
        AskDocs
      </button>
      <span className="hidden md:inline text-sm text-[var(--fg-muted)]">/ &nbsp; My workspace</span>

      <span className="hidden text-xs text-[var(--fg-muted)] lg:inline">
        {docCount} {docCount === 1 ? "document" : "documents"} indexed locally
      </span>

      <div className="ml-auto">
        <button
          onClick={onToggleSidebar}
          aria-pressed={sidebarOpen}
          aria-label="Toggle knowledge sidebar"
          title="Browse documents and settings"
          className="btn-ghost px-3 py-1"
        >
          {sidebarOpen ? "Hide" : "Browse"} panel
        </button>
      </div>
    </header>
  );
}