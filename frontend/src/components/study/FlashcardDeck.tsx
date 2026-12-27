import { sourcePassages, studyPrompt } from "../../lib/llm/sourceStudy";
import React, { useCallback, useMemo, useState } from "react";
import { useWorkspace } from "../../context/WorkspaceContext";
import type { CHUNKID, RATING } from "../../types/schema";

// SM-2 rating mapping per spec §3.6: Again=0, Hard=3, Good=4, Easy=5.
const BUTTONS: { label: string; rating: RATING; cls: string }[] = [
  { label: "Again", rating: 0, cls: "bg-[var(--danger-soft)] text-[var(--danger-fg)]" },
  { label: "Hard", rating: 3, cls: "bg-[var(--warn-soft)] text-[var(--warn-fg)]" },
  { label: "Good", rating: 4, cls: "bg-[var(--success-soft)] text-[var(--success-fg)]" },
  { label: "Easy", rating: 5, cls: "bg-[var(--info-soft)] text-[var(--info-fg)]" },
];

function CardFace({
  front,
  back,
  onRate,
}: {
  front: string;
  back: string;
  onRate: (r: RATING) => void;
}) {
  const [flipped, setFlipped] = useState(false);
  return (
    <div className="surface-card p-4">
      <div
        role="button"
        tabIndex={0}
        aria-label={flipped ? "Show front (press Enter)" : "Show answer (press Enter)"}
        aria-pressed={flipped}
        className="min-h-[6rem] cursor-pointer text-sm"
        onClick={() => setFlipped((v) => !v)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            setFlipped((v) => !v);
          }
        }}
      >
        {flipped ? back : front}
      </div>
      <div className="mt-3 text-xs text-[var(--fg-muted)]">
        {flipped ? "press Enter or click to see front" : "press Enter or click to reveal answer"}
      </div>
      {flipped && (
        <div className="mt-3 grid grid-cols-4 gap-2">
          {BUTTONS.map((b) => (
            <button
              key={b.label}
              className={`rounded-md px-2 py-1.5 text-xs font-medium ${b.cls}`}
              onClick={() => onRate(b.rating)}
            >
              {b.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

export function FlashcardDeck() {
  const { ws, activeDocId, getDueCards, reviewFlashcard, registerStudyCards } = useWorkspace();
  const available = Object.values(ws.chunks).filter(chunk => (!activeDocId || chunk.docId === activeDocId)
    && !ws.flashcard.card_id.includes(chunk.id)
    && sourcePassages([chunk]).some(passage => studyPrompt(passage.text)));
  const generate = <button className="btn-primary px-3 py-2 text-sm" disabled={!available.length}
    onClick={() => registerStudyCards(available.slice(0, 12).map(chunk => chunk.id))}>Generate cards</button>;

  const due = useMemo(() => getDueCards(), [getDueCards, ws.flashcard]);

  const handleRate = useCallback(
    (chunkId: CHUNKID, rating: RATING) => {
      reviewFlashcard(chunkId, rating, Date.now());
    },
    [reviewFlashcard],
  );

  if (ws.flashcard.card_id.length === 0) {
    return (
      <div className="rounded-lg border border-dashed border-[var(--border)] p-6 text-center text-sm text-[var(--fg-muted)]">
        <p className="mb-3">{available.length ? "Make recall cards from the open document." : "Open a document with readable text to make study cards."}</p>
        {generate}
      </div>
    );
  }

  if (due.length === 0) {
    return (
      <div className="surface-card p-6 text-center text-sm text-[var(--fg-muted)]">
        <p className="mb-3">No cards due right now.</p>
        {available.length > 0 && generate}
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div className="text-sm font-medium">
        Due cards: {due.length}
        {available.length > 0 && <div className="mt-2">{generate}</div>}
      </div>
      {due.map((chunkId) => {
        const chunk = ws.chunks[chunkId];
        const text = chunk?.text ?? "(card content unavailable)";
        const passage = chunk && sourcePassages([chunk]).find(p => studyPrompt(p.text));
        const card = passage && studyPrompt(passage.text);
        return (
          <CardFace
            key={chunkId}
            front={card?.prompt ?? "Recall the main idea in this passage."}
            back={passage ? passage.text + (chunk?.page ? ` (Page ${chunk.page})` : "") : text}
            onRate={(r) => handleRate(chunkId, r)}
          />
        );
      })}
    </div>
  );
}
