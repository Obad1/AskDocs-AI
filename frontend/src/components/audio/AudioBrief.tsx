import React, { useEffect, useRef, useState } from "react";
import { useWorkspace } from "../../context/WorkspaceContext";
import { chunkText } from "../../lib/parsing/chunker";
import fliteUrl from "@echogarden/flite-wasi/flite.wasm?url";
import { sourceOverview } from "../../lib/llm/sourceStudy";

export default function AudioBrief() {
  const { ws, activeDocId } = useWorkspace();
  const [url, setUrl] = useState("");
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState("");
  const [error, setError] = useState("");
  const download = useRef<AbortController | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const docText = (activeDocId && ws.documents[activeDocId]) || Object.values(ws.documents)[0] || "";
  const script = sourceOverview(chunkText(docText), 2)
    .map((passage, index) => `Point ${index + 1}.${passage.page ? ` From page ${passage.page}.` : ""} ${passage.text}`)
    .join("\n\n");

  useEffect(() => () => {
    if (url) URL.revokeObjectURL(url);
  }, [url]);

  useEffect(() => () => {
    download.current?.abort();
    if (timer.current) clearTimeout(timer.current);
  }, []);

  useEffect(() => {
    download.current?.abort();
    if (timer.current) clearTimeout(timer.current);
    setUrl("");
    setBusy(false);
    setError("");
  }, [docText]);

  async function convert() {
    if (!script || busy) return;
    setBusy(true);
    setUrl("");
    setError("");
    setProgress("Downloading the local voice…");
    const controller = new AbortController();
    download.current = controller;
    function finish(error = "") {
        if (timer.current) clearTimeout(timer.current);
      setBusy(false);
      setError(error);
    }
    timer.current = setTimeout(() => {
      controller.abort();
      finish("The voice download or conversion timed out. Please try again.");
    }, 120_000);
    try {
      const response = await fetch(fliteUrl, { signal: controller.signal });
      if (!response.ok) throw new Error("Voice download failed");
      const model = await response.arrayBuffer();
      if (controller.signal.aborted) return;
      setProgress("Creating audio on this device…");
      const { studyWav } = await import("../../lib/audio/studyWav");
      if (controller.signal.aborted) return;
      const wav = await studyWav(script, model);
      if (controller.signal.aborted) return;
      setUrl(URL.createObjectURL(wav));
      finish();
    } catch {
      if (!controller.signal.aborted) finish("Audio conversion could not start in this browser.");
    }
  }

  return (
    <section className="surface-card m-3 space-y-3 p-4" aria-labelledby="audio-brief-title">
      <h2 id="audio-brief-title" className="text-lg font-semibold">Convert to audio</h2>
      <p className="text-sm">Create a short study recap from the open document, then play or download the WAV file. The first run downloads a 21 MB synthetic voice. Your text is processed in this browser.</p>
      {script ? <details><summary className="cursor-pointer text-sm">Preview the narration</summary>
        <p className="mt-2 whitespace-pre-wrap text-sm">{script}</p>
      </details> : <p className="text-sm">Open a document with readable text first.</p>}
      <button className="btn-primary px-3 py-2 text-sm" disabled={!script || busy} onClick={convert}>{busy ? "Converting…" : "Create audio file"}</button>
      {busy && <p role="status" className="text-sm">{progress}</p>}
      {error && <p role="alert" className="text-sm text-[var(--danger-fg)]">{error}</p>}
      {url && <div className="space-y-2"><audio aria-label="Study recap" className="w-full" controls src={url} />
        <a className="btn-ghost inline-block px-3 py-2 text-sm" href={url} download="askdocs-study-recap.wav">Download WAV</a>
      </div>}
    </section>
  );
}
