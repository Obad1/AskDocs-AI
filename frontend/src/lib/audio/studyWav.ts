import { ConsoleStdout, File as WasiFile, OpenFile, PreopenDirectory, WASI } from "@bjorn3/browser_wasi_shim";

export async function studyWav(text: string, model: ArrayBuffer): Promise<Blob> {
  const wasm = await WebAssembly.compile(model);
  const out = new WasiFile(new Uint8Array());
  const wasi = new WASI(["flite", "-voice", "kal16", "-t", text, "-o", "recap.wav"], [], [
    new OpenFile(new WasiFile(new Uint8Array())),
    ConsoleStdout.lineBuffered(() => {}),
    ConsoleStdout.lineBuffered(() => {}),
    new PreopenDirectory(".", new Map([["recap.wav", out]])),
  ]);
  const instance = await WebAssembly.instantiate(wasm, { wasi_snapshot_preview1: wasi.wasiImport });
  const code = wasi.start(instance as Parameters<WASI["start"]>[0]);
  if (code !== 0 || out.data.length <= 44) throw new Error("The voice returned no audio.");
  return new Blob([new Uint8Array(out.data)], { type: "audio/wav" });
}
