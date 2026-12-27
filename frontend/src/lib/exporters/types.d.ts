// Minimal ambient module declarations for untyped / loosely-typed export libs.
// Keeps `tsc -b` green without modifying the shared foundation or package.json.

declare module "pptxgenjs" {
  interface TextProps {
    text?: string;
    options?: Record<string, unknown>;
    [key: string]: unknown;
  }
  class PptxGenJS {
    constructor(options?: Record<string, unknown>);
    defineLayout(layout: Record<string, unknown>): void;
    layout: string;
    author(name: string): void;
    title: string;
    addSlide(): Slide;
    write(options: { outputType: "blob" | "base64" | "arraybuffer" | "nodebuffer" }): Promise<Blob>;
    writeFile(options?: { fileName?: string }): Promise<string>;
  }
  interface Slide {
    background: { color: string };
    addText(text: string | TextProps | TextProps[], options?: Record<string, unknown>): void;
    addImage(options: Record<string, unknown>): void;
    addNotes(notes: string): void;
    addTable(rows: unknown[], options?: Record<string, unknown>): void;
    addShape(shape: unknown, options?: Record<string, unknown>): void;
  }
  export default PptxGenJS;
}
