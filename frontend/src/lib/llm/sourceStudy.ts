import type { Difficulty, QuizQuestion, QuizType, SourceChunk } from "./quiz";

export function sourcePassages(chunks: SourceChunk[]) {
  const seen = new Set<string>();
  return chunks.flatMap(({ text, ...source }) =>
    text.split(/\n+|(?<=[.!?])\s+/u).flatMap((part) => {
      const text = part.replace(/\s+/g, " ").trim();
      if (text.length < 20 || text.length > 400 || seen.has(text)) return [];
      seen.add(text);
      return [{ ...source, text }];
    }),
  );
}

export function studyPrompt(text: string, difficulty: Difficulty = "Easy") {
  const words = [...text.matchAll(/[\p{L}][\p{L}\p{N}-]{4,}/gu)];
  if (!words.length) return null;
  const position = difficulty === "Hard" ? words.length - 1 : Math.floor(words.length / 2);
  const chosen = words[position];
  return { answer: chosen[0], prompt: text.slice(0, chosen.index) + "___" + text.slice(chosen.index! + chosen[0].length) };
}

export function sourceOverview(chunks: SourceChunk[], level: number) {
  const passages = sourcePassages(chunks);
  const limit = [1, 3, 6][Math.max(0, Math.min(2, Math.round(level) - 1))];
  const count = Math.min(limit, passages.length);
  return Array.from({ length: count }, (_, index) =>
    passages[Math.floor(index * passages.length / count)],
  );
}

export function sourceQuiz(chunks: SourceChunk[], type: QuizType, difficulty: Difficulty): QuizQuestion[] {
  const items = sourcePassages(chunks).slice(0, 30).flatMap((source) => {
    const card = studyPrompt(source.text, difficulty);
    return card ? [{ ...source, ...card }] : [];
  });
  const answers = [...new Set(items.map((item) => item.answer))];
  const batch = String(Date.now());
  if (type === "Matching") {
    const pairs = items.slice(0, 4).map((item) => ({ left: item.prompt, right: item.answer }));
    if (pairs.length < 2) return [];
    return [{ id: batch, type, difficulty, prompt: "Recall the missing terms, then reveal and check your answers.", pairs, answer: pairs.map((p) => p.right) }];
  }
  return items.slice(0, 6).map((item, i) => {
    const id = `${batch}-${i}`;
    const topic = item.page ? `Page ${item.page}` : "Source recall";
    const explanation = item.text + (item.page ? ` (Page ${item.page})` : "");
    const distractors = answers.filter((answer) => answer.toLowerCase() !== item.answer.toLowerCase()).slice(0, 3);
    if (type === "TrueFalse") {
      const incorrect = i % 2 === 1 && distractors.length > 0;
      return {
        id, type, difficulty, explanation, topic,
        prompt: `Does this wording match the source? “${item.prompt.replace("___", incorrect ? distractors[0] : item.answer)}”`,
        answer: incorrect ? "False" : "True",
      };
    }
    if (type === "MCQ" && distractors.length) {
      const position = i % (distractors.length + 1);
      distractors.splice(position, 0, item.answer);
      return { id, type, difficulty, prompt: item.prompt, answer: item.answer, options: distractors, explanation, topic };
    }
    return { id, type: "FillIn", difficulty, prompt: item.prompt, answer: item.answer, explanation, topic };
  });
}
