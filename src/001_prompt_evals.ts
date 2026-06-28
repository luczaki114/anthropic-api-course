import Anthropic from "@anthropic-ai/sdk";
import "dotenv/config";
import { writeFileSync } from "fs";

const client = new Anthropic();
const MODEL = "claude-haiku-4-5";

// ─── Types ────────────────────────────────────────────────────────────────────

interface Task {
  task: string;
  format: string;
  solution_criteria: string;
}

interface EvalResult {
  task: string;
  prompt: string;
  response: string;
  score: number;
  reasoning: string;
}

// ─── Helpers ─────────────────────────────────────────────────────────────────

function addUserMessage(
  messages: Anthropic.MessageParam[],
  text: string
): void {
  messages.push({ role: "user", content: text });
}

function addAssistantMessage(
  messages: Anthropic.MessageParam[],
  text: string
): void {
  messages.push({ role: "assistant", content: text });
}

async function chat(
  messages: Anthropic.MessageParam[],
  system?: string,
  temperature = 1.0,
  stopSequences: string[] = []
): Promise<string> {
  const response = await client.messages.create({
    model: MODEL,
    max_tokens: 1000,
    messages,
    temperature,
    ...(system && { system }),
    ...(stopSequences.length && { stop_sequences: stopSequences }),
  });

  const block = response.content[0];
  if (block.type !== "text") throw new Error("Unexpected non-text response");
  return block.text;
}

// ─── Dataset generation ───────────────────────────────────────────────────────

async function generateTestCases(): Promise<Task[]> {
  const prompt = `
Generate a evaluation dataset for a prompt evaluation. The dataset will be used to evaluate prompts
that generate Python, JSON, or Regex specifically for AWS-related tasks. Generate an array of JSON objects,
each representing task that requires Python, JSON, or a Regex to complete.

Example output:
\`\`\`json
[
    {
        "task": "Description of task",
        "format": "python|json|regex",
        "solution_criteria": "Description of what the solution should do"
    },
    ...additional
]
\`\`\`

* Focus on tasks that can be solved by writing a single Python function, a single JSON object, or a regular expression.
* Focus on tasks that do not require writing much code

Please generate 3 objects.
`;

  const messages: Anthropic.MessageParam[] = [];
  addUserMessage(messages, prompt);
  addAssistantMessage(messages, "```code");

  const raw = await chat(messages, undefined, 1.0, ["```"]);
  return JSON.parse(raw);
}

// ─── Prompt candidates ───────────────────────────────────────────────────────

const PROMPTS: Record<string, string> = {
  minimal: "Complete the following AWS task:",

  detailed: `You are an expert AWS engineer. For each task below, provide a complete,
production-ready solution using Python, JSON, or a regular expression as appropriate.
Include only the code, no explanation.`,

  structured: `You are an AWS solutions architect. Given the task, output ONLY the
requested code (Python function, JSON object, or regex). Do not include markdown fences,
explanations, or commentary — just the raw code.`,
};

// ─── Grader ──────────────────────────────────────────────────────────────────

async function grade(testCase: Task, response: string): Promise<{ score: number; reasoning: string }> {
  const gradingPrompt = `You are evaluating an AI response to an AWS task.

<task>
${testCase.task}
</task>

<response>
${response}
</response>

<criteria>
${testCase.solution_criteria}
</criteria>

Score the response from 0–10 based on:
- Correctness: Does it solve the task?
- Completeness: Is it a full, runnable solution?
- Brevity: Is it concise without unnecessary code?

Reply with a JSON object: {"score": <number>, "reasoning": "<one sentence>"}`;

  const messages: Anthropic.MessageParam[] = [];
  addUserMessage(messages, gradingPrompt);
  addAssistantMessage(messages, "{");

  const raw = await chat(messages, undefined, 0.0);
  const parsed = JSON.parse(`{${raw.replace(/}.*$/s, "}")}`);
  return { score: parsed.score, reasoning: parsed.reasoning };
}

// ─── Eval loop ────────────────────────────────────────────────────────────────

async function runEvals(dataset: Task[]): Promise<EvalResult[]> {
  const results: EvalResult[] = [];

  for (const testCase of dataset) {
    console.log(`\nTask: ${testCase.task}`);

    for (const [promptName, systemPrompt] of Object.entries(PROMPTS)) {
      const messages: Anthropic.MessageParam[] = [];
      addUserMessage(messages, testCase.task);

      const response = await chat(messages, systemPrompt, 0.2);
      const { score, reasoning } = await grade(testCase, response);

      console.log(`  [${promptName}] score=${score}/10 — ${reasoning}`);
      results.push({ task: testCase.task, prompt: promptName, response, score, reasoning });
    }
  }

  return results;
}

// ─── Summary ─────────────────────────────────────────────────────────────────

function summarize(results: EvalResult[]): void {
  console.log("\n─── Eval summary ────────────────────────────────────────────");

  const byPrompt: Record<string, number[]> = {};
  for (const r of results) {
    byPrompt[r.prompt] ??= [];
    byPrompt[r.prompt].push(r.score);
  }

  for (const [promptName, scores] of Object.entries(byPrompt)) {
    const avg = scores.reduce((a, b) => a + b, 0) / scores.length;
    console.log(`  ${promptName}: avg ${avg.toFixed(1)}/10`);
  }

  const best = Object.entries(byPrompt).sort(
    ([, a], [, b]) =>
      b.reduce((x, y) => x + y, 0) / b.length -
      a.reduce((x, y) => x + y, 0) / a.length
  )[0][0];

  console.log(`\n  Best prompt: "${best}"`);
}

// ─── Main ─────────────────────────────────────────────────────────────────────

async function main(): Promise<void> {
  console.log("Generating eval dataset...");
  const dataset = await generateTestCases();

  writeFileSync("eval_dataset.json", JSON.stringify(dataset, null, 2));
  console.log(`Saved ${dataset.length} tasks to eval_dataset.json`);

  console.log("\nRunning evals...");
  const results = await runEvals(dataset);

  writeFileSync("eval_results.json", JSON.stringify(results, null, 2));
  console.log(`\nSaved ${results.length} results to eval_results.json`);

  summarize(results);
}

main().catch(console.error);
