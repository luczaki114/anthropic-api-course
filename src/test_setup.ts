import Anthropic from "@anthropic-ai/sdk";
import "dotenv/config";

const client = new Anthropic();
const messages: Anthropic.MessageParam[] = [];

function addUserMessage(content: string): void {
  messages.push({ role: "user", content });
}

function addAssistantMessage(content: string): void {
  messages.push({ role: "assistant", content });
}

async function streamToStdout(
  stream: ReturnType<typeof client.messages.stream>
): Promise<string> {
  let response = "";
  for await (const event of stream) {
    if (
      event.type === "content_block_delta" &&
      event.delta.type === "text_delta"
    ) {
      process.stdout.write(event.delta.text);
      response += event.delta.text;
    }
  }
  process.stdout.write("\n");
  return response;
}

async function chat(
  message: string,
  systemPrompt?: string,
  prefill?: string,
  stopSequences?: string[]
): Promise<void> {
  addUserMessage(message);
  if (prefill) addAssistantMessage(prefill);

  const stream = client.messages.stream({
    model: "claude-haiku-4-5-20251001",
    max_tokens: 1024,
    ...(systemPrompt && { system: systemPrompt }),
    ...(stopSequences && { stop_sequences: stopSequences }),
    messages,
  });

  const response = await streamToStdout(stream);

  if (prefill) messages.pop();
  addAssistantMessage((prefill ?? "") + response);
}

async function main(): Promise<void> {
  await chat("What is 2 + 2?", "You are a helpful assistant. Be concise.");
  await chat("Now multiply that by 10.");

  console.log("\n--- prefill test ---");
  await chat(
    "Give me a JSON object with a name and age for a fictional person.",
    "You are a helpful assistant.",
    "```json",
    ["```"]
  );
}

main().catch(console.error);
