// Explicit live opt-in: set GEMINI_GATEWAY_API_KEY (or GEMINI_GATEWAY_KEY) and run:
//   node examples/gemini-client.mjs models | count-tokens | generate | stream | all
// Zero external dependencies (Node 22+ built-in fetch). Authenticates via x-goog-api-key.

const mode = process.argv[2];
if (!["models", "count-tokens", "generate", "stream", "all"].includes(mode)) {
  throw Error(
    "Choose models | count-tokens | generate | stream | all (generate/stream make real model requests)",
  );
}

const apiKey = (
  process.env.GEMINI_GATEWAY_API_KEY ||
  process.env.GEMINI_GATEWAY_KEY ||
  ""
).trim();
if (!apiKey) throw Error("GEMINI_GATEWAY_API_KEY required");

const baseUrl = (
  process.env.GEMINI_GATEWAY_URL || "http://127.0.0.1:18989"
).replace(/\/(?:v1beta|v1)?\/?$/, "");
const model = "gemini-neon";

function authHeaders(json = false) {
  return {
    "x-goog-api-key": apiKey,
    ...(json ? { "Content-Type": "application/json" } : {}),
  };
}

async function requestJson(path, { method = "GET", body } = {}) {
  const res = await fetch(`${baseUrl}${path}`, {
    method,
    headers: authHeaders(body !== undefined),
    ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
    signal: AbortSignal.timeout(180000),
  });
  const payload = await res.json();
  if (!res.ok) {
    const status = payload?.error?.status || `HTTP_${res.status}`;
    const message = payload?.error?.message || "Gateway request failed";
    throw Error(`${status} (${res.status}): ${message}`);
  }
  return { res, payload };
}

async function listModels() {
  const { payload } = await requestJson("/v1beta/models");
  const names = (payload.models || []).map((m) => m.name);
  console.log("Models:", names.join(", "));
}

async function countTokens() {
  const { res, payload } = await requestJson(
    `/v1beta/models/${model}:countTokens`,
    {
      method: "POST",
      body: {
        contents: [{ role: "user", parts: [{ text: "Say hello briefly." }] }],
      },
    },
  );
  console.log(
    `Estimated tokens (${res.headers.get("x-gemini-usage") || "estimated"}):`,
    payload.totalTokens,
  );
}

async function generateContent() {
  const { res, payload } = await requestJson(
    `/v1/models/${model}:generateContent`,
    {
      method: "POST",
      body: {
        contents: [{ role: "user", parts: [{ text: "Say hello briefly." }] }],
        generationConfig: { thinkingConfig: { thinkingLevel: "HIGH" } },
      },
    },
  );
  const candidate = payload?.candidates?.[0];
  if (
    res.headers.get("x-gemini-incomplete") === "true" ||
    candidate?.finishReason !== "STOP"
  ) {
    throw Error(
      `Incomplete response: ${candidate?.finishReason || "unknown"}`,
    );
  }
  const text = (candidate.content?.parts || [])
    .map((p) => p.text || "")
    .join("");
  console.log(text);
}

async function streamGenerateContent() {
  const res = await fetch(
    `${baseUrl}/v1/models/${model}:streamGenerateContent?alt=sse`,
    {
      method: "POST",
      headers: authHeaders(true),
      body: JSON.stringify({
        contents: [{ role: "user", parts: [{ text: "Say hello briefly." }] }],
      }),
      signal: AbortSignal.timeout(180000),
    },
  );
  if (!res.ok) {
    const err = await res.json().catch(() => null);
    throw Error(
      `${err?.error?.status || `HTTP_${res.status}`} (${res.status}): ${err?.error?.message || "Stream failed"}`,
    );
  }
  if (!res.body) throw Error("Missing SSE response stream");

  const decoder = new TextDecoder();
  let buffer = "";
  let finishReason = null;
  let incomplete = res.headers.get("x-gemini-incomplete") === "true";

  for await (const chunk of res.body) {
    buffer += decoder.decode(chunk, { stream: true });
    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      for (const line of frame.split(/\r?\n/)) {
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (!data) continue;
        const event = JSON.parse(data);
        const candidate = event?.candidates?.[0];
        for (const part of candidate?.content?.parts || []) {
          if (part.text) process.stdout.write(part.text);
        }
        if (candidate?.finishReason) finishReason = candidate.finishReason;
        if (candidate?.finishMessage) incomplete = true;
      }
    }
  }
  process.stdout.write("\n");
  if (incomplete || finishReason !== "STOP") {
    throw Error(`Incomplete stream: ${finishReason || "missing finishReason"}`);
  }
}

if (mode === "models" || mode === "all") await listModels();
if (mode === "count-tokens" || mode === "all") await countTokens();
if (mode === "generate" || mode === "all") await generateContent();
if (mode === "stream" || mode === "all") await streamGenerateContent();

// Optional official @google/genai SDK snippet (install @google/genai in your own app):
//   import { GoogleGenAI } from "@google/genai";
//   const ai = new GoogleGenAI({
//     apiKey: process.env.GEMINI_GATEWAY_API_KEY,
//     httpOptions: { baseUrl: process.env.GEMINI_GATEWAY_URL || "http://127.0.0.1:18989" },
//   });
//   const response = await ai.models.generateContent({
//     model: "gemini-neon",
//     contents: "Say hello briefly.",
//   });
//   console.log(response.text);
