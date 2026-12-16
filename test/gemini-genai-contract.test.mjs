/** End-to-end offline HTTP / SSE / JSON-array contract suite for the Gemini GenAI protocol.
 * Exercises the real gateway app (`createGateway`) with synthetic local mock transports only.
 */
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { createGateway } from "../src/gateway/app.mjs";
import { StateStore } from "../src/gateway/state.mjs";
import { Accounts } from "../src/gateway/accounts.mjs";
import {
  lengthDelimited as m,
  varintField as v,
} from "../native-wire/protobuf.mjs";
import { jsCrc32 } from "../src/image-input.mjs";
import { TOKENS_PER_IMAGE } from "../src/openai-usage.mjs";
import { fixture, toolBlock } from "./gateway-fixture.mjs";

// ---------------------------------------------------------------------------
// Synthetic Binary & Protobuf Frame Builders (100% offline)
// ---------------------------------------------------------------------------

function makeValidPng() {
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const chunk = (type, data) => {
    const typeBuf = Buffer.from(type, "latin1");
    const lenBuf = Buffer.alloc(4);
    lenBuf.writeUInt32BE(data.length, 0);
    const crcBuf = Buffer.alloc(4);
    crcBuf.writeUInt32BE(jsCrc32(Buffer.concat([typeBuf, data])), 0);
    return Buffer.concat([lenBuf, typeBuf, data, crcBuf]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(1, 0);
  ihdr.writeUInt32BE(1, 4);
  ihdr[8] = 8;
  ihdr[9] = 2;
  const idat = Buffer.from([0x78, 0x9c, 0x63, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01]);
  return Buffer.concat([
    sig,
    chunk("IHDR", ihdr),
    chunk("IDAT", idat),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

const VALID_PNG = makeValidPng();
const PNG_B64 = VALID_PNG.toString("base64");
const PDF_B64 = Buffer.from("%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n", "latin1").toString("base64");
const SAMPLE_GG_DL_URL =
  "https://lh3.googleusercontent.com/gg-dl/AHlF8Zd67UPyNJ2cZ3oxuGpSvcXEoJqncSx0qgU0EyrCoCl_PjMmaWHt";

const strField = (n, value) => m(n, Buffer.from(value, "utf8"));

function makeTextFrame({
  text = "Synthetic answer",
  complete = true,
  mode = 3,
  thinking = 2,
  attribution = undefined,
  id = "rc_synthetic_1",
  toolStatuses = [],
  citations = [],
  webSources = [],
} = {}) {
  const attrText =
    attribution !== undefined
      ? attribution
      : mode === 3
        ? "Used 4 Neon High model"
        : mode === 1
          ? "Used 4 Hydrogen High model"
          : mode === 8
            ? "Used 4 Carbon High model"
            : null;
  const modelParts = [
    ...(id === null ? [] : [strField(1, id)]),
    ...(text === null ? [] : [m(2, strField(1, text))]),
    ...citations,
    ...webSources,
  ];
  return {
    type: "frame",
    bytes: m(
      1003,
      m(
        1,
        Buffer.concat([
          m(1, Buffer.concat(modelParts)),
          ...toolStatuses,
          ...(attrText ? [strField(30, attrText)] : []),
          v(9, Number(complete)),
          v(11, 0),
          v(31, 0),
          v(41, mode),
          ...(thinking === null ? [] : [v(42, thinking)]),
        ]),
      ),
    ),
  };
}

function makeToolStatus(toolName, stateEnum = 4) {
  return m(8, m(2, Buffer.concat([strField(1, toolName), v(3, stateEnum)])));
}

function makeCitationProto({ startIndex, endIndex, url, title }) {
  return m(
    6,
    Buffer.concat([
      ...(startIndex !== undefined ? [v(1, startIndex)] : []),
      ...(endIndex !== undefined ? [v(2, endIndex)] : []),
      ...(url !== undefined ? [strField(3, url)] : []),
      ...(title !== undefined ? [strField(5, title)] : []),
    ]),
  );
}

function makeWebSourceProto({ url, title, forceAccount = false }) {
  return m(
    14,
    Buffer.concat([
      ...(title !== undefined ? [strField(5, title)] : []),
      m(
        8,
        Buffer.concat([
          strField(1, url),
          ...(forceAccount ? [v(2, 1)] : []),
        ]),
      ),
    ]),
  );
}

function makeImageGenFrame({ text = "", url = SAMPLE_GG_DL_URL } = {}) {
  const dims = Buffer.concat([v(1, 512), v(2, 512), v(3, VALID_PNG.length)]);
  const asset = Buffer.concat([
    strField(4, url),
    strField(12, "image/png"),
    m(16, dims),
  ]);
  const content31 = Buffer.concat([
    m(1, m(4, asset)),
    m(4, strField(19, "imagen_default.ultra")),
    strField(9, "im_gemini_e2e_1"),
  ]);
  const genImg = Buffer.concat([
    strField(1, url),
    m(3, m(1, content31)),
    m(8, strField(12, "image/png")),
    strField(10, "im_gemini_e2e_1"),
  ]);
  const modelResp = Buffer.concat([
    strField(1, "rc_img_e2e"),
    m(2, strField(1, text)),
    m(5, m(1, m(21, m(1, genImg)))),
  ]);
  return {
    type: "frame",
    bytes: m(
      1003,
      m(
        1,
        Buffer.concat([
          m(1, modelResp),
          v(9, 1),
          strField(30, "Used Nano Banana 3 model"),
          strField(52, "Nano Banana 3"),
        ]),
      ),
    ),
  };
}

const END_OK = { type: "end", httpStatus: 200, grpcStatus: 0 };

function parseSseFrames(raw) {
  const events = [];
  for (const block of raw.split("\n\n")) {
    const lines = block.split("\n").filter((l) => l.length > 0);
    if (!lines.length) continue;
    for (const line of lines) {
      if (line.startsWith("data: ")) {
        const payload = line.slice(6);
        assert.notEqual(payload.trim(), "[DONE]", "Gemini SSE must never emit OpenAI [DONE] sentinel");
        events.push(JSON.parse(payload));
      }
    }
  }
  return events;
}

function assertLowerCamelKeysOnly(obj, pathPrefix = "") {
  const forbiddenSnakeKeys = new Set([
    "finish_reason",
    "finish_message",
    "usage_metadata",
    "prompt_token_count",
    "candidates_token_count",
    "total_token_count",
    "cached_content_token_count",
    "model_version",
    "response_id",
    "function_call",
    "function_response",
    "inline_data",
    "mime_type",
    "grounding_metadata",
    "grounding_chunks",
    "grounding_supports",
    "grounding_chunk_indices",
    "part_index",
    "start_index",
    "end_index",
    "next_page_token",
    "supported_generation_methods",
    "input_token_limit",
    "output_token_limit",
    "total_tokens",
    "prompt_tokens_details",
  ]);
  if (!obj || typeof obj !== "object") return;
  if (Array.isArray(obj)) {
    obj.forEach((item, idx) => assertLowerCamelKeysOnly(item, `${pathPrefix}[${idx}]`));
    return;
  }
  for (const [key, value] of Object.entries(obj)) {
    assert.equal(
      forbiddenSnakeKeys.has(key),
      false,
      `Found forbidden snake_case wire key "${pathPrefix ? `${pathPrefix}.` : ""}${key}"`,
    );
    assertLowerCamelKeysOnly(value, pathPrefix ? `${pathPrefix}.${key}` : key);
  }
}

async function createCustomGateway(
  t,
  {
    openTurn,
    uploadImages,
    downloadImages,
    downloadGeneratedImage,
    accountCount = 1,
    allowFailover = false,
    allowEmptyResponseFailover = false,
    allowAutomaticRecovery = false,
    keepaliveHeadersDelayMs = 45000,
    settingsPatch = null,
  } = {},
) {
  const directory = fs.mkdtempSync(
    path.join(
      process.env.PI_SCRATCH_DIR || fs.realpathSync(os.tmpdir()),
      "gemini-genai-e2e-",
    ),
  );
  const password = "synthetic-gemini-e2e-password";
  const store = new StateStore({ directory, adminPassword: password });
  store.data.profile = {
    context: 2,
    enableFst: true,
    clientId: "synthetic-client",
    clientSecret: "synthetic-secret",
    scopes: ["https://www.googleapis.com/auth/assistant"],
  };
  for (let i = 0; i < accountCount; i++) {
    store.data.accounts.push({
      id: `acc-${i}`,
      label: `Account ${i}`,
      enabled: true,
      status: "ready",
      refreshToken: `synthetic-refresh-${i}`,
      createdAt: Date.now(),
    });
  }
  if (settingsPatch) {
    Object.assign(store.data.settings, settingsPatch);
  }
  store.save();

  const seen = [];
  const uploadedBatches = [];
  const downloadedBatches = [];
  const accounts = new Accounts(store, {
    identify: async () => ({ email: "synthetic@example.invalid", subject: "sub" }),
    refresh: async () => ({ accessToken: "synthetic-access", expiresInSeconds: 3600 }),
    quotaFetch: async () => ({ payload: Buffer.alloc(0), observedAt: new Date().toISOString() }),
  });

  const app = createGateway({
    store,
    accounts,
    allowFailover,
    allowEmptyResponseFailover,
    allowAutomaticRecovery,
    keepaliveHeadersDelayMs,
    uploadImages:
      uploadImages ??
      (async (_token, images) => {
        uploadedBatches.push(images);
        return images.map((img, idx) => ({ mimeType: img.mimeType, blobId: `blob_${idx}` }));
      }),
    downloadImages:
      downloadImages ??
      (async (images) => {
        downloadedBatches.push(images);
        return images.map((img) =>
          img.url ? { data: VALID_PNG, mimeType: "image/png", width: 1, height: 1 } : img,
        );
      }),
    downloadGeneratedImage:
      downloadGeneratedImage ??
      (async () => ({ data: VALID_PNG, mimeType: "image/png", width: 1, height: 1 })),
    openTurn: (token, options) => {
      seen.push(options);
      return openTurn(token, options, seen.length - 1);
    },
  });

  const base = await app.listen({ host: "127.0.0.1", port: 0 });
  const key = store.createKey("Gemini E2E Key");
  const key2 = store.createKey("Gemini E2E Key 2");

  const loginRes = await fetch(base + "/admin/api/login", {
    method: "POST",
    headers: { "Content-Type": "application/json", Origin: base },
    body: JSON.stringify({ password }),
  });
  const cookie = loginRes.headers.get("set-cookie")?.split(";")[0];
  const login = await loginRes.json();

  t.after(async () => {
    await app.close();
    fs.rmSync(directory, { recursive: true, force: true });
  });

  const req = (pathname, { method = "GET", body, headers = {} } = {}) =>
    fetch(base + pathname, {
      method,
      headers: {
        ...(body !== undefined ? { "Content-Type": "application/json" } : {}),
        ...headers,
      },
      ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
    });

  const gemini = (pathname, { method = "POST", body, headers = {}, auth = "x-goog-api-key" } = {}) => {
    const authHeaders =
      auth === "x-goog-api-key"
        ? { "x-goog-api-key": key.key }
        : auth === "bearer"
          ? { Authorization: `Bearer ${key.key}` }
          : {};
    const finalPath =
      auth === "query"
        ? `${pathname}${pathname.includes("?") ? "&" : "?"}key=${encodeURIComponent(key.key)}`
        : pathname;
    return req(finalPath, { method, body, headers: { ...authHeaders, ...headers } });
  };

  const admin = (subpath, { method = "GET", body, headers = {} } = {}) =>
    req("/admin/api/" + subpath, {
      method,
      body,
      headers: {
        Cookie: cookie,
        Origin: base,
        "X-CSRF-Token": login.csrf,
        ...headers,
      },
    });

  return {
    app,
    store,
    base,
    key,
    key2,
    cookie,
    csrf: login.csrf,
    seen,
    uploadedBatches,
    downloadedBatches,
    req,
    gemini,
    admin,
  };
}

// ---------------------------------------------------------------------------
// 1. Models Listing, Pagination, Get Model, 404/405 & OpenAI Coexistence
// ---------------------------------------------------------------------------

test("models listing, pagination, getModel, 404/405, and strict OpenAI GET /v1/models coexistence", async (t) => {
  const f = await fixture({ turns: ["Hello from Gemini"] });
  t.after(f.close);

  // OpenAI GET /v1/models stays strictly OpenAI-shaped (requires Bearer, not x-goog-api-key)
  const openaiWrongAuth = await f.request("/v1/models", {
    headers: { "x-goog-api-key": f.key.key },
  });
  assert.equal(openaiWrongAuth.status, 401);
  const openaiModelsRes = await f.api("/v1/models");
  assert.equal(openaiModelsRes.status, 200);
  const openaiModels = await openaiModelsRes.json();
  assert.equal(openaiModels.object, "list");
  assert.deepEqual(
    openaiModels.data.map((m) => m.id),
    ["gemini-neon", "gemini-carbon", "gemini-hydrogen", "gemini-flash-lite"],
  );

  // Gemini GET /v1beta/models lists all honest models (chat + Nano Banana)
  const listRes = await f.request("/v1beta/models", {
    headers: { "x-goog-api-key": f.key.key },
  });
  assert.equal(listRes.status, 200);
  const listed = await listRes.json();
  assertLowerCamelKeysOnly(listed);
  assert.deepEqual(
    listed.models.map((item) => item.name),
    [
      "models/gemini-neon",
      "models/gemini-carbon",
      "models/gemini-hydrogen",
      "models/gemini-flash-lite",
      "models/nano-banana",
      "models/nano-banana-3",
    ],
  );
  assert.equal(listed.nextPageToken, undefined);

  // Pagination through /v1beta/models?pageSize=2
  const collected = [];
  let pageToken = null;
  for (let page = 0; page < 5; page++) {
    const query = pageToken ? `?pageSize=2&pageToken=${encodeURIComponent(pageToken)}` : "?pageSize=2";
    const res = await f.request(`/v1beta/models${query}`, {
      headers: { "x-goog-api-key": f.key.key },
    });
    assert.equal(res.status, 200);
    const body = await res.json();
    collected.push(...body.models.map((item) => item.name));
    pageToken = body.nextPageToken ?? null;
    if (!pageToken) break;
  }
  assert.deepEqual(
    collected,
    listed.models.map((item) => item.name),
  );

  // GET /v1beta/models/{model} & GET /v1/models/{model} (including gemini-argon alias)
  for (const [pathname, expectedName] of [
    ["/v1beta/models/gemini-neon", "models/gemini-neon"],
    ["/v1beta/models/gemini-argon", "models/gemini-neon"],
    ["/v1/models/gemini-neon", "models/gemini-neon"],
    ["/v1/models/nano-banana", "models/nano-banana"],
  ]) {
    const res = await f.request(pathname, { headers: { "x-goog-api-key": f.key.key } });
    assert.equal(res.status, 200, pathname);
    const model = await res.json();
    assertLowerCamelKeysOnly(model);
    assert.equal(model.name, expectedName);
  }

  // Unknown / fake SKU models -> 404 NOT_FOUND in Google REST error envelope
  for (const [method, pathname, body] of [
    ["GET", "/v1beta/models/gemini-2.5-pro", undefined],
    ["GET", "/v1/models/gemini-2.5-pro", undefined],
    [
      "POST",
      "/v1beta/models/gemini-2.5-pro:generateContent",
      { contents: [{ role: "user", parts: [{ text: "Hi" }] }] },
    ],
  ]) {
    const res = await f.request(pathname, {
      method,
      body,
      headers: { "x-goog-api-key": f.key.key },
    });
    assert.equal(res.status, 404, pathname);
    const payload = await res.json();
    assert.equal(payload.error.code, 404);
    assert.equal(payload.error.status, "NOT_FOUND");
    assert.equal(payload.error.details[0].reason, "MODEL_NOT_FOUND");
  }

  // Unsupported Gemini endpoints (404) & wrong HTTP method (405 + Allow)
  const unsupportedRes = await f.request("/v1beta/models/gemini-neon:predict", {
    method: "POST",
    body: {},
    headers: { "x-goog-api-key": f.key.key },
  });
  assert.equal(unsupportedRes.status, 404);
  const unsupportedErr = await unsupportedRes.json();
  assert.equal(unsupportedErr.error.status, "NOT_FOUND");

  // Files API /upload/v1beta/files and /upload/v1/files return Google REST 404 NOT_FOUND (including non-admin Host)
  for (const uploadPath of ["/upload/v1beta/files", "/upload/v1/files"]) {
    const uploadRes = await f.request(uploadPath, {
      method: "POST",
      body: {},
      headers: {
        Host: "gateway.example.internal:18989",
        "x-goog-api-key": f.key.key,
      },
    });
    assert.equal(uploadRes.status, 404, uploadPath);
    const uploadErr = await uploadRes.json();
    assert.equal(uploadErr.error.code, 404);
    assert.equal(uploadErr.error.status, "NOT_FOUND");
    assert.equal(uploadErr.error.details[0].reason, "ENDPOINT_NOT_FOUND");
  }

  const wrongMethodRes = await f.request("/v1beta/models", {
    method: "POST",
    body: {},
    headers: { "x-goog-api-key": f.key.key },
  });
  assert.equal(wrongMethodRes.status, 405);
  assert.equal(wrongMethodRes.headers.get("allow"), "GET");
  const wrongMethodErr = await wrongMethodRes.json();
  assert.equal(wrongMethodErr.error.code, 405);
  assert.equal(wrongMethodErr.error.status, "INVALID_ARGUMENT");
  assert.equal(wrongMethodErr.error.details[0].reason, "METHOD_NOT_ALLOWED");
  assert.equal(f.seen.length, 0);
});

// ---------------------------------------------------------------------------
// 2. Dual /v1beta and /v1 Routes + Auth Matrix + ?key= Scrubbing in Overview
// ---------------------------------------------------------------------------

test("dual /v1beta and /v1 routes, auth carriers/conflicts/cookie rejection, and zero ?key= leakage in overview", async (t) => {
  const f = await createCustomGateway(t, {
    openTurn: (_token, options) => ({
      cancel() {},
      events: (async function* () {
        yield makeTextFrame({
          text: "Answer for " + options.modeCategory,
          mode: options.modeCategory,
          thinking: options.thinkingLevel,
        });
        yield END_OK;
      })(),
    }),
  });

  const userReq = { contents: [{ role: "user", parts: [{ text: "Hello" }] }] };

  // Auth carriers: x-goog-api-key, Bearer, ?key= on both /v1beta and /v1 (including %3A)
  for (const [pathname, auth] of [
    ["/v1beta/models/gemini-neon:generateContent", "x-goog-api-key"],
    ["/v1/models/gemini-neon:generateContent", "bearer"],
    ["/v1beta/models/gemini-argon:generateContent", "query"],
    ["/v1/models/gemini-neon%3AgenerateContent", "query"],
  ]) {
    const res = await f.gemini(pathname, { body: userReq, auth });
    assert.equal(res.status, 200, `${pathname} (${auth})`);
    const payload = await res.json();
    assertLowerCamelKeysOnly(payload);
    assert.equal(payload.modelVersion, "gemini-neon");
    assert.equal(payload.candidates[0].finishReason, "STOP");
    assert.equal(payload.candidates[0].content.parts[0].text, "Answer for 3");
    assert.equal(res.headers.get("x-gemini-usage"), "estimated");
  }

  // Also run a streaming request with ?key=
  const streamRes = await f.gemini("/v1/models/gemini-neon:streamGenerateContent?alt=sse", {
    body: userReq,
    auth: "query",
  });
  assert.equal(streamRes.status, 200);
  const sseChunks = parseSseFrames(await streamRes.text());
  assert.ok(sseChunks.length >= 1);
  assert.equal(sseChunks.at(-1).candidates[0].finishReason, "STOP");

  // Duplicate ?key= -> 400 INVALID_ARGUMENT (DUPLICATE_API_KEY), secret never echoed
  const dupRes = await f.req(
    `/v1beta/models?key=${encodeURIComponent(f.key.key)}&key=${encodeURIComponent(f.key.key)}`,
  );
  assert.equal(dupRes.status, 400);
  const dupText = await dupRes.text();
  assert.equal(dupText.includes(f.key.key), false);
  const dupErr = JSON.parse(dupText);
  assert.equal(dupErr.error.status, "INVALID_ARGUMENT");
  assert.equal(dupErr.error.details[0].reason, "DUPLICATE_API_KEY");

  // Conflicting keys -> 401 UNAUTHENTICATED (CONFLICTING_API_KEY), neither key leaked
  const conflictRes = await f.req(
    `/v1beta/models/gemini-neon:generateContent?key=${encodeURIComponent(f.key2.key)}`,
    {
      method: "POST",
      body: userReq,
      headers: { "x-goog-api-key": f.key.key },
    },
  );
  assert.equal(conflictRes.status, 401);
  const conflictText = await conflictRes.text();
  assert.equal(conflictText.includes(f.key.key), false);
  assert.equal(conflictText.includes(f.key2.key), false);
  const conflictErr = JSON.parse(conflictText);
  assert.equal(conflictErr.error.status, "UNAUTHENTICATED");
  assert.equal(conflictErr.error.details[0].reason, "CONFLICTING_API_KEY");

  // Invalid key -> 401 UNAUTHENTICATED
  const invalidRes = await f.req("/v1beta/models", {
    headers: { "x-goog-api-key": "gsk_invalid_secret_key" },
  });
  assert.equal(invalidRes.status, 401);
  const invalidErr = await invalidRes.json();
  assert.equal(invalidErr.error.status, "UNAUTHENTICATED");
  assert.equal(invalidErr.error.details[0].reason, "INVALID_API_KEY");

  // Admin cookie CANNOT substitute for Gemini API key -> 401 UNAUTHENTICATED
  const cookieOnlyRes = await f.req("/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    body: userReq,
    headers: { Cookie: f.cookie },
  });
  assert.equal(cookieOnlyRes.status, 401);
  assert.equal((await cookieOnlyRes.json()).error.status, "UNAUTHENTICATED");

  // Verify /admin/api/overview requests[] has ONLY templated paths and ZERO secret ?key=
  const overview = await f.admin("overview").then((r) => r.json());
  const overviewRaw = JSON.stringify(overview);
  assert.equal(overviewRaw.includes(f.key.key), false, "API key leaked into /admin/api/overview");
  assert.equal(overviewRaw.includes(f.key2.key), false, "API key 2 leaked into /admin/api/overview");
  assert.equal(overviewRaw.includes("?key="), false, "raw ?key= query leaked into /admin/api/overview");
  const recordedPaths = new Set(overview.requests.map((r) => r.path));
  assert.deepEqual(
    recordedPaths,
    new Set([
      "/v1beta/models/:generateContent",
      "/v1/models/:generateContent",
      "/v1/models/:streamGenerateContent",
    ]),
  );
  const diagnosticsRaw = JSON.stringify(await f.admin("diagnostics").then((r) => r.json()));
  assert.equal(diagnosticsRaw.includes(f.key.key), false);
  assert.equal(diagnosticsRaw.includes("?key="), false);
});

// ---------------------------------------------------------------------------
// 3. camelCase + snake_case Inputs, Duplicate Conflict, and lowerCamelCase Output
// ---------------------------------------------------------------------------

test("camelCase and snake_case inputs are accepted equivalently, duplicates fail 400, and outputs are strictly lowerCamelCase", async (t) => {
  const f = await fixture({ turns: ["Camel reply", "Snake reply"] });
  t.after(f.close);

  const camelRes = await f.request("/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    headers: { "x-goog-api-key": f.key.key },
    body: {
      systemInstruction: { parts: [{ text: "Be concise." }] },
      contents: [{ role: "user", parts: [{ text: "Ping" }] }],
      generationConfig: {
        maxOutputTokens: 256,
        temperature: 0.4,
        thinkingConfig: { thinkingLevel: "LOW", includeThoughts: true },
      },
    },
  });
  assert.equal(camelRes.status, 200);
  const camelJson = await camelRes.json();
  assertLowerCamelKeysOnly(camelJson);
  assert.equal(camelJson.candidates[0].content.parts[0].text, "Camel reply");

  const snakeRes = await f.request("/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    headers: { "x-goog-api-key": f.key.key },
    body: {
      system_instruction: { parts: [{ text: "Be concise." }] },
      contents: [{ role: "user", parts: [{ text: "Ping" }] }],
      generation_config: {
        max_output_tokens: 256,
        temperature: 0.4,
        thinking_config: { thinking_level: "LOW", include_thoughts: true },
      },
    },
  });
  assert.equal(snakeRes.status, 200);
  const snakeJson = await snakeRes.json();
  assertLowerCamelKeysOnly(snakeJson);
  assert.equal(snakeJson.candidates[0].content.parts[0].text, "Snake reply");

  // Both requests produced identical canonical upstream prompts and thinkingLevel=1
  assert.equal(f.seen.length, 2);
  assert.equal(f.seen[0].thinkingLevel, 1);
  assert.equal(f.seen[1].thinkingLevel, 1);
  assert.equal(f.seen[0].messages[0].content, f.seen[1].messages[0].content);

  // Duplicate camel+snake on same object -> 400 INVALID_ARGUMENT
  const dupRes = await f.request("/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    headers: { "x-goog-api-key": f.key.key },
    body: {
      systemInstruction: { parts: [{ text: "A" }] },
      system_instruction: { parts: [{ text: "B" }] },
      contents: [{ role: "user", parts: [{ text: "Ping" }] }],
    },
  });
  assert.equal(dupRes.status, 400);
  const dupErr = await dupRes.json();
  assert.equal(dupErr.error.status, "INVALID_ARGUMENT");
  assert.equal(dupErr.error.details[0].reason, "INVALID_REQUEST");
});

// ---------------------------------------------------------------------------
// 4. Multimodal inlineData (PNG + PDF) & fileData Dual Gates (Remote Image / YouTube)
// ---------------------------------------------------------------------------

test("multimodal inlineData (PNG + PDF) uploads cleanly and fileData enforces allowRemoteImages, nativeYoutubeEnabled, and URI restrictions", async (t) => {
  const f = await createCustomGateway(t, {
    openTurn: (_token, options) => ({
      cancel() {},
      events: (async function* () {
        if (options.allowNativeTools) {
          yield makeTextFrame({
            text: "YouTube video summary",
            toolStatuses: [makeToolStatus("youtube_tool", 4)],
          });
        } else {
          yield makeTextFrame({ text: `Saw ${options.images?.length ?? 0} attachments` });
        }
        yield END_OK;
      })(),
    }),
  });

  // 1. inlineData PNG + PDF succeed and upload both blobs
  const inlineRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: {
      contents: [
        {
          role: "user",
          parts: [
            { text: "Inspect image and PDF" },
            { inlineData: { mimeType: "image/png", data: PNG_B64 } },
            { inlineData: { mimeType: "application/pdf", data: PDF_B64, displayName: "spec.pdf" } },
          ],
        },
      ],
    },
  });
  assert.equal(inlineRes.status, 200);
  const inlineJson = await inlineRes.json();
  assert.equal(inlineJson.candidates[0].content.parts[0].text, "Saw 2 attachments");
  assert.equal(f.uploadedBatches.length, 1);
  assert.deepEqual(
    f.uploadedBatches[0].map((a) => a.mimeType),
    ["image/png", "application/pdf"],
  );

  // 2. Remote HTTP image fileData blocked (403 PERMISSION_DENIED) when allowRemoteImages is false
  const remoteImageBody = {
    contents: [
      {
        role: "user",
        parts: [
          { text: "Describe remote image" },
          { fileData: { mimeType: "image/png", fileUri: "https://example.org/cat.png" } },
        ],
      },
    ],
  };
  const blockedImgRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: remoteImageBody,
  });
  assert.equal(blockedImgRes.status, 403);
  const blockedImgErr = await blockedImgRes.json();
  assert.equal(blockedImgErr.error.status, "PERMISSION_DENIED");
  assert.equal(blockedImgErr.error.details[0].reason, "REMOTE_IMAGES_DISABLED");
  assert.equal(f.seen.length, 1);

  // Also blocked on Nano Banana IMAGE modality when allowRemoteImages is false
  const blockedNanoRes = await f.gemini("/v1beta/models/nano-banana:generateContent", {
    body: {
      contents: [
        {
          role: "user",
          parts: [
            { text: "Edit this image" },
            { fileData: { mimeType: "image/png", fileUri: "https://example.org/cat.png" } },
          ],
        },
      ],
    },
  });
  assert.equal(blockedNanoRes.status, 403);
  assert.equal((await blockedNanoRes.json()).error.details[0].reason, "REMOTE_IMAGES_DISABLED");

  // 3. YouTube fileData blocked (403 PERMISSION_DENIED) when nativeYoutubeEnabled is false
  const ytBody = {
    contents: [
      {
        role: "user",
        parts: [
          { text: "Summarize video" },
          {
            fileData: {
              mimeType: "video/mp4",
              fileUri: "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            },
          },
        ],
      },
    ],
  };
  const blockedYtRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: ytBody,
  });
  assert.equal(blockedYtRes.status, 403);
  const blockedYtErr = await blockedYtRes.json();
  assert.equal(blockedYtErr.error.status, "PERMISSION_DENIED");
  assert.equal(blockedYtErr.error.details[0].reason, "NATIVE_YOUTUBE_DISABLED");

  // YouTube fileData on disallowed model/thinkingLevel while disabled STILL fails fast 403 NATIVE_YOUTUBE_DISABLED (parity with /v1/chat/completions)
  for (const [modelPath, extraConfig] of [
    ["/v1beta/models/gemini-carbon:generateContent", {}],
    ["/v1beta/models/gemini-neon:generateContent", { generationConfig: { thinkingConfig: { thinkingLevel: "LOW" } } }],
  ]) {
    const blockedDisallowedModeRes = await f.gemini(modelPath, {
      body: { ...ytBody, ...extraConfig },
    });
    assert.equal(blockedDisallowedModeRes.status, 403, modelPath);
    const err = await blockedDisallowedModeRes.json();
    assert.equal(err.error.status, "PERMISSION_DENIED");
    assert.equal(err.error.details[0].reason, "NATIVE_YOUTUBE_DISABLED");
  }

  // 4. Enable allowRemoteImages and nativeYoutubeEnabled via Admin API
  const patchRes = await f.admin("settings", {
    method: "PATCH",
    body: { allowRemoteImages: true, nativeYoutubeEnabled: true },
  });
  assert.equal(patchRes.status, 200);

  // Remote image now downloads, uploads, and succeeds
  const allowedImgRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: remoteImageBody,
  });
  assert.equal(allowedImgRes.status, 200);
  assert.equal((await allowedImgRes.json()).candidates[0].content.parts[0].text, "Saw 1 attachments");
  assert.equal(f.downloadedBatches.length, 1);

  // YouTube fileData now routes to native_youtube and succeeds
  const allowedYtRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: ytBody,
  });
  assert.equal(allowedYtRes.status, 200);
  assert.equal((await allowedYtRes.json()).candidates[0].content.parts[0].text, "YouTube video summary");

  // YouTube part with videoMetadata -> accepted cleanly and videoMetadata recorded in X-Gemini-Ignored-Parameters
  const videoMetaRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: {
      contents: [
        {
          role: "user",
          parts: [
            { text: "Summarize clip" },
            {
              fileData: {
                mimeType: "video/mp4",
                fileUri: "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                displayName: "demo.mp4",
              },
              videoMetadata: { startOffset: "10s", endOffset: "20s" },
            },
          ],
        },
      ],
    },
  });
  assert.equal(videoMetaRes.status, 200);
  assert.ok((videoMetaRes.headers.get("x-gemini-ignored-parameters") || "").includes("videoMetadata"));

  // gs:// and Google Files API URIs (v1, v1beta, v1alpha, upload) rejected 400 UNSUPPORTED_FILE_URI
  for (const badUri of [
    "gs://my-bucket/sample.png",
    "https://generativelanguage.googleapis.com/v1beta/files/abc123",
    "https://generativelanguage.googleapis.com/v1alpha/files/abc123",
    "https://generativelanguage.googleapis.com/upload/v1beta/files/abc123",
    "https://generativelanguage.googleapis.com/upload/v1/files",
  ]) {
    const res = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
      body: {
        contents: [
          { role: "user", parts: [{ fileData: { mimeType: "image/png", fileUri: badUri } }] },
        ],
      },
    });
    assert.equal(res.status, 400, badUri);
    assert.equal((await res.json()).error.details[0].reason, "UNSUPPORTED_FILE_URI");
  }
});

// ---------------------------------------------------------------------------
// 5. Function Calling: OpenAPI + JSON Schema, ID-less & Explicit-ID, toolConfig Modes
// ---------------------------------------------------------------------------

test("function calling supports OpenAPI uppercase parameters, parametersJsonSchema, explicit and ID-less FIFO pairing, and toolConfig modes", async (t) => {
  const weatherCall = '```tool_call\n{"name":"get_weather","arguments":{"city_name":"Tokyo"}}\n```';
  const parallelCalls =
    '```tool_call\n{"name":"get_weather","arguments":{"city_name":"Tokyo"}}\n```\n' +
    '```tool_call\n{"name":"get_time","arguments":{"tz":"Asia/Tokyo"}}\n```';

  const f = await fixture({
    turns: [
      weatherCall,
      "Tokyo is 22C.",
      parallelCalls,
      "Tokyo is 22C at 14:00 JST.",
      "Text without calling tools.",
      weatherCall,
      weatherCall,
      '```tool_call\n{"name":"get_time","arguments":{"tz":"UTC"}}\n```',
    ],
  });
  t.after(f.close);

  const toolsDef = [
    {
      functionDeclarations: [
        {
          name: "get_weather",
          description: "Look up weather",
          parameters: {
            type: "OBJECT",
            properties: {
              city_name: { type: "STRING" },
            },
            required: ["city_name"],
          },
        },
        {
          name: "get_time",
          description: "Look up local time",
          parametersJsonSchema: {
            type: "object",
            properties: {
              tz: { type: "string" },
            },
            required: ["tz"],
            additionalProperties: false,
          },
        },
      ],
    },
  ];

  // Round 1: functionCall emitted with id, name, args (snake_case arg name preserved)
  const r1 = await f.request("/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    headers: { "x-goog-api-key": f.key.key },
    body: {
      contents: [{ role: "user", parts: [{ text: "Weather in Tokyo?" }] }],
      tools: toolsDef,
      toolConfig: { functionCallingConfig: { mode: "AUTO" } },
    },
  });
  assert.equal(r1.status, 200);
  const p1 = await r1.json();
  assertLowerCamelKeysOnly(p1);
  const fc1 = p1.candidates[0].content.parts[0].functionCall;
  assert.ok(fc1.id && fc1.id.startsWith("call_"));
  assert.equal(fc1.name, "get_weather");
  assert.deepEqual(fc1.args, { city_name: "Tokyo" });

  // Round 2 (explicit ID pairing)
  const r2 = await f.request("/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    headers: { "x-goog-api-key": f.key.key },
    body: {
      contents: [
        { role: "user", parts: [{ text: "Weather in Tokyo?" }] },
        p1.candidates[0].content,
        {
          role: "user",
          parts: [
            {
              functionResponse: {
                id: fc1.id,
                name: "get_weather",
                response: { temp_c: 22 },
              },
            },
          ],
        },
      ],
      tools: toolsDef,
    },
  });
  assert.equal(r2.status, 200);
  assert.equal((await r2.json()).candidates[0].content.parts[0].text, "Tokyo is 22C.");

  // Round 3 + 4: Parallel calls followed by ID-less FIFO pairing
  const r3 = await f.request("/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    headers: { "x-goog-api-key": f.key.key },
    body: {
      contents: [{ role: "user", parts: [{ text: "Weather and time in Tokyo?" }] }],
      tools: toolsDef,
    },
  });
  assert.equal(r3.status, 200);
  const p3 = await r3.json();
  const p3Calls = p3.candidates[0].content.parts.filter((p) => p.functionCall);
  assert.equal(p3Calls.length, 2);
  assert.deepEqual(
    p3Calls.map((p) => p.functionCall.name),
    ["get_weather", "get_time"],
  );

  const r4 = await f.request("/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    headers: { "x-goog-api-key": f.key.key },
    body: {
      contents: [
        { role: "user", parts: [{ text: "Weather and time in Tokyo?" }] },
        {
          role: "model",
          parts: [
            { functionCall: { name: "get_weather", args: { city_name: "Tokyo" } } },
            { functionCall: { name: "get_time", args: { tz: "Asia/Tokyo" } } },
          ],
        },
        {
          role: "user",
          parts: [
            { functionResponse: { name: "get_weather", response: { temp_c: 22 } } },
            { functionResponse: { name: "get_time", response: { time: "14:00 JST" } } },
          ],
        },
      ],
      tools: toolsDef,
    },
  });
  assert.equal(r4.status, 200);
  assert.equal((await r4.json()).candidates[0].content.parts[0].text, "Tokyo is 22C at 14:00 JST.");

  // toolConfig NONE
  const rNone = await f.request("/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    headers: { "x-goog-api-key": f.key.key },
    body: {
      contents: [{ role: "user", parts: [{ text: "Just answer in text" }] }],
      tools: toolsDef,
      toolConfig: { functionCallingConfig: { mode: "NONE" } },
    },
  });
  assert.equal(rNone.status, 200);
  assert.equal((await rNone.json()).candidates[0].content.parts[0].text, "Text without calling tools.");

  // toolConfig ANY (no allowlist)
  const rAny = await f.request("/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    headers: { "x-goog-api-key": f.key.key },
    body: {
      contents: [{ role: "user", parts: [{ text: "Force a tool call" }] }],
      tools: toolsDef,
      toolConfig: { functionCallingConfig: { mode: "ANY" } },
    },
  });
  assert.equal(rAny.status, 200);
  assert.equal((await rAny.json()).candidates[0].content.parts[0].functionCall.name, "get_weather");

  // toolConfig ANY + 1 allowedFunctionName (forces that exact tool)
  const rAnyOne = await f.request("/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    headers: { "x-goog-api-key": f.key.key },
    body: {
      contents: [{ role: "user", parts: [{ text: "Force get_weather" }] }],
      tools: toolsDef,
      toolConfig: {
        functionCallingConfig: {
          mode: "ANY",
          allowedFunctionNames: ["get_weather"],
        },
      },
    },
  });
  assert.equal(rAnyOne.status, 200);
  assert.equal((await rAnyOne.json()).candidates[0].content.parts[0].functionCall.name, "get_weather");

  // toolConfig ANY + 2 allowedFunctionNames (filters declared tools & requires one)
  const rAnyTwo = await f.request("/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    headers: { "x-goog-api-key": f.key.key },
    body: {
      contents: [{ role: "user", parts: [{ text: "Force one of two" }] }],
      tools: [
        {
          functionDeclarations: [
            ...toolsDef[0].functionDeclarations,
            { name: "unused_tool", description: "Filtered out" },
          ],
        },
      ],
      toolConfig: {
        functionCallingConfig: {
          mode: "ANY",
          allowedFunctionNames: ["get_weather", "get_time"],
        },
      },
    },
  });
  assert.equal(rAnyTwo.status, 200);
  assert.equal((await rAnyTwo.json()).candidates[0].content.parts[0].functionCall.name, "get_time");
  assert.equal(f.seen.at(-1).messages[0].content.includes("unused_tool"), false);
});

// ---------------------------------------------------------------------------
// 6. Structured Outputs: Schemaless JSON Value, responseSchema, responseJsonSchema, Errors
// ---------------------------------------------------------------------------

test("structured output supports schemaless application/json (object/array/primitive), responseSchema, responseJsonSchema, and error mapping", async (t) => {
  const f = await fixture({
    turns: [
      '```json\n[1, "two", true]\n```',
      "42",
      '{"city":"Osaka","temp":24}',
      '{"items":["a","b"]}',
      "not valid json at all",
      '{"city":"Osaka","temp":"wrong_type"}',
    ],
  });
  t.after(f.close);

  const callGen = (generationConfig) =>
    f.request("/v1beta/models/gemini-neon:generateContent", {
      method: "POST",
      headers: { "x-goog-api-key": f.key.key },
      body: {
        contents: [{ role: "user", parts: [{ text: "Return structured data" }] }],
        generationConfig,
      },
    });

  // Schemaless application/json accepting JSON array
  const arrRes = await callGen({ responseMimeType: "application/json" });
  assert.equal(arrRes.status, 200);
  assert.deepEqual(JSON.parse((await arrRes.json()).candidates[0].content.parts[0].text), [1, "two", true]);

  // Schemaless application/json accepting JSON primitive
  const primRes = await callGen({ responseMimeType: "application/json" });
  assert.equal(primRes.status, 200);
  assert.equal(JSON.parse((await primRes.json()).candidates[0].content.parts[0].text), 42);

  // OpenAPI uppercase responseSchema
  const openApiSchema = {
    type: "OBJECT",
    properties: {
      city: { type: "STRING" },
      temp: { type: "INTEGER" },
    },
    required: ["city", "temp"],
  };
  const schemaRes = await callGen({
    responseMimeType: "application/json",
    responseSchema: openApiSchema,
  });
  assert.equal(schemaRes.status, 200);
  assert.deepEqual(JSON.parse((await schemaRes.json()).candidates[0].content.parts[0].text), {
    city: "Osaka",
    temp: 24,
  });

  // Standard responseJsonSchema
  const jsonSchemaRes = await callGen({
    responseMimeType: "application/json",
    responseJsonSchema: {
      type: "object",
      properties: { items: { type: "array", items: { type: "string" } } },
      required: ["items"],
      additionalProperties: false,
    },
  });
  assert.equal(jsonSchemaRes.status, 200);
  assert.deepEqual(JSON.parse((await jsonSchemaRes.json()).candidates[0].content.parts[0].text), {
    items: ["a", "b"],
  });

  // Invalid JSON -> 502 UNAVAILABLE (INVALID_STRUCTURED_OUTPUT_JSON)
  const badJsonRes = await callGen({ responseMimeType: "application/json" });
  assert.equal(badJsonRes.status, 502);
  const badJsonErr = await badJsonRes.json();
  assert.equal(badJsonErr.error.status, "UNAVAILABLE");
  assert.equal(badJsonErr.error.details[0].reason, "INVALID_STRUCTURED_OUTPUT_JSON");

  // Schema mismatch -> 502 UNAVAILABLE (STRUCTURED_OUTPUT_SCHEMA_MISMATCH)
  const mismatchRes = await callGen({
    responseMimeType: "application/json",
    responseSchema: openApiSchema,
  });
  assert.equal(mismatchRes.status, 502);
  const mismatchErr = await mismatchRes.json();
  assert.equal(mismatchErr.error.status, "UNAVAILABLE");
  assert.equal(mismatchErr.error.details[0].reason, "STRUCTURED_OUTPUT_SCHEMA_MISMATCH");
});

// ---------------------------------------------------------------------------
// 7. googleSearch Grounding (UTF-8 Byte Offsets, Unobserved Direct Answer, Foreign Tool Fail-Closed)
// ---------------------------------------------------------------------------

test("googleSearch maps UTF-8 byte-offset groundingMetadata, allows unobserved direct answers, and fails closed on foreign native tools", async (t) => {
  // Multi-byte CJK + emoji: '你好' (6B) + '🌍' (4B) + '世界' (6B) = 16 UTF-8 bytes
  const answer = "你好🌍世界";
  const spanStart = Buffer.byteLength("你好", "utf8"); // 6
  const spanEnd = spanStart + Buffer.byteLength("🌍世", "utf8"); // 13

  const scripts = [
    // Turn 0 (unary observed google search with CJK/emoji citation)
    [
      makeTextFrame({
        text: answer,
        toolStatuses: [makeToolStatus("google", 4)],
        citations: [
          makeCitationProto({
            startIndex: spanStart,
            endIndex: spanEnd,
            url: "https://news.example/cjk",
            title: "CJK Source",
          }),
        ],
        webSources: [makeWebSourceProto({ url: "https://news.example/cjk", title: "CJK Source" })],
      }),
      END_OK,
    ],
    // Turn 1 (SSE streaming observed google search)
    [
      makeTextFrame({
        text: answer,
        toolStatuses: [makeToolStatus("google", 4)],
        citations: [
          makeCitationProto({
            startIndex: spanStart,
            endIndex: spanEnd,
            url: "https://news.example/cjk",
            title: "CJK Source",
          }),
        ],
        webSources: [makeWebSourceProto({ url: "https://news.example/cjk", title: "CJK Source" })],
      }),
      END_OK,
    ],
    // Turn 2 (unobserved google search -> normal direct answer without groundingMetadata)
    [makeTextFrame({ text: "2 + 2 = 4" }), END_OK],
    // Turn 3 (foreign native tool -> fail closed 502)
    [
      makeTextFrame({
        text: "Map answer",
        toolStatuses: [makeToolStatus("maps_tool", 4)],
      }),
      END_OK,
    ],
  ];

  const f = await createCustomGateway(t, {
    openTurn: (_token, _options, idx) => ({
      cancel() {},
      events: (async function* () {
        for (const ev of scripts[idx]) yield ev;
      })(),
    }),
  });

  const searchBody = {
    contents: [{ role: "user", parts: [{ text: "Search CJK news" }] }],
    tools: [{ googleSearch: {} }],
  };

  // Observed unary search
  const unaryRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: searchBody,
  });
  assert.equal(unaryRes.status, 200);
  const unaryJson = await unaryRes.json();
  assertLowerCamelKeysOnly(unaryJson);
  const gm = unaryJson.candidates[0].groundingMetadata;
  assert.ok(gm);
  assert.deepEqual(gm.groundingChunks, [
    { web: { uri: "https://news.example/cjk", title: "CJK Source" } },
  ]);
  assert.equal(gm.groundingSupports.length, 1);
  const seg = gm.groundingSupports[0].segment;
  assert.equal(seg.startIndex, 6);
  assert.equal(seg.endIndex, 13);
  assert.equal(seg.text, "🌍世");
  assert.equal(Buffer.from(answer, "utf8").subarray(seg.startIndex, seg.endIndex).toString("utf8"), "🌍世");

  // Observed SSE streaming search
  const sseRes = await f.gemini("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    body: searchBody,
  });
  assert.equal(sseRes.status, 200);
  const sseChunks = parseSseFrames(await sseRes.text());
  assert.deepEqual(sseChunks.at(-1).candidates[0].groundingMetadata, gm);

  // Unobserved search -> HTTP 200 direct text WITHOUT groundingMetadata (not 502!)
  const directRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: searchBody,
  });
  assert.equal(directRes.status, 200);
  const directJson = await directRes.json();
  assert.equal(directJson.candidates[0].content.parts[0].text, "2 + 2 = 4");
  assert.equal("groundingMetadata" in directJson.candidates[0], false);

  // Foreign native tool -> still fails closed with 502 UNSUPPORTED_NATIVE_TOOL_REPORT
  const foreignRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: searchBody,
  });
  assert.equal(foreignRes.status, 502);
  const foreignErr = await foreignRes.json();
  assert.equal(foreignErr.error.status, "UNAVAILABLE");
  assert.equal(foreignErr.error.details[0].reason, "UNSUPPORTED_NATIVE_TOOL_REPORT");
});

// ---------------------------------------------------------------------------
// 8. thinkingConfig, safetySettings, Sampling & maxOutputTokens Headers
// ---------------------------------------------------------------------------

test("thinkingConfig levels/budgets/conflicts and ignored advisory headers work cleanly", async (t) => {
  const f = await fixture({ turns: ["T0", "T1", "T2", "B0", "B1", "B2", "Ignored non-context ok"] });
  t.after(f.close);

  const send = (generationConfig, safetySettings, extraTop = {}) =>
    f.request("/v1beta/models/gemini-neon:generateContent", {
      method: "POST",
      headers: { "x-goog-api-key": f.key.key },
      body: {
        contents: [{ role: "user", parts: [{ text: "Think" }] }],
        generationConfig,
        ...(safetySettings ? { safetySettings } : {}),
        ...extraTop,
      },
    });

  // thinkingLevel mappings
  for (const [levelName, expected] of [
    ["MINIMAL", 0],
    ["LOW", 1],
    ["HIGH", 2],
  ]) {
    const r = await send({ thinkingConfig: { thinkingLevel: levelName } });
    assert.equal(r.status, 200);
    assert.equal(r.headers.get("x-requested-thinking-level"), String(expected));
    assert.equal(r.headers.get("x-thinking-level"), String(expected));
    assert.equal(f.seen.at(-1).thinkingLevel, expected);
  }

  // thinkingBudget mappings + advisory sampling + safetySettings + maxOutputTokens + includeThoughts
  const rBudget0 = await send(
    {
      thinkingConfig: { thinkingBudget: 0, includeThoughts: true },
      maxOutputTokens: 100,
      temperature: 0.7,
      topP: 0.9,
      topK: 40,
      stopSequences: ["END"],
      seed: 123,
    },
    [{ category: "HARM_CATEGORY_HATE_SPEECH", threshold: "BLOCK_ONLY_HIGH" }],
  );
  assert.equal(rBudget0.status, 200);
  assert.equal(f.seen.at(-1).thinkingLevel, 0);
  assert.equal(rBudget0.headers.get("x-gemini-token-limit"), "not-enforced");
  const ignoredHeader = rBudget0.headers.get("x-gemini-ignored-parameters") || "";
  for (const param of [
    "safetySettings",
    "temperature",
    "topP",
    "topK",
    "maxOutputTokens",
    "stopSequences",
    "seed",
    "includeThoughts",
  ]) {
    assert.ok(ignoredHeader.includes(param), `missing "${param}" in X-Gemini-Ignored-Parameters: ${ignoredHeader}`);
  }

  assert.equal((await send({ thinkingConfig: { thinkingBudget: 512 } })).status, 200);
  assert.equal(f.seen.at(-1).thinkingLevel, 1);

  assert.equal((await send({ thinkingConfig: { thinkingBudget: -1 } })).status, 200);
  assert.equal(f.seen.at(-1).thinkingLevel, 2);

  // Conflict: thinkingLevel + thinkingBudget -> 400
  const conflict = await send({
    thinkingConfig: { thinkingLevel: "HIGH", thinkingBudget: 1024 },
  });
  assert.equal(conflict.status, 400);
  assert.equal((await conflict.json()).error.details[0].reason, "CONFLICTING_THINKING_SETTINGS");

  // Non-context metadata/options like labels, serviceTier, mediaResolution, safetySettings.method are ignored (200)
  const nonContext = await send(
    {
      mediaResolution: "MEDIA_RESOLUTION_HIGH",
      responseLogprobs: true,
      logprobs: 3,
      routingConfig: { autoMode: {} },
    },
    [{ category: "HARM_CATEGORY_HATE_SPEECH", threshold: "BLOCK_ONLY_HIGH", method: "SEVERITY" }],
    { labels: { client: "antigravity", env: "prod" }, serviceTier: "STANDARD" },
  );
  assert.equal(nonContext.status, 200);
  const nonContextIgnored = nonContext.headers.get("x-gemini-ignored-parameters") || "";
  for (const param of ["labels", "serviceTier", "safetySettings", "mediaResolution", "responseLogprobs", "logprobs", "routingConfig"]) {
    assert.ok(nonContextIgnored.includes(param), `missing "${param}" in X-Gemini-Ignored-Parameters: ${nonContextIgnored}`);
  }

  // LLM-context unsupported params still fail closed 400 (cachedContent, unknown Part fields)
  const cachedRes = await send({}, undefined, { cachedContent: "cachedContents/ctx-1" });
  assert.equal(cachedRes.status, 400);
  assert.equal((await cachedRes.json()).error.details[0].reason, "UNSUPPORTED_PARAMETER");

  const unknownPartRes = await f.request("/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    headers: { "x-goog-api-key": f.key.key },
    body: {
      contents: [{ role: "user", parts: [{ text: "hello", unknownContextField: "x" }] }],
    },
  });
  assert.equal(unknownPartRes.status, 400);
  assert.equal((await unknownPartRes.json()).error.details[0].reason, "UNSUPPORTED_PARAMETER");
});

// ---------------------------------------------------------------------------
// 9. Nano Banana Image Generation (IMAGE, TEXT+IMAGE, nano-banana, SSE, JSON-array, AUDIO 400)
// ---------------------------------------------------------------------------

test("Nano Banana image generation supports IMAGE, TEXT+IMAGE, nano-banana, SSE/JSON-array streaming, remote ref gating, and rejects AUDIO 400", async (t) => {
  const f = await createCustomGateway(t, {
    openTurn: (_token, options) => ({
      cancel() {},
      events: (async function* () {
        assert.equal(options.nativeToolMode, "image_generation");
        yield makeImageGenFrame({
          text: "Here is your painting!\nhttp://googleusercontent.com/generated_image_content/0",
        });
        yield END_OK;
      })(),
    }),
  });

  // 1. responseModalities: ["IMAGE"] on gemini-neon -> inlineData only (no text part)
  const imgOnlyRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: {
      contents: [{ role: "user", parts: [{ text: "A red sunset" }] }],
      generationConfig: {
        responseModalities: ["IMAGE"],
        imageConfig: { aspectRatio: "16:9" },
      },
    },
  });
  assert.equal(imgOnlyRes.status, 200);
  const imgOnly = await imgOnlyRes.json();
  assertLowerCamelKeysOnly(imgOnly);
  assert.equal(imgOnly.modelVersion, "gemini-neon");
  assert.equal(imgOnly.candidates[0].content.parts.length, 1);
  assert.equal(imgOnly.candidates[0].content.parts[0].inlineData.mimeType, "image/png");
  assert.equal(imgOnly.candidates[0].content.parts[0].inlineData.data, PNG_B64);

  // 2. responseModalities: ["TEXT", "IMAGE"] -> caption text (placeholder stripped) + inlineData
  const textImgRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: {
      contents: [{ role: "user", parts: [{ text: "A blue ocean" }] }],
      generationConfig: { responseModalities: ["TEXT", "IMAGE"] },
    },
  });
  assert.equal(textImgRes.status, 200);
  const textImg = await textImgRes.json();
  assert.equal(textImg.candidates[0].content.parts.length, 2);
  assert.equal(textImg.candidates[0].content.parts[0].text, "Here is your painting!");
  assert.equal(textImg.candidates[0].content.parts[1].inlineData.data, PNG_B64);

  // 3. nano-banana model auto-routes without explicit responseModalities (unary + ?key=)
  const nanoRes = await f.gemini("/v1beta/models/nano-banana:generateContent", {
    auth: "query",
    body: {
      contents: [{ role: "user", parts: [{ text: "A yellow banana" }] }],
    },
  });
  assert.equal(nanoRes.status, 200);
  const nanoJson = await nanoRes.json();
  assert.equal(nanoJson.modelVersion, "nano-banana");
  assert.equal(nanoJson.candidates[0].content.parts.some((p) => p.inlineData?.data === PNG_B64), true);

  // 4. Streaming SSE on nano-banana (?alt=sse, NO [DONE])
  const sseRes = await f.gemini("/v1beta/models/nano-banana:streamGenerateContent?alt=sse", {
    body: {
      contents: [{ role: "user", parts: [{ text: "Streamed banana" }] }],
      generationConfig: { responseModalities: ["IMAGE"] },
    },
  });
  assert.equal(sseRes.status, 200);
  assert.match(sseRes.headers.get("content-type"), /^text\/event-stream/);
  const sseEvents = parseSseFrames(await sseRes.text());
  assert.equal(sseEvents.length, 1);
  assert.equal(sseEvents[0].candidates[0].content.parts[0].inlineData.data, PNG_B64);

  // 5. Streaming JSON-array on nano-banana (no ?alt=sse)
  const jsonArrRes = await f.gemini("/v1beta/models/nano-banana:streamGenerateContent", {
    body: {
      contents: [{ role: "user", parts: [{ text: "Array banana" }] }],
      generationConfig: { responseModalities: ["IMAGE"] },
    },
  });
  assert.equal(jsonArrRes.status, 200);
  assert.match(jsonArrRes.headers.get("content-type"), /^application\/json/);
  const arrPayload = JSON.parse(await jsonArrRes.text());
  assert.equal(Array.isArray(arrPayload), true);
  assert.equal(arrPayload.length, 1);
  assert.equal(arrPayload[0].candidates[0].content.parts[0].inlineData.data, PNG_B64);

  // 6. Remote reference image on Nano Banana succeeds when allowRemoteImages: true
  await f.admin("settings", { method: "PATCH", body: { allowRemoteImages: true } });
  const refImgRes = await f.gemini("/v1beta/models/nano-banana:generateContent", {
    body: {
      contents: [
        {
          role: "user",
          parts: [
            { text: "Make it watercolor" },
            { fileData: { mimeType: "image/png", fileUri: "https://example.org/ref.png" } },
          ],
        },
      ],
    },
  });
  assert.equal(refImgRes.status, 200);
  assert.equal(f.downloadedBatches.length, 1);
  assert.equal(f.uploadedBatches.length, 1);

  // 7. AUDIO modality rejected with 400 UNSUPPORTED_RESPONSE_MODALITY
  const audioRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: {
      contents: [{ role: "user", parts: [{ text: "Speak" }] }],
      generationConfig: { responseModalities: ["AUDIO"] },
    },
  });
  assert.equal(audioRes.status, 400);
  assert.equal((await audioRes.json()).error.details[0].reason, "UNSUPPORTED_RESPONSE_MODALITY");

  // 8. Overview records templated paths only and ZERO ?key= secret
  const overview = await f.admin("overview").then((r) => r.json());
  assert.equal(JSON.stringify(overview).includes(f.key.key), false);
  assert.ok(overview.requests.some((r) => r.path === "/v1beta/models/:generateContent" && r.model === "nano-banana"));
  assert.ok(overview.requests.some((r) => r.path === "/v1beta/models/:streamGenerateContent" && r.model === "nano-banana"));
});

// ---------------------------------------------------------------------------
// 10. :countTokens (Direct contents & Wrapped generateContentRequest)
// ---------------------------------------------------------------------------

test(":countTokens estimates tokens for direct contents and generateContentRequest with X-Gemini-Usage: estimated", async (t) => {
  const f = await fixture({ turns: [] });
  t.after(f.close);

  const directRes = await f.request("/v1beta/models/gemini-neon:countTokens", {
    method: "POST",
    headers: { "x-goog-api-key": f.key.key },
    body: {
      contents: [
        {
          role: "user",
          parts: [
            { text: "Count these tokens please" },
            { inlineData: { mimeType: "image/png", data: PNG_B64 } },
          ],
        },
      ],
    },
  });
  assert.equal(directRes.status, 200);
  assert.equal(directRes.headers.get("x-gemini-usage"), "estimated");
  const direct = await directRes.json();
  assertLowerCamelKeysOnly(direct);
  assert.ok(direct.totalTokens > TOKENS_PER_IMAGE);
  assert.deepEqual(
    direct.promptTokensDetails.find((d) => d.modality === "IMAGE"),
    { modality: "IMAGE", tokenCount: TOKENS_PER_IMAGE },
  );

  const wrappedRes = await f.request("/v1/models/gemini-neon:countTokens", {
    method: "POST",
    headers: { "x-goog-api-key": f.key.key },
    body: {
      generateContentRequest: {
        model: "models/gemini-neon",
        contents: [
          {
            role: "user",
            parts: [
              { text: "Count these tokens please" },
              { inlineData: { mimeType: "image/png", data: PNG_B64 } },
            ],
          },
        ],
      },
    },
  });
  assert.equal(wrappedRes.status, 200);
  assert.equal(wrappedRes.headers.get("x-gemini-usage"), "estimated");
  assert.deepEqual(await wrappedRes.json(), direct);

  // Image-only model rejected on :countTokens
  const badCtRes = await f.request("/v1beta/models/nano-banana:countTokens", {
    method: "POST",
    headers: { "x-goog-api-key": f.key.key },
    body: { contents: [{ role: "user", parts: [{ text: "Hi" }] }] },
  });
  assert.equal(badCtRes.status, 400);
  assert.equal((await badCtRes.json()).error.details[0].reason, "UNSUPPORTED_MODEL");
  assert.equal(f.seen.length, 0);
});

// ---------------------------------------------------------------------------
// 11. Streaming Contracts: SSE vs JSON-array, Keepalive Deferral, 2048B Prefix Hold + Retry,
//     Partial Interruption (OTHER / STOP + X-Gemini-Incomplete), Zero-Output 422, 413 X-Should-Retry
// ---------------------------------------------------------------------------

test("streaming contracts: SSE (no [DONE], keepalive ok), JSON-array (valid JSON, no keepalive), prefix hold retry, partial interrupts, 422 GENERATION_FAILED, and 413", async (t) => {
  // Part A: SSE incremental deltas + keepalive headers vs JSON-array with NO keepalive comments
  {
    const chunkA = "A".repeat(2100);
    const chunkB = "B".repeat(50);
    const f = await createCustomGateway(t, {
      keepaliveHeadersDelayMs: 15,
      openTurn: () => ({
        cancel() {},
        events: (async function* () {
          await new Promise((r) => setTimeout(r, 70));
          yield makeTextFrame({ text: chunkA, complete: false });
          yield makeTextFrame({ text: chunkA + chunkB, complete: true });
          yield END_OK;
        })(),
      }),
    });

    const sseRes = await f.gemini("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
      body: { contents: [{ role: "user", parts: [{ text: "Stream SSE" }] }] },
    });
    assert.equal(sseRes.status, 200);
    assert.equal(sseRes.headers.get("x-gemini-keepalive-headers"), "1");
    const sseRaw = await sseRes.text();
    assert.ok(sseRaw.includes(": keepalive\n\n"), "SSE should emit deferred keepalive comment");
    const sseEvents = parseSseFrames(sseRaw);
    assert.ok(sseEvents.length >= 2);
    const sseText = sseEvents
      .flatMap((e) => e.candidates?.[0]?.content?.parts ?? [])
      .map((p) => p.text ?? "")
      .join("");
    assert.equal(sseText, chunkA + chunkB);
    assert.equal(sseEvents.at(-1).candidates[0].finishReason, "STOP");
    assert.ok(sseEvents.at(-1).usageMetadata.totalTokenCount > 0);

    // JSON-array stream: strictly NO `: keepalive` comments and strictly valid JSON array!
    const jsonRes = await f.gemini("/v1beta/models/gemini-neon:streamGenerateContent", {
      body: { contents: [{ role: "user", parts: [{ text: "Stream JSON array" }] }] },
    });
    assert.equal(jsonRes.status, 200);
    assert.equal(jsonRes.headers.get("x-gemini-keepalive-headers"), null);
    const jsonRaw = await jsonRes.text();
    assert.equal(jsonRaw.includes(": keepalive"), false, "JSON-array stream must NEVER emit SSE keepalive comments");
    const parsedArr = JSON.parse(jsonRaw);
    assert.equal(Array.isArray(parsedArr), true);
    assert.ok(parsedArr.length >= 2);
    const arrText = parsedArr
      .flatMap((e) => e.candidates?.[0]?.content?.parts ?? [])
      .map((p) => p.text ?? "")
      .join("");
    assert.equal(arrText, chunkA + chunkB);
    assert.equal(parsedArr.at(-1).candidates[0].finishReason, "STOP");
  }

  // Part B: 2,048 B prefix hold + short_output retry replaces discarded fragment cleanly
  {
    let attempt = 0;
    const f = await createCustomGateway(t, {
      allowFailover: true,
      allowEmptyResponseFailover: true,
      accountCount: 2,
      openTurn: () => {
        attempt++;
        return {
          cancel() {},
          events: (async function* () {
            if (attempt === 1) {
              yield makeTextFrame({ text: "DISCARDED_SHORT_FRAGMENT_", complete: false });
              throw Object.assign(new Error("closed"), { code: "NATIVE_STREAM_CLOSED_EARLY", status: 502 });
            }
            yield makeTextFrame({ text: "Clean replacement output", complete: true });
            yield END_OK;
          })(),
        };
      },
    });

    const res = await f.gemini("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
      body: { contents: [{ role: "user", parts: [{ text: "Retry short fragment" }] }] },
    });
    assert.equal(res.status, 200);
    const raw = await res.text();
    assert.equal(raw.includes("DISCARDED_SHORT_FRAGMENT_"), false);
    const events = parseSseFrames(raw);
    const text = events
      .flatMap((e) => e.candidates?.[0]?.content?.parts ?? [])
      .map((p) => p.text ?? "")
      .join("");
    assert.equal(text, "Clean replacement output");
    assert.equal(events.at(-1).candidates[0].finishReason, "STOP");
    assert.equal(attempt, 2);
  }

  // Part C: Usable partial interruption (text >= 2048B -> OTHER, unary partial -> OTHER + X-Gemini-Incomplete, tool call -> STOP)
  {
    const longPrefix = "X".repeat(2200);
    let turnNum = 0;
    const f = await createCustomGateway(t, {
      allowFailover: false,
      openTurn: () => {
        const idx = turnNum++;
        return {
          cancel() {},
          events: (async function* () {
            if (idx === 0) {
              // Streaming >= 2,048 B text then interrupted
              yield makeTextFrame({ text: longPrefix, complete: false });
              throw Object.assign(new Error("early close"), { code: "NATIVE_STREAM_CLOSED_EARLY", status: 502 });
            }
            if (idx === 1) {
              // Unary partial text -> X-Gemini-Incomplete: true + finishReason: STOP
              yield makeTextFrame({ text: longPrefix, complete: false });
              throw Object.assign(new Error("early close"), { code: "NATIVE_STREAM_CLOSED_EARLY", status: 502 });
            }
            if (idx === 2) {
              // Tool call emitted (modelComplete) then wire closes early -> finishReason: STOP + X-Gemini-Incomplete: true
              yield makeTextFrame({ text: toolBlock, complete: true });
              throw Object.assign(new Error("early close"), { code: "NATIVE_STREAM_CLOSED_EARLY", status: 502 });
            }
            if (idx === 3) {
              // Streaming tool call emitted (modelComplete) then wire closes early -> SSE finishReason: STOP
              yield makeTextFrame({ text: toolBlock, complete: true });
              throw Object.assign(new Error("early close"), { code: "NATIVE_STREAM_CLOSED_EARLY", status: 502 });
            }
            // Turn 4: Zero output failure -> HTTP 422 FAILED_PRECONDITION + X-Should-Retry: false
            yield END_OK;
          })(),
        };
      },
    });

    // 1. Streaming JSON-array usable partial (>= 2048 B) -> finishReason: STOP (never OTHER or MAX_TOKENS)
    const streamPartialRes = await f.gemini("/v1beta/models/gemini-neon:streamGenerateContent", {
      body: { contents: [{ role: "user", parts: [{ text: "Long partial" }] }] },
    });
    assert.equal(streamPartialRes.status, 200);
    const streamPartialArr = JSON.parse(await streamPartialRes.text());
    assert.equal(streamPartialArr.at(-1).candidates[0].finishReason, "STOP");
    assert.notEqual(streamPartialArr.at(-1).candidates[0].finishReason, "MAX_TOKENS");
    assert.equal(streamPartialArr.at(-1).candidates[0].finishMessage, undefined);

    // 2. Unary partial text -> HTTP 200, X-Gemini-Incomplete: true, finishReason: STOP (no finishMessage)
    const unaryPartialRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
      body: { contents: [{ role: "user", parts: [{ text: "Unary partial" }] }] },
    });
    assert.equal(unaryPartialRes.status, 200);
    assert.equal(unaryPartialRes.headers.get("x-gemini-incomplete"), "true");
    const unaryPartial = await unaryPartialRes.json();
    assert.equal(unaryPartial.candidates[0].finishReason, "STOP");
    assert.equal(unaryPartial.candidates[0].finishMessage, undefined);
    assert.equal(unaryPartial.candidates[0].content.parts[0].text, longPrefix);

    // 3. Tool call partial interruption -> finishReason: STOP + X-Gemini-Incomplete: true
    const toolPartialRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
      body: {
        contents: [{ role: "user", parts: [{ text: "Call tool then drop" }] }],
        tools: [
          {
            functionDeclarations: [
              {
                name: "fixture_lookup",
                parameters: {
                  type: "OBJECT",
                  properties: { key: { type: "STRING" } },
                  required: ["key"],
                },
              },
            ],
          },
        ],
      },
    });
    assert.equal(toolPartialRes.status, 200);
    assert.equal(toolPartialRes.headers.get("x-gemini-incomplete"), "true");
    const toolPartial = await toolPartialRes.json();
    assert.equal(toolPartial.candidates[0].finishReason, "STOP");
    assert.equal(toolPartial.candidates[0].content.parts[0].functionCall.name, "fixture_lookup");

    // 3b. Streaming SSE tool call partial interruption -> finishReason: STOP (no finishMessage, never MAX_TOKENS)
    const toolSsePartialRes = await f.gemini("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
      body: {
        contents: [{ role: "user", parts: [{ text: "Stream tool then drop" }] }],
        tools: [
          {
            functionDeclarations: [
              {
                name: "fixture_lookup",
                parameters: {
                  type: "OBJECT",
                  properties: { key: { type: "STRING" } },
                  required: ["key"],
                },
              },
            ],
          },
        ],
      },
    });
    assert.equal(toolSsePartialRes.status, 200);
    const toolSseEvents = parseSseFrames(await toolSsePartialRes.text());
    assert.ok(toolSseEvents.some((e) => e.candidates?.[0]?.content?.parts?.[0]?.functionCall?.name === "fixture_lookup"));
    assert.equal(toolSseEvents.at(-1).candidates[0].finishReason, "STOP");
    assert.equal(toolSseEvents.at(-1).candidates[0].finishMessage, undefined);

    // 4. Exhausted zero-output -> HTTP 422 FAILED_PRECONDITION + X-Should-Retry: false
    const zeroOutRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
      body: { contents: [{ role: "user", parts: [{ text: "Zero output" }] }] },
    });
    assert.equal(zeroOutRes.status, 422);
    assert.equal(zeroOutRes.headers.get("x-should-retry"), "false");
    const zeroOutErr = await zeroOutRes.json();
    assert.equal(zeroOutErr.error.code, 422);
    assert.equal(zeroOutErr.error.status, "FAILED_PRECONDITION");
    assert.equal(zeroOutErr.error.details[0].reason, "GENERATION_FAILED");

    // 5. Payload too large (maxPromptBytes) -> HTTP 413 + X-Should-Retry: false in Google error envelope
    await f.admin("settings", { method: "PATCH", body: { maxPromptBytes: 128 } });
    const tooLargeRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
      body: { contents: [{ role: "user", parts: [{ text: "x".repeat(512) }] }] },
    });
    assert.equal(tooLargeRes.status, 413);
    assert.equal(tooLargeRes.headers.get("x-should-retry"), "false");
    const tooLargeErr = await tooLargeRes.json();
    assert.equal(tooLargeErr.error.code, 413);
    assert.equal(tooLargeErr.error.status, "INVALID_ARGUMENT");
    assert.equal(tooLargeErr.error.details[0].reason, "PROMPT_SIZE_LIMIT");
  }
});

// ---------------------------------------------------------------------------
// 12. RequestResumption Isolation Across Models & Stream Formats (?alt=sse vs JSON-array vs unary)
// ---------------------------------------------------------------------------

test("RequestResumption deduplicates identical streaming/unary turns and isolates across models and stream formats", async (t) => {
  let turnCounter = 0;
  const f = await createCustomGateway(t, {
    allowAutomaticRecovery: true,
    openTurn: (_token, options) => {
      const id = ++turnCounter;
      return {
        cancel() {},
        events: (async function* () {
          await new Promise((r) => setTimeout(r, 40));
          yield makeTextFrame({
            text: `Turn#${id} mode=${options.modeCategory}`,
            mode: options.modeCategory,
            thinking: options.thinkingLevel,
          });
          yield END_OK;
        })(),
      };
    },
  });

  const sharedBody = { contents: [{ role: "user", parts: [{ text: "Resumable prompt" }] }] };
  const sessionHeaders = { "X-Session-ID": "gemini-resumption-sess-1" };

  // 1. Concurrent identical SSE requests share 1 upstream turn (leader=false, follower=true)
  const [sse1, sse2] = await Promise.all([
    f.gemini("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
      body: sharedBody,
      headers: sessionHeaders,
    }),
    (async () => {
      await new Promise((r) => setTimeout(r, 10));
      return f.gemini("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
        body: sharedBody,
        headers: sessionHeaders,
      });
    })(),
  ]);
  assert.equal(sse1.status, 200);
  assert.equal(sse2.status, 200);
  assert.equal(sse1.headers.get("x-gemini-request-resumed"), "false");
  assert.equal(sse2.headers.get("x-gemini-request-resumed"), "true");
  const sseText1 = parseSseFrames(await sse1.text()).map((e) => e.candidates[0].content.parts[0]?.text ?? "").join("");
  const sseText2 = parseSseFrames(await sse2.text()).map((e) => e.candidates[0].content.parts[0]?.text ?? "").join("");
  assert.equal(sseText1, "Turn#1 mode=3");
  assert.equal(sseText2, "Turn#1 mode=3");
  assert.equal(f.seen.length, 1);

  // 2. Same session + same body with DIFFERENT stream format (JSON-array vs SSE) MUST NOT collide!
  const [sseNew, jsonArrNew] = await Promise.all([
    f.gemini("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
      body: sharedBody,
      headers: { "X-Session-ID": "gemini-resumption-format-iso" },
    }),
    f.gemini("/v1beta/models/gemini-neon:streamGenerateContent", {
      body: sharedBody,
      headers: { "X-Session-ID": "gemini-resumption-format-iso" },
    }),
  ]);
  assert.equal(sseNew.status, 200);
  assert.equal(jsonArrNew.status, 200);
  assert.equal(sseNew.headers.get("x-gemini-request-resumed"), "false");
  assert.equal(jsonArrNew.headers.get("x-gemini-request-resumed"), "false");
  assert.ok(parseSseFrames(await sseNew.text()).length >= 1);
  assert.equal(Array.isArray(JSON.parse(await jsonArrNew.text())), true);
  assert.equal(f.seen.length, 3);

  // 3. Same session + same body with DIFFERENT model (gemini-neon vs gemini-hydrogen) MUST NOT collide!
  const [neonRes, hydroRes] = await Promise.all([
    f.gemini("/v1beta/models/gemini-neon:generateContent", {
      body: sharedBody,
      headers: { "X-Session-ID": "gemini-resumption-model-iso" },
    }),
    f.gemini("/v1beta/models/gemini-hydrogen:generateContent", {
      body: sharedBody,
      headers: { "X-Session-ID": "gemini-resumption-model-iso" },
    }),
  ]);
  assert.equal(neonRes.status, 200);
  assert.equal(hydroRes.status, 200);
  assert.equal(neonRes.headers.get("x-gemini-request-resumed"), "false");
  assert.equal(hydroRes.headers.get("x-gemini-request-resumed"), "false");
  const neonJson = await neonRes.json();
  const hydroJson = await hydroRes.json();
  assert.equal(neonJson.modelVersion, "gemini-neon");
  assert.equal(hydroJson.modelVersion, "gemini-hydrogen");
  assert.match(neonJson.candidates[0].content.parts[0].text, /mode=3/);
  assert.match(hydroJson.candidates[0].content.parts[0].text, /mode=1/);
  assert.equal(f.seen.length, 5);
});

// ---------------------------------------------------------------------------
// 13. Zero-Dependency examples/gemini-client.mjs Smoke Against Real Offline Gateway
// ---------------------------------------------------------------------------

test("examples/gemini-client.mjs all runs cleanly end-to-end against real offline gateway", async (t) => {
  const f = await fixture({
    turns: ["Example unary hello", "Example streamed hello"],
  });
  t.after(f.close);

  const result = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, ["examples/gemini-client.mjs", "all"], {
      env: {
        ...process.env,
        GEMINI_GATEWAY_URL: f.base,
        GEMINI_GATEWAY_API_KEY: f.key.key,
      },
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => { stdout += chunk; });
    child.stderr.on("data", (chunk) => { stderr += chunk; });
    const timer = setTimeout(() => child.kill(), 15000);
    child.on("error", reject);
    child.on("exit", (code) => {
      clearTimeout(timer);
      resolve({ code, stdout, stderr });
    });
  });

  assert.equal(result.code, 0, `gemini-client.mjs exited ${result.code}: ${result.stderr}`);
  assert.match(result.stdout, /models\/gemini-neon/);
  assert.match(result.stdout, /Estimated tokens \(estimated\):/);
  assert.match(result.stdout, /Example unary hello/);
  assert.match(result.stdout, /Example streamed hello/);
});

// ---------------------------------------------------------------------------
// 14. Prefix Cache Hit (cachedContentTokenCount), 429 Busy, 415/400 Malformed Body, Non-Admin Host
// ---------------------------------------------------------------------------

test("Gemini routes integrate with ContinuationCache (cachedContentTokenCount), busy 429, malformed body errors, and non-admin Host", async (t) => {
  const contHandleBytes = Buffer.from("synthetic-cont-handle-bytes", "utf8");
  const contFrame = {
    type: "frame",
    bytes: m(
      1014,
      m(1, Buffer.concat([strField(1, "conv_gemini_cache_1"), m(2, contHandleBytes)])),
    ),
  };
  let holdRelease;
  let holdStarted;
  const holdGate = new Promise((r) => { holdRelease = r; });
  const enteredGate = new Promise((r) => { holdStarted = r; });
  let holdNext = false;

  const f = await createCustomGateway(t, {
    settingsPatch: { prefixCacheEnabled: true, maxConcurrent: 1 },
    openTurn: (_token, options) => ({
      cancel() {},
      events: (async function* () {
        if (holdNext) {
          holdNext = false;
          holdStarted();
          await holdGate;
        }
        yield contFrame;
        yield makeTextFrame({
          text: options.continuation ? "Delta cached reply" : "Seeded first reply",
        });
        yield END_OK;
      })(),
    }),
  });

  // 1. Multi-turn prefix cache seed -> hit with cachedContentTokenCount > 0
  const turn1Body = {
    contents: [{ role: "user", parts: [{ text: "Remember secret code ALPHA-12345 " + "padding ".repeat(60) }] }],
  };
  const r1 = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: turn1Body,
    headers: { "X-Session-ID": "gemini-cache-sess" },
  });
  assert.equal(r1.status, 200);
  assert.equal(r1.headers.get("x-gemini-prefix-cache"), "seed");
  const j1 = await r1.json();
  assert.equal(j1.candidates[0].content.parts[0].text, "Seeded first reply");

  const r2 = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: {
      contents: [
        ...turn1Body.contents,
        { role: "model", parts: [{ text: "Seeded first reply" }] },
        { role: "user", parts: [{ text: "What was the code?" }] },
      ],
    },
    headers: { "X-Session-ID": "gemini-cache-sess" },
  });
  assert.equal(r2.status, 200);
  assert.equal(r2.headers.get("x-gemini-prefix-cache"), "hit");
  const j2 = await r2.json();
  assert.equal(j2.candidates[0].content.parts[0].text, "Delta cached reply");
  assert.ok(j2.usageMetadata.cachedContentTokenCount > 0);
  assert.ok(f.seen[1].continuation, "second turn should use continuation handle");

  // 2. Non-admin valid Host header is allowed on /v1beta/* (isApiRoute)
  const hostRes = await fetch(f.base + "/v1beta/models", {
    headers: { Host: "gateway.example.internal:18989", "x-goog-api-key": f.key.key },
  });
  assert.equal(hostRes.status, 200);

  // 3. 415 Content-Type & 400 invalid JSON / non-object JSON return Google error envelope
  const ctRes = await fetch(f.base + "/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    headers: { "Content-Type": "text/plain", "x-goog-api-key": f.key.key },
    body: "hello",
  });
  assert.equal(ctRes.status, 415);
  const ctErr = await ctRes.json();
  assert.equal(ctErr.error.code, 415);
  assert.equal(ctErr.error.status, "INVALID_ARGUMENT");
  assert.equal(ctErr.error.details[0].reason, "JSON_CONTENT_TYPE_REQUIRED");

  const badJsonRes = await fetch(f.base + "/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    headers: { "Content-Type": "application/json", "x-goog-api-key": f.key.key },
    body: "{not-json",
  });
  assert.equal(badJsonRes.status, 400);
  assert.equal((await badJsonRes.json()).error.details[0].reason, "INVALID_JSON");

  const arrBodyRes = await fetch(f.base + "/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    headers: { "Content-Type": "application/json", "x-goog-api-key": f.key.key },
    body: "[]",
  });
  assert.equal(arrBodyRes.status, 400);
  assert.equal((await arrBodyRes.json()).error.details[0].reason, "INVALID_REQUEST");

  // 4. Concurrency overflow (maxConcurrent: 1, queue disabled) -> 429 RESOURCE_EXHAUSTED
  holdNext = true;
  const inflight = f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: { contents: [{ role: "user", parts: [{ text: "Hold slot" }] }] },
  });
  await enteredGate;
  const busyRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: { contents: [{ role: "user", parts: [{ text: "Overflow" }] }] },
  });
  assert.equal(busyRes.status, 429);
  const busyErr = await busyRes.json();
  assert.equal(busyErr.error.code, 429);
  assert.equal(busyErr.error.status, "RESOURCE_EXHAUSTED");
  assert.equal(busyErr.error.details[0].reason, "GATEWAY_BUSY");
  holdRelease();
  assert.equal((await inflight).status, 200);
});

test("Gemini GenAI multi-turn tool calling hits prefix cache across ID-less replay, rewritten IDs, trimmed prose, and permuted functionResponse keys", async (t) => {
  const contHandleBytes = Buffer.from("gemini-tool-cont-handle", "utf8");
  const contFrame = {
    type: "frame",
    bytes: m(
      1014,
      m(1, Buffer.concat([strField(1, "conv_gemini_tool_cache_1"), m(2, contHandleBytes)])),
    ),
  };

  let turn = 0;
  const f = await createCustomGateway(t, {
    settingsPatch: { prefixCacheEnabled: true },
    openTurn: (_token, options) => {
      turn++;
      const n = turn;
      return {
        cancel() {},
        events: (async function* () {
          yield contFrame;
          if (n === 1) {
            const text = [
              "Checking weather and time.",
              "",
              "```tool_call",
              '{"name":"get_weather","arguments":{"city":"Tokyo","unit":"c"}}',
              "```",
              "```tool_call",
              '{"name":"get_time","arguments":{"tz":"Asia/Tokyo"}}',
              "```",
              "",
            ].join("\n");
            yield makeTextFrame({ text });
          } else if (n === 2) {
            assert.ok(options.continuation, "turn 2 must reuse continuation handle");
            const text = [
              "```tool_call",
              '{"name":"get_weather","arguments":{"city":"Osaka","unit":"c"}}',
              "```",
            ].join("\n");
            yield makeTextFrame({ text });
          } else {
            assert.ok(options.continuation, "turn 3 must reuse continuation handle");
            yield makeTextFrame({ text: "Tokyo 22C and Osaka 24C." });
          }
          yield END_OK;
        })(),
      };
    },
  });

  const toolsA = [
    {
      functionDeclarations: [
        {
          name: "get_weather",
          description: "Get weather",
          parameters: {
            type: "OBJECT",
            properties: {
              city: { type: "STRING" },
              unit: { type: "STRING" },
            },
            required: ["city"],
          },
        },
        {
          name: "get_time",
          description: "Get time",
          parameters: {
            type: "OBJECT",
            properties: { tz: { type: "STRING" } },
            required: ["tz"],
          },
        },
      ],
    },
  ];
  const toolsB = [
    {
      functionDeclarations: [
        {
          name: "get_weather",
          description: "Get weather",
          parameters: {
            type: "OBJECT",
            properties: {
              unit: { type: "STRING" },
              city: { type: "STRING" },
            },
            required: ["city"],
          },
        },
        {
          name: "get_time",
          description: "Get time",
          parameters: {
            type: "OBJECT",
            properties: { tz: { type: "STRING" } },
            required: ["tz"],
          },
        },
      ],
    },
  ];

  const baseSystem = { parts: [{ text: "Long system prompt: " + "S".repeat(1200) }] };

  // Turn 1: seed via SSE streaming with prose + 2 parallel tool calls
  const r1 = await f.gemini("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    body: {
      systemInstruction: baseSystem,
      tools: toolsA,
      contents: [{ role: "user", parts: [{ text: "Check Tokyo weather and time" }] }],
    },
  });
  assert.equal(r1.status, 200);
  assert.equal(r1.headers.get("x-gemini-prefix-cache"), "seed");
  const sse1 = await r1.text();
  assert.match(sse1, /"functionCall"/);
  assert.equal(f.app.overview().requests[0].prefixCache, "seed");

  // Turn 2: Gemini client replays Turn 1 WITHOUT functionCall.id, trims trailing newlines on prose,
  // and passes functionResponse objects with non-alphabetical keys -> MUST HIT!
  const r2 = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: {
      systemInstruction: baseSystem,
      tools: toolsB,
      contents: [
        { role: "user", parts: [{ text: "Check Tokyo weather and time" }] },
        {
          role: "model",
          parts: [
            { text: "Checking weather and time." },
            { functionCall: { name: "get_weather", args: { unit: "c", city: "Tokyo" } } },
            { functionCall: { name: "get_time", args: { tz: "Asia/Tokyo" } } },
          ],
        },
        {
          role: "user",
          parts: [
            { functionResponse: { name: "get_weather", response: { z_note: "sunny", temp_c: 22, a_ok: true } } },
            { functionResponse: { name: "get_time", response: { zone: "JST", clock: "15:00" } } },
          ],
        },
      ],
    },
  });
  assert.equal(r2.status, 200);
  assert.equal(r2.headers.get("x-gemini-prefix-cache"), "hit");
  const j2 = await r2.json();
  assert.ok(j2.usageMetadata.cachedContentTokenCount > 200);
  assert.equal(j2.candidates[0].content.parts[0].functionCall.name, "get_weather");
  assert.equal(f.app.overview().requests[0].prefixCache, "hit");

  // Turn 3: client rewrites Turn 2's call ID to client-internal ID ("oneharness_call_99")
  // AND permutes Turn 1's functionResponse.response object key order -> MUST STILL HIT!
  const r3 = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: {
      systemInstruction: baseSystem,
      tools: toolsA,
      contents: [
        { role: "user", parts: [{ text: "Check Tokyo weather and time" }] },
        {
          role: "model",
          parts: [
            { text: "Checking weather and time." },
            { functionCall: { name: "get_weather", args: { city: "Tokyo", unit: "c" } } },
            { functionCall: { name: "get_time", args: { tz: "Asia/Tokyo" } } },
          ],
        },
        {
          role: "user",
          parts: [
            { functionResponse: { name: "get_weather", response: { a_ok: true, temp_c: 22, z_note: "sunny" } } },
            { functionResponse: { name: "get_time", response: { clock: "15:00", zone: "JST" } } },
          ],
        },
        {
          role: "model",
          parts: [
            { functionCall: { id: "oneharness_call_99", name: "get_weather", args: { city: "Osaka", unit: "c" } } },
          ],
        },
        {
          role: "user",
          parts: [
            { functionResponse: { id: "oneharness_call_99", name: "get_weather", response: { temp_c: 24 } } },
          ],
        },
      ],
    },
  });
  assert.equal(r3.status, 200);
  assert.equal(r3.headers.get("x-gemini-prefix-cache"), "hit");
  const j3 = await r3.json();
  assert.equal(j3.candidates[0].content.parts[0].text, "Tokyo 22C and Osaka 24C.");
  assert.ok(j3.usageMetadata.cachedContentTokenCount > 200);
  assert.equal(f.app.overview().prefixCache.hits, 2);
  assert.equal(f.app.overview().prefixCache.misses, 0);
});

test("Gemini GenAI supports spreadsheets/Office/text/code/BMP inlineData, ignores official Part & FunctionResponsePart metadata, and keeps unsupported payloads fail-closed", async (t) => {
  const uploadedMimes = [];
  const replies = [
    "Read spreadsheet and docs ok.",
    "FunctionResponse spreadsheet ok.",
    "Search with filter ok.",
  ];
  const f = await createCustomGateway(t, {
    openTurn: () => ({
      cancel() {},
      events: (async function* () {
        yield makeTextFrame({ text: replies.shift() || "ok" });
        yield END_OK;
      })(),
    }),
    uploadImages: async (_token, items) => {
      uploadedMimes.push(items.map((i) => i.mimeType));
      return items.map((i, idx) => ({ mimeType: i.mimeType, blobId: `blob_doc_${idx}` }));
    },
  });

  const validZipB64 = Buffer.concat([
    Buffer.from([0x50, 0x4b, 0x03, 0x04]),
    Buffer.alloc(42, 0x20),
    Buffer.from([0x50, 0x4b, 0x05, 0x06]),
    Buffer.alloc(18, 0),
  ]).toString("base64");
  const csvB64 = Buffer.from("a,b\n1,2\n").toString("base64");
  const rtfB64 = Buffer.from("{\\rtf1\\ansi Hi}").toString("base64");
  const jsB64 = Buffer.from("export const x = 1;\n").toString("base64");
  const bmpBuf = Buffer.alloc(54 + 16);
  bmpBuf.write("BM", 0, "ascii");
  bmpBuf.writeUInt32LE(bmpBuf.length, 2);
  bmpBuf.writeUInt32LE(54, 10);
  bmpBuf.writeUInt32LE(40, 14);
  bmpBuf.writeInt32LE(2, 18);
  bmpBuf.writeInt32LE(2, 22);
  bmpBuf.writeUInt16LE(1, 26);
  bmpBuf.writeUInt16LE(24, 28);

  // 1. All official non-payload Part metadata fields + verified spreadsheet/Office/text/BMP attachments
  const r1 = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: {
      systemInstruction: {
        parts: [{ text: "Be concise.", partMetadata: { source: "sys" } }],
      },
      contents: [
        {
          role: "user",
          parts: [
            { text: "Analyze attachments", partMetadata: { origin: "chat" }, speechMetadata: { voice: "default" } },
            {
              inlineData: {
                mimeType: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                data: validZipB64,
                displayName: "budget.xlsx",
              },
              spreadsheetMetadata: { sheetIndex: 1, visibleCells: "A1:D10", contentLayers: ["DATA", "FORMULAS"] },
            },
            {
              inlineData: { mimeType: "text/csv; charset=utf-8", data: csvB64 },
              spreadsheetMetadata: {},
            },
            {
              inlineData: {
                mimeType: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                data: validZipB64,
              },
              documentMetadata: { pageCount: 1 },
            },
            {
              inlineData: { mimeType: "text/rtf", data: rtfB64 },
              mediaResolution: { level: "MEDIA_RESOLUTION_MEDIUM" },
            },
            {
              inlineData: { mimeType: "application/javascript", data: jsB64 },
              audioMetadata: null,
            },
            {
              inlineData: { mimeType: "image/bmp", data: bmpBuf.toString("base64") },
              mediaProcessing: "DEFAULT",
            },
          ],
        },
      ],
    },
  });
  assert.equal(r1.status, 200);
  const ignored1 = r1.headers.get("x-gemini-ignored-parameters") || "";
  for (const k of ["partMetadata", "speechMetadata", "spreadsheetMetadata", "documentMetadata", "mediaResolution", "mediaProcessing"]) {
    assert.ok(ignored1.includes(k), `expected "${k}" in X-Gemini-Ignored-Parameters: ${ignored1}`);
  }
  assert.deepEqual(uploadedMimes[0], [
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "text/csv",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/rtf",
    "text/javascript",
    "image/bmp",
  ]);

  // 2. FunctionResponsePart with spreadsheetMetadata + CSV attachment + functionCall.willContinue
  const r2 = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: {
      tools: [{
        functionDeclarations: [{
          name: "export_sheet",
          parameters: { type: "OBJECT", properties: {} },
        }],
      }],
      contents: [
        { role: "user", parts: [{ text: "Export data" }] },
        { role: "model", parts: [{ functionCall: { id: "fc_1", name: "export_sheet", args: {}, willContinue: false } }] },
        {
          role: "user",
          parts: [{
            functionResponse: {
              id: "fc_1",
              name: "export_sheet",
              response: { ok: true },
              parts: [{
                inlineData: { mimeType: "text/csv", data: csvB64 },
                spreadsheetMetadata: { sheetIndex: 1 },
              }],
            },
          }],
        },
      ],
    },
  });
  assert.equal(r2.status, 200);
  const ignored2 = r2.headers.get("x-gemini-ignored-parameters") || "";
  assert.ok(ignored2.includes("willContinue"));
  assert.ok(ignored2.includes("spreadsheetMetadata"));

  // 3. googleSearch with optional sub-config (timeRangeFilter) accepted & recorded as ignored
  const r3 = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: {
      tools: [{ googleSearch: { timeRangeFilter: { startTime: "2026-01-01T00:00:00Z" } } }],
      contents: [{ role: "user", parts: [{ text: "Latest news" }] }],
    },
  });
  assert.equal(r3.status, 200);
  assert.ok((r3.headers.get("x-gemini-ignored-parameters") || "").includes("timeRangeFilter"));

  // 4. Unsupported content payloads & image/svg+xml & unknown Part keys still fail closed 400
  const svgRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
    body: {
      contents: [{
        role: "user",
        parts: [{ inlineData: { mimeType: "image/svg+xml", data: Buffer.from("<svg/>").toString("base64") } }],
      }],
    },
  });
  assert.equal(svgRes.status, 400);
  assert.equal((await svgRes.json()).error.details[0].reason, "UNSUPPORTED_MEDIA_FORMAT");

  for (const badPart of [
    { toolCall: { name: "x" } },
    { toolResponse: { name: "x" } },
    { executableCode: { language: "PYTHON", code: "1+1" } },
    { codeExecutionResult: { outcome: "OUTCOME_OK", output: "2" } },
  ]) {
    const badRes = await f.gemini("/v1beta/models/gemini-neon:generateContent", {
      body: { contents: [{ role: "user", parts: [badPart] }] },
    });
    assert.equal(badRes.status, 400);
    assert.equal((await badRes.json()).error.details[0].reason, "UNSUPPORTED_CONTENT_TYPE");
  }
});
