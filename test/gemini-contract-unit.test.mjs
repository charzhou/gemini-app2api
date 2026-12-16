import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import {
  isGeminiPath,
  parseGeminiRoute,
  geminiErrorPayload,
  geminiErrorStatus,
  listGeminiModels,
  getGeminiModel,
  normalizeGeminiGenerateRequest,
  normalizeGeminiCountTokensRequest,
} from '../src/gateway/gemini-contract.mjs';
import {
  createGeminiResponseDelivery,
  buildGeminiImageResponse,
  writeGeminiImageResponse,
} from '../src/gateway/gemini-delivery.mjs';
import { jsCrc32 } from '../src/image-input.mjs';
import { CANONICAL_BUILT, CANONICAL_PROMPT_CHARS, CANONICAL_IMAGE_COUNT } from '../src/openai-contract.mjs';
import { TOKENS_PER_IMAGE } from '../src/openai-usage.mjs';
import { validateOutputValue } from '../src/prompt-tool-schema.mjs';
import { buildContinuationPlan } from '../src/gateway/continuation-cache.mjs';

// ---------------------------------------------------------------------------
// Minimal valid binary fixtures (PNG, WAV, MP4, PDF) for real validator tests
// ---------------------------------------------------------------------------

function makeValidPng() {
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const chunk = (type, data) => {
    const typeBuf = Buffer.from(type, 'latin1');
    const lenBuf = Buffer.alloc(4);
    lenBuf.writeUInt32BE(data.length, 0);
    const crcBuf = Buffer.alloc(4);
    crcBuf.writeUInt32BE(jsCrc32(Buffer.concat([typeBuf, data])), 0);
    return Buffer.concat([lenBuf, typeBuf, data, crcBuf]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(1, 0);
  ihdr.writeUInt32BE(1, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // RGB
  const idat = Buffer.from([0x78, 0x9c, 0x63, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01]);
  return Buffer.concat([sig, chunk('IHDR', ihdr), chunk('IDAT', idat), chunk('IEND', Buffer.alloc(0))]);
}

function makeValidWav() {
  const buf = Buffer.alloc(48);
  buf.write('RIFF', 0, 'latin1');
  buf.writeUInt32LE(40, 4);
  buf.write('WAVE', 8, 'latin1');
  buf.write('fmt ', 12, 'latin1');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20); // PCM
  buf.writeUInt16LE(1, 22); // mono
  buf.writeUInt32LE(8000, 24);
  buf.writeUInt32LE(8000, 28);
  buf.writeUInt16LE(1, 32);
  buf.writeUInt16LE(8, 34);
  buf.write('data', 36, 'latin1');
  buf.writeUInt32LE(4, 40);
  return buf;
}

function makeValidMp4() {
  const buf = Buffer.alloc(24);
  buf.writeUInt32BE(24, 0);
  buf.write('ftyp', 4, 'latin1');
  buf.write('isom', 8, 'latin1');
  return buf;
}

function makeValidPdf() {
  return Buffer.from('%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n', 'latin1');
}

const PNG_B64 = makeValidPng().toString('base64');
const WAV_B64 = makeValidWav().toString('base64');
const MP4_B64 = makeValidMp4().toString('base64');
const PDF_B64 = makeValidPdf().toString('base64');

class MockRes extends EventEmitter {
  status = null;
  headers = {};
  headersSent = false;
  destroyed = false;
  writableEnded = false;
  writableNeedDrain = false;
  chunks = [];
  keepalives = [];
  removedHeaders = [];

  writeHead(status, headers = {}) {
    this.status = status;
    this.headers = { ...this.headers, ...headers };
    this.headersSent = true;
  }
  setHeader(k, v) {
    this.headers[k] = v;
  }
  removeHeader(k) {
    this.removedHeaders.push(k);
    delete this.headers[k];
  }
  flushHeaders() {}
  write(chunk) {
    this.chunks.push(String(chunk));
    return true;
  }
  writeKeepalive(chunk) {
    this.keepalives.push(String(chunk));
    this.chunks.push(String(chunk));
  }
  end(chunk) {
    if (chunk !== undefined) this.write(chunk);
    this.writableEnded = true;
  }
  text() {
    return this.chunks.join('');
  }
  ssePayloads() {
    const lines = this.text().split('\n');
    const out = [];
    for (const line of lines) {
      if (line.startsWith('data: ')) {
        out.push(JSON.parse(line.slice(6)));
      }
    }
    return out;
  }
}

const failWith = (fn, code, status = 400) =>
  assert.throws(fn, (err) => err?.code === code && err?.status === status);

// ---------------------------------------------------------------------------
// 1. isGeminiPath & parseGeminiRoute
// ---------------------------------------------------------------------------

test('isGeminiPath distinguishes Gemini routes from OpenAI /v1/models and other /v1/* routes', () => {
  assert.equal(isGeminiPath('/v1/models'), false);
  assert.equal(isGeminiPath('/v1/chat/completions'), false);
  assert.equal(isGeminiPath('/v1/responses'), false);
  assert.equal(isGeminiPath('/v1/images/generations'), false);
  assert.equal(isGeminiPath('/v1/music/generations'), false);
  assert.equal(isGeminiPath('/v1/videos/generations'), false);
  assert.equal(isGeminiPath('/mcp'), false);
  assert.equal(isGeminiPath('/admin/api/health'), false);

  assert.equal(isGeminiPath('/v1beta'), true);
  assert.equal(isGeminiPath('/v1beta/models'), true);
  assert.equal(isGeminiPath('/v1beta/models/gemini-neon'), true);
  assert.equal(isGeminiPath('/v1beta/models/gemini-neon:generateContent'), true);
  assert.equal(isGeminiPath('/v1/models/gemini-neon'), true);
  assert.equal(isGeminiPath('/v1/models/gemini-neon:generateContent'), true);
  assert.equal(isGeminiPath('/v1/models/gemini-neon:streamGenerateContent'), true);
  assert.equal(isGeminiPath('/v1/models/gemini-neon:countTokens'), true);
  assert.equal(isGeminiPath('/v1beta/files'), true);
});

test('parseGeminiRoute matches all documented v1beta and v1 endpoints and leaves OpenAI routes null', () => {
  for (const [method, path] of [
    ['GET', '/v1/models'],
    ['POST', '/v1/chat/completions'],
    ['POST', '/v1/responses'],
    ['POST', '/v1/images/generations'],
    ['POST', '/v1/music/generations'],
    ['POST', '/v1/videos/generations'],
  ]) {
    assert.equal(parseGeminiRoute(method, path, new URL(`http://127.0.0.1${path}`)), null);
  }

  // GET /v1beta/models with pagination & key
  const listUrl = new URL('http://127.0.0.1/v1beta/models?pageSize=2&pageToken=tok&key=gsk_test');
  assert.deepEqual(parseGeminiRoute('GET', '/v1beta/models', listUrl), {
    apiVersion: 'v1beta',
    action: 'listModels',
    model: null,
    templatePath: '/v1beta/models',
    streamFormat: null,
    pageSize: 2,
    pageToken: 'tok',
  });

  // GET /v1beta/models/{model} & /v1/models/{model}
  for (const ver of ['v1beta', 'v1']) {
    const p = `/${ver}/models/gemini-neon`;
    assert.deepEqual(parseGeminiRoute('GET', p, new URL(`http://127.0.0.1${p}`)), {
      apiVersion: ver,
      action: 'getModel',
      model: 'gemini-neon',
      templatePath: `/${ver}/models/:get`,
      streamFormat: null,
    });
  }

  // POST :generateContent, :countTokens, :streamGenerateContent (SSE & JSON-array)
  for (const ver of ['v1beta', 'v1']) {
    const genPath = `/${ver}/models/gemini-neon:generateContent`;
    assert.deepEqual(parseGeminiRoute('POST', genPath, new URL(`http://127.0.0.1${genPath}`)), {
      apiVersion: ver,
      action: 'generateContent',
      model: 'gemini-neon',
      templatePath: `/${ver}/models/:generateContent`,
      streamFormat: null,
    });

    const ctPath = `/${ver}/models/gemini-neon:countTokens`;
    assert.deepEqual(parseGeminiRoute('POST', ctPath, new URL(`http://127.0.0.1${ctPath}`)), {
      apiVersion: ver,
      action: 'countTokens',
      model: 'gemini-neon',
      templatePath: `/${ver}/models/:countTokens`,
      streamFormat: null,
    });

    const streamPath = `/${ver}/models/gemini-neon:streamGenerateContent`;
    assert.deepEqual(parseGeminiRoute('POST', streamPath, new URL(`http://127.0.0.1${streamPath}?alt=sse&key=gsk_x`)), {
      apiVersion: ver,
      action: 'streamGenerateContent',
      model: 'gemini-neon',
      templatePath: `/${ver}/models/:streamGenerateContent`,
      streamFormat: 'sse',
    });
    assert.deepEqual(parseGeminiRoute('POST', streamPath, new URL(`http://127.0.0.1${streamPath}`)), {
      apiVersion: ver,
      action: 'streamGenerateContent',
      model: 'gemini-neon',
      templatePath: `/${ver}/models/:streamGenerateContent`,
      streamFormat: 'json',
    });
  }

  // Percent-encoded colon `%3A`
  const encodedPath = '/v1beta/models/gemini-neon%3AgenerateContent';
  assert.equal(
    parseGeminiRoute('POST', encodedPath, new URL(`http://127.0.0.1${encodedPath}`)).action,
    'generateContent',
  );
});

test('parseGeminiRoute enforces strict query allowlists, rejects duplicates without leaking secrets, and marks unsupported paths', () => {
  // Invalid alt value
  failWith(
    () => parseGeminiRoute('POST', '/v1beta/models/gemini-neon:streamGenerateContent', new URL('http://127.0.0.1/v1beta/models/gemini-neon:streamGenerateContent?alt=json')),
    'UNSUPPORTED_QUERY_PARAMETER',
    400,
  );
  // alt on non-streaming route
  failWith(
    () => parseGeminiRoute('POST', '/v1beta/models/gemini-neon:generateContent', new URL('http://127.0.0.1/v1beta/models/gemini-neon:generateContent?alt=sse')),
    'UNSUPPORTED_QUERY_PARAMETER',
    400,
  );
  // pageSize on non-list route
  failWith(
    () => parseGeminiRoute('GET', '/v1beta/models/gemini-neon', new URL('http://127.0.0.1/v1beta/models/gemini-neon?pageSize=5')),
    'UNSUPPORTED_QUERY_PARAMETER',
    400,
  );
  // Duplicate ?key= and unknown param must NEVER leak secret values
  assert.throws(
    () => parseGeminiRoute('POST', '/v1beta/models/gemini-neon:generateContent', new URL('http://127.0.0.1/v1beta/models/gemini-neon:generateContent?key=gsk_secret_1&key=gsk_secret_2')),
    (err) => {
      assert.equal(err.status, 400);
      assert.equal(err.code, 'UNSUPPORTED_QUERY_PARAMETER');
      const payload = JSON.stringify(geminiErrorPayload(err));
      assert.equal(payload.includes('gsk_secret'), false);
      return true;
    },
  );
  assert.throws(
    () => parseGeminiRoute('GET', '/v1beta/models', new URL('http://127.0.0.1/v1beta/models?evil=top_secret_val')),
    (err) => {
      assert.equal(err.status, 400);
      assert.equal(err.code, 'UNSUPPORTED_QUERY_PARAMETER');
      assert.equal(JSON.stringify(geminiErrorPayload(err)).includes('top_secret_val'), false);
      return true;
    },
  );

  // Unsupported paths & actions
  for (const [method, path, ver] of [
    ['GET', '/v1beta/files', 'v1beta'],
    ['POST', '/v1beta/interactions', 'v1beta'],
    ['POST', '/v1beta/models/gemini-neon:predict', 'v1beta'],
    ['POST', '/v1/models/gemini-neon:predictLongRunning', 'v1'],
    ['POST', '/v1beta/models/models/gemini-neon:generateContent', 'v1beta'],
    ['POST', '/v1beta/models', 'v1beta'],
    ['GET', '/v1beta/models/gemini-neon:generateContent', 'v1beta'],
  ]) {
    const parsed = parseGeminiRoute(method, path, new URL(`http://127.0.0.1${path}`));
    assert.equal(parsed.action, 'unsupported');
    assert.equal(parsed.templatePath, `/${ver}/[unsupported]`);
  }
});

// ---------------------------------------------------------------------------
// 2. Google REST Error Envelope & Status Mapping
// ---------------------------------------------------------------------------

test('geminiErrorPayload and geminiErrorStatus map HTTP statuses to Google gRPC statuses and redact secrets', () => {
  const expectedMappings = [
    [400, 'INVALID_ARGUMENT'],
    [401, 'UNAUTHENTICATED'],
    [403, 'PERMISSION_DENIED'],
    [404, 'NOT_FOUND'],
    [409, 'ABORTED'],
    [413, 'INVALID_ARGUMENT'],
    [415, 'INVALID_ARGUMENT'],
    [422, 'FAILED_PRECONDITION'],
    [429, 'RESOURCE_EXHAUSTED'],
    [500, 'INTERNAL'],
    [502, 'UNAVAILABLE'],
    [503, 'UNAVAILABLE'],
    [504, 'DEADLINE_EXCEEDED'],
  ];

  for (const [httpStatus, grpcStatus] of expectedMappings) {
    const err = Object.assign(new Error('internal secret gsk_leak_12345\n    at secret.js:1'), {
      status: httpStatus,
      code: 'TEST_CODE',
    });
    assert.equal(geminiErrorStatus(err), httpStatus);
    const body = geminiErrorPayload(err);
    assert.equal(body.error.code, httpStatus);
    assert.equal(body.error.status, grpcStatus);
    assert.equal(body.error.details[0]['@type'], 'type.googleapis.com/google.rpc.ErrorInfo');
    assert.equal(body.error.details[0].reason, 'TEST_CODE');
    assert.equal(body.error.details[0].domain, 'gemini-app2api');
    assert.equal(body.error.message.includes('gsk_leak'), false);
    assert.equal(body.error.message.includes('secret.js'), false);
  }

  // Secret in publicMessage is also stripped
  const leakyErr = Object.assign(new Error('raw'), {
    status: 400,
    code: 'INVALID_REQUEST',
    publicMessage: 'Bad key gsk_should_never_leak',
  });
  assert.equal(geminiErrorPayload(leakyErr).error.message.includes('gsk_should_never_leak'), false);

  // Terminal GENERATION_FAILED maps cleanly to 422 FAILED_PRECONDITION
  const termErr = Object.assign(new Error('failed'), {
    status: 422,
    code: 'GENERATION_FAILED',
    terminalNoOutput: true,
    upstreamCode: 'NATIVE_STREAM_CLOSED_EARLY',
    upstreamStatus: 502,
  });
  const termPayload = geminiErrorPayload(termErr);
  assert.equal(termPayload.error.code, 422);
  assert.equal(termPayload.error.status, 'FAILED_PRECONDITION');
  assert.equal(termPayload.error.details[0].reason, 'GENERATION_FAILED');
  assert.equal(termPayload.error.details[0].metadata.upstreamCode, 'NATIVE_STREAM_CLOSED_EARLY');
});

// ---------------------------------------------------------------------------
// 3. Model Registry (listGeminiModels & getGeminiModel)
// ---------------------------------------------------------------------------

test('listGeminiModels & getGeminiModel expose honest models, alias gemini-argon, paginate, and reject unknown models 404', () => {
  const all = listGeminiModels();
  assert.deepEqual(
    all.models.map((m) => m.name),
    [
      'models/gemini-neon',
      'models/gemini-carbon',
      'models/gemini-hydrogen',
      'models/gemini-flash-lite',
      'models/nano-banana',
      'models/nano-banana-3',
    ],
  );
  assert.equal(all.nextPageToken, undefined);

  const neon = all.models[0];
  assert.equal(neon.baseModelId, 'gemini-neon');
  assert.equal(neon.inputTokenLimit, 512000);
  assert.equal(neon.outputTokenLimit, 65536);
  assert.equal(neon.thinking, true);
  assert.deepEqual(neon.supportedGenerationMethods, ['generateContent', 'countTokens']);

  const nano = all.models[4];
  assert.equal(nano.baseModelId, 'nano-banana');
  assert.deepEqual(nano.supportedGenerationMethods, ['generateContent']);

  // Pagination across pages
  const p1 = listGeminiModels({ pageSize: 2 });
  assert.equal(p1.models.length, 2);
  assert.ok(p1.nextPageToken);
  const p2 = listGeminiModels({ pageSize: 2, pageToken: p1.nextPageToken });
  assert.equal(p2.models.length, 2);
  assert.ok(p2.nextPageToken);
  const p3 = listGeminiModels({ pageSize: 2, pageToken: p2.nextPageToken });
  assert.equal(p3.models.length, 2);
  assert.equal(p3.nextPageToken, undefined);
  assert.deepEqual(
    [...p1.models, ...p2.models, ...p3.models].map((m) => m.name),
    all.models.map((m) => m.name),
  );

  // Invalid pagination
  failWith(() => listGeminiModels({ pageSize: 0 }), 'INVALID_PAGE_SIZE', 400);
  failWith(() => listGeminiModels({ pageSize: 1001 }), 'INVALID_PAGE_SIZE', 400);
  failWith(() => listGeminiModels({ pageToken: 'tampered_token' }), 'INVALID_PAGE_TOKEN', 400);

  // getGeminiModel stripping prefix + alias resolution
  assert.equal(getGeminiModel('gemini-neon').name, 'models/gemini-neon');
  assert.equal(getGeminiModel('models/gemini-neon').name, 'models/gemini-neon');
  assert.equal(getGeminiModel('gemini-argon').name, 'models/gemini-neon');
  assert.equal(getGeminiModel('models/gemini-argon').name, 'models/gemini-neon');
  assert.equal(getGeminiModel('nano-banana-3').name, 'models/nano-banana-3');

  // Double prefix / unknown / prototype keys -> 404 MODEL_NOT_FOUND
  for (const bad of ['models/models/gemini-neon', 'gemini-2.5-pro', 'gemini-auto', '__proto__', 'constructor', 'GEMINI-NEON', '']) {
    failWith(() => getGeminiModel(bad), 'MODEL_NOT_FOUND', 404);
  }
});

// ---------------------------------------------------------------------------
// 4. normalizeGeminiGenerateRequest: Case Normalization, Thinking, Advisory, Fail-Closed
// ---------------------------------------------------------------------------

test('normalizeGeminiGenerateRequest accepts camelCase & snake_case equivalently and rejects duplicate conflicts', () => {
  const camel = normalizeGeminiGenerateRequest(
    {
      systemInstruction: { parts: [{ text: 'Be concise.' }] },
      contents: [{ parts: [{ text: 'Hello' }] }], // role defaults to 'user'
      generationConfig: {
        thinkingConfig: { thinkingLevel: 'LOW', includeThoughts: true },
        temperature: 0.5,
        topP: 0.9,
        topK: 40,
        maxOutputTokens: 256,
        stopSequences: ['END'],
        presencePenalty: 0.1,
        frequencyPenalty: 0.2,
        seed: 42,
        candidateCount: 1,
      },
      safetySettings: [{ category: 'HARM_CATEGORY_HARASSMENT', threshold: 'BLOCK_NONE' }],
    },
    { modelParam: 'gemini-argon' },
  );

  const snake = normalizeGeminiGenerateRequest(
    {
      system_instruction: { parts: [{ text: 'Be concise.' }] },
      contents: [{ role: 'user', parts: [{ text: 'Hello' }] }],
      generation_config: {
        thinking_config: { thinking_level: 'low', include_thoughts: true },
        temperature: 0.5,
        top_p: 0.9,
        top_k: 40,
        max_output_tokens: 256,
        stop_sequences: ['END'],
        presence_penalty: 0.1,
        frequency_penalty: 0.2,
        seed: 42,
        candidate_count: 1,
      },
      safety_settings: [{ category: 'HARM_CATEGORY_HARASSMENT', threshold: 'BLOCK_NONE' }],
    },
    { modelParam: 'models/gemini-neon' },
  );

  assert.equal(camel.kind, 'chat');
  assert.equal(camel.model, 'gemini-neon');
  assert.equal(camel.canonical.thinking_level, 1);
  assert.deepEqual(camel.canonical.messages, [
    { role: 'system', content: 'Be concise.' },
    { role: 'user', content: 'Hello' },
  ]);
  assert.deepEqual(camel.ignoredTokenParameters, ['maxOutputTokens']);
  assert.deepEqual(camel.canonical.ignored_token_parameters, ['maxOutputTokens']);
  assert.ok(camel.ignoredParameters.includes('includeThoughts'));
  assert.ok(camel.ignoredParameters.includes('safetySettings'));
  assert.ok(camel.ignoredParameters.includes('temperature'));
  assert.deepEqual(snake.canonical.messages, camel.canonical.messages);
  assert.equal(snake.canonical.thinking_level, camel.canonical.thinking_level);
  assert.deepEqual(snake.ignoredTokenParameters, camel.ignoredTokenParameters);

  // Conflicting camel + snake duplicates on the same object -> 400 INVALID_REQUEST
  failWith(
    () =>
      normalizeGeminiGenerateRequest(
        {
          systemInstruction: { parts: [{ text: 'a' }] },
          system_instruction: { parts: [{ text: 'b' }] },
          contents: [{ parts: [{ text: 'hi' }] }],
        },
        { modelParam: 'gemini-neon' },
      ),
    'INVALID_REQUEST',
    400,
  );
  failWith(
    () =>
      normalizeGeminiGenerateRequest(
        {
          contents: [{ parts: [{ text: 'hi' }] }],
          generationConfig: { maxOutputTokens: 10, max_output_tokens: 10 },
        },
        { modelParam: 'gemini-neon' },
      ),
    'INVALID_REQUEST',
    400,
  );
  failWith(
    () =>
      normalizeGeminiGenerateRequest(
        {
          contents: [{ parts: [{ text: 'hi' }] }],
          generationConfig: { thinkingConfig: { thinkingLevel: 'LOW', thinking_level: 'LOW' } },
        },
        { modelParam: 'gemini-neon' },
      ),
    'INVALID_REQUEST',
    400,
  );
});

test('thinkingConfig maps thinkingLevel & thinkingBudget, rejects conflicts and invalid budgets, and fails closed on unsupported config keys', () => {
  const mk = (thinkingConfig) =>
    normalizeGeminiGenerateRequest(
      { contents: [{ parts: [{ text: 'hi' }] }], generationConfig: { thinkingConfig } },
      { modelParam: 'gemini-neon' },
    ).canonical.thinking_level;

  assert.equal(mk({ thinkingLevel: 'MINIMAL' }), 0);
  assert.equal(mk({ thinkingLevel: 'NONE' }), 0);
  assert.equal(mk({ thinkingLevel: 'LOW' }), 1);
  assert.equal(mk({ thinkingLevel: 'MEDIUM' }), 2);
  assert.equal(mk({ thinkingLevel: 'HIGH' }), 2);
  assert.equal(mk({ thinkingLevel: 'XHIGH' }), 2);
  assert.equal(mk({ thinkingLevel: 'THINKING_LEVEL_UNSPECIFIED' }), 2);

  assert.equal(mk({ thinkingBudget: 0 }), 0);
  assert.equal(mk({ thinkingBudget: -1 }), 2);
  assert.equal(mk({ thinkingBudget: 1 }), 1);
  assert.equal(mk({ thinkingBudget: 1024 }), 1);
  assert.equal(mk({ thinkingBudget: 1025 }), 2);
  assert.equal(mk({ thinkingBudget: 16384 }), 2);

  failWith(() => mk({ thinkingLevel: 'LOW', thinkingBudget: 512 }), 'CONFLICTING_THINKING_SETTINGS', 400);
  failWith(() => mk({ thinkingBudget: -2 }), 'INVALID_THINKING_BUDGET', 400);
  failWith(() => mk({ thinkingBudget: 12.5 }), 'INVALID_THINKING_BUDGET', 400);
  failWith(() => mk({ thinkingLevel: 'DEEP_THINK' }), 'INVALID_THINKING_LEVEL', 400);

  // Fail-closed LLM context & hard output contract options
  const base = { contents: [{ parts: [{ text: 'hi' }] }] };
  failWith(() => normalizeGeminiGenerateRequest({ ...base, cachedContent: 'cachedContents/123' }, { modelParam: 'gemini-neon' }), 'UNSUPPORTED_PARAMETER', 400);
  failWith(() => normalizeGeminiGenerateRequest({ ...base, generationConfig: { candidateCount: 2 } }, { modelParam: 'gemini-neon' }), 'UNSUPPORTED_PARAMETER', 400);
  failWith(() => normalizeGeminiGenerateRequest({ ...base, generationConfig: { candidateCount: 0 } }, { modelParam: 'gemini-neon' }), 'UNSUPPORTED_PARAMETER', 400);
  failWith(() => normalizeGeminiGenerateRequest({ contents: [{ role: 'user', parts: [{ text: 'hi', unknownPartField: 1 }] }] }, { modelParam: 'gemini-neon' }), 'UNSUPPORTED_PARAMETER', 400);
  failWith(() => normalizeGeminiGenerateRequest({ ...base, systemInstruction: { parts: [{ text: 'sys', unknownSysPart: true }] } }, { modelParam: 'gemini-neon' }), 'UNSUPPORTED_PARAMETER', 400);

  // Non-context metadata & unsupported config knobs are ignored cleanly instead of failing 400
  const tolerated = normalizeGeminiGenerateRequest(
    {
      ...base,
      labels: { env: 'prod', trace_id: 'abc' },
      service_tier: 'STANDARD',
      unknownTopKey: true,
      'bad\r\nheader': 'ignored-but-never-in-header',
      safetySettings: [{ category: 'HARM_CATEGORY_HARASSMENT', threshold: 'BLOCK_NONE', method: 'SEVERITY' }],
      generationConfig: {
        responseLogprobs: true,
        logprobs: 5,
        speechConfig: { voiceConfig: {} },
        mediaResolution: 'MEDIA_RESOLUTION_HIGH',
        routingConfig: { autoMode: {} },
        imageConfig: { aspectRatio: '16:9', imageSize: '2K' },
        thinkingConfig: { thinkingLevel: 'LOW', futureFlag: true },
        enableEnhancedCivicAnswers: true,
      },
    },
    { modelParam: 'gemini-neon' },
  );
  assert.equal(tolerated.kind, 'chat');
  assert.equal(tolerated.canonical.thinking_level, 1);
  for (const expected of [
    'labels',
    'serviceTier',
    'unknownTopKey',
    'safetySettings',
    'responseLogprobs',
    'logprobs',
    'speechConfig',
    'mediaResolution',
    'routingConfig',
    'imageSize',
    'imageConfig',
    'futureFlag',
    'enableEnhancedCivicAnswers',
  ]) {
    assert.ok(tolerated.ignoredParameters.includes(expected), `expected "${expected}" in ignoredParameters`);
  }
  assert.ok(!tolerated.ignoredParameters.some((p) => p.includes('\r') || p.includes('\n')));

  // Duplicate camel+snake of unknown top-level key still fails 400 INVALID_REQUEST
  failWith(
    () => normalizeGeminiGenerateRequest({ ...base, serviceTier: 'A', service_tier: 'B' }, { modelParam: 'gemini-neon' }),
    'INVALID_REQUEST',
    400,
  );

  // CountTokens also tolerates extra non-context metadata like labels alongside direct or wrapped requests
  const counted = normalizeGeminiCountTokensRequest(
    { labels: { env: 'dev' }, generateContentRequest: { ...base, labels: { env: 'dev' } } },
    { modelParam: 'gemini-neon' },
  );
  assert.ok(counted.totalTokens >= 1);
});

// ---------------------------------------------------------------------------
// 5. Multimodal inlineData, fileData (YouTube + Remote Image), Thought Stripping & Budget
// ---------------------------------------------------------------------------

test('normalizeGeminiGenerateRequest handles inlineData (PNG/WAV/MP4/PDF), strips thought/thoughtSignature, and honors separate budgets', () => {
  const sig3MiB = 's'.repeat(3 * 1024 * 1024);
  const res = normalizeGeminiGenerateRequest(
    {
      contents: [
        {
          role: 'user',
          parts: [
            { text: 'Analyze these files.' },
            { inlineData: { mimeType: 'image/png', data: PNG_B64 } },
            { inlineData: { mimeType: 'audio/wav', data: WAV_B64 } },
            { inlineData: { mimeType: 'video/mp4', data: MP4_B64 } },
            { inlineData: { mimeType: 'application/pdf', data: PDF_B64, displayName: 'doc.pdf' } },
          ],
        },
        {
          role: 'model',
          parts: [
            { thought: true, text: 'Hidden reasoning step', thoughtSignature: sig3MiB },
            { text: 'I analyzed them.', thoughtSignature: sig3MiB },
          ],
        },
        {
          role: 'user',
          parts: [{ text: 'Follow up question.' }],
        },
      ],
    },
    { modelParam: 'gemini-neon' },
  );

  assert.equal(res.kind, 'chat');
  assert.equal(res.canonical[CANONICAL_IMAGE_COUNT], 1); // only images count toward vision tile estimate
  assert.equal(res.canonical[CANONICAL_BUILT].images.length, 4);
  assert.deepEqual(
    res.canonical[CANONICAL_BUILT].images.map((i) => i.kind),
    ['image', 'audio', 'video', 'document'],
  );
  // Thought part and thoughtSignature stripped cleanly
  assert.equal(res.canonical.messages[1].role, 'assistant');
  assert.equal(res.canonical.messages[1].content, 'I analyzed them.');
  assert.equal(res.canonical[CANONICAL_BUILT].messages[0].content.includes('Hidden reasoning step'), false);

  // Oversized single thoughtSignature (> 4 MiB) -> 413 REQUEST_TOO_LARGE
  failWith(
    () =>
      normalizeGeminiGenerateRequest(
        {
          contents: [
            { role: 'user', parts: [{ text: 'hi' }] },
            { role: 'model', parts: [{ text: 'ok', thoughtSignature: 'x'.repeat(4 * 1024 * 1024 + 1) }] },
            { role: 'user', parts: [{ text: 'next' }] },
          ],
        },
        { modelParam: 'gemini-neon' },
      ),
    'REQUEST_TOO_LARGE',
    413,
  );

  // Unsupported inlineData MIME -> 400
  failWith(
    () =>
      normalizeGeminiGenerateRequest(
        { contents: [{ role: 'user', parts: [{ inlineData: { mimeType: 'image/svg+xml', data: Buffer.from('<svg/>').toString('base64') } }] }] },
        { modelParam: 'gemini-neon' },
      ),
    'UNSUPPORTED_MEDIA_FORMAT',
    400,
  );
});

test('fileData routes YouTube to native_youtube, public HTTP(S) image to image_url, and fails closed on gs://, Files API, videoMetadata, and remote non-image', () => {
  // Public YouTube URL with adjacent text (must not glue onto video ID!)
  const yt = normalizeGeminiGenerateRequest(
    {
      contents: [
        {
          role: 'user',
          parts: [
            { fileData: { mimeType: 'video/mp4', fileUri: 'https://youtu.be/dQw4w9WgXcQ' } },
            { text: 'Summarize this video' },
          ],
        },
      ],
    },
    { modelParam: 'gemini-neon' },
  );
  assert.equal(yt.canonical.native_youtube, true);
  assert.match(yt.canonical.messages[0].content, /https:\/\/www\.youtube\.com\/watch\?v=dQw4w9WgXcQ/);

  // YouTube + videoMetadata -> 400
  failWith(
    () =>
      normalizeGeminiGenerateRequest(
        {
          contents: [
            {
              role: 'user',
              parts: [
                {
                  fileData: { fileUri: 'https://www.youtube.com/watch?v=dQw4w9WgXcQ' },
                  videoMetadata: { startOffset: '10s' },
                },
              ],
            },
          ],
        },
        { modelParam: 'gemini-neon' },
      ),
    'UNSUPPORTED_PARAMETER',
    400,
  );

  // YouTube + neon LOW thinking (only level 2 allowed on neon) -> 400
  failWith(
    () =>
      normalizeGeminiGenerateRequest(
        {
          contents: [{ role: 'user', parts: [{ fileData: { fileUri: 'https://youtu.be/dQw4w9WgXcQ' } }] }],
          generationConfig: { thinkingConfig: { thinkingLevel: 'LOW' } },
        },
        { modelParam: 'gemini-neon' },
      ),
    'UNSUPPORTED_NATIVE_YOUTUBE_MODE',
    400,
  );

  // YouTube + inline image -> 400
  failWith(
    () =>
      normalizeGeminiGenerateRequest(
        {
          contents: [
            {
              role: 'user',
              parts: [
                { fileData: { fileUri: 'https://youtu.be/dQw4w9WgXcQ' } },
                { inlineData: { mimeType: 'image/png', data: PNG_B64 } },
              ],
            },
          ],
        },
        { modelParam: 'gemini-neon' },
      ),
    'NATIVE_YOUTUBE_IMAGES_UNSUPPORTED',
    400,
  );

  // Public HTTP(S) image fileData -> image_url + hasRemoteImages: true
  const remoteImg = normalizeGeminiGenerateRequest(
    {
      contents: [
        {
          role: 'user',
          parts: [
            { text: 'What is in this photo?' },
            { fileData: { mimeType: 'image/png', fileUri: 'https://example.com/pic.png' } },
          ],
        },
      ],
    },
    { modelParam: 'gemini-neon' },
  );
  assert.equal(remoteImg.hasRemoteImages, true);
  assert.deepEqual(remoteImg.canonical.messages[0].content[1], {
    type: 'image_url',
    image_url: { url: 'https://example.com/pic.png', detail: 'auto' },
  });

  // SSRF / private IP -> 400 UNSAFE_IMAGE_URL
  failWith(
    () =>
      normalizeGeminiGenerateRequest(
        { contents: [{ role: 'user', parts: [{ fileData: { mimeType: 'image/png', fileUri: 'http://127.0.0.1/a.png' } }] }] },
        { modelParam: 'gemini-neon' },
      ),
    'UNSAFE_IMAGE_URL',
    400,
  );

  // Unsupported URIs: gs://, Files API, file:, blob:, remote PDF/MP4/MP3 -> 400 UNSUPPORTED_FILE_URI
  for (const fd of [
    { mimeType: 'image/png', fileUri: 'gs://my-bucket/cat.png' },
    { mimeType: 'image/png', fileUri: 'https://generativelanguage.googleapis.com/v1beta/files/abc123' },
    { mimeType: 'image/png', fileUri: 'file:///etc/passwd' },
    { mimeType: 'image/png', fileUri: 'blob:https://example.com/123' },
    { mimeType: 'application/pdf', fileUri: 'https://example.com/doc.pdf' },
    { mimeType: 'video/mp4', fileUri: 'https://example.com/clip.mp4' },
    { mimeType: 'audio/mpeg', fileUri: 'https://example.com/song.mp3' },
  ]) {
    failWith(
      () => normalizeGeminiGenerateRequest({ contents: [{ role: 'user', parts: [{ fileData: fd }] }] }, { modelParam: 'gemini-neon' }),
      'UNSUPPORTED_FILE_URI',
      400,
    );
  }
});

// ---------------------------------------------------------------------------
// 6. Function Calling, OpenAPI Schemas, toolConfig, FIFO Pairing & googleSearch
// ---------------------------------------------------------------------------

test('functionDeclarations normalize OpenAPI schemas (preserving snake_case property names), support parametersJsonSchema, toolConfig allowlists, and FIFO/explicit pairing', () => {
  const res = normalizeGeminiGenerateRequest(
    {
      tools: [
        {
          functionDeclarations: [
            {
              name: 'get_weather',
              description: 'Get weather',
              parameters: {
                type: 'OBJECT',
                properties: {
                  city_name: { type: 'STRING', minLength: '1', max_length: '64', example: 'Tokyo' },
                  days_count: { type: 'INTEGER', minimum: 1, maximum: 7 },
                  tags: { type: 'ARRAY', items: { type: 'STRING' }, minItems: '0', maxItems: '5' },
                },
                required: ['city_name'],
                propertyOrdering: ['city_name', 'days_count', 'tags'],
              },
            },
            {
              name: 'get_time',
              description: 'Get local time',
              parametersJsonSchema: {
                type: 'object',
                properties: { tz_name: { type: 'string' } },
                required: ['tz_name'],
                additionalProperties: false,
              },
            },
            {
              name: 'unused_tool',
              description: 'Should be filtered out by allowedFunctionNames',
            },
          ],
        },
      ],
      toolConfig: {
        functionCallingConfig: {
          mode: 'ANY',
          allowedFunctionNames: ['get_weather', 'get_time'],
        },
      },
      contents: [
        { role: 'user', parts: [{ text: 'Check Tokyo and Paris weather plus UTC time' }] },
        {
          role: 'model',
          parts: [
            { functionCall: { name: 'get_weather', args: { city_name: 'Tokyo' } } },
            { functionCall: { name: 'get_weather', args: { city_name: 'Paris' } } },
            { functionCall: { id: 'explicit_1', name: 'unused_tool', args: { old_key: 1 } } },
          ],
        },
        {
          role: 'function',
          parts: [
            { functionResponse: { name: 'get_weather', response: { temp_c: 20 } } },
            { functionResponse: { id: 'explicit_1', name: 'unused_tool', response: { ok: true } } },
          ],
        },
        {
          role: 'tool',
          parts: [
            {
              functionResponse: {
                name: 'get_weather',
                response: { temp_c: 15 },
                parts: [{ inlineData: { mimeType: 'image/png', data: PNG_B64 } }],
              },
            },
          ],
        },
      ],
    },
    { modelParam: 'gemini-neon' },
  );

  // Active tools filtered to allowlist (2 tools), tool_choice = 'required'
  assert.equal(res.canonical.tool_choice, 'required');
  assert.deepEqual(res.canonical.tools.map((t) => t.function.name), ['get_weather', 'get_time']);
  // Property names kept verbatim (snake_case NOT mangled) and bounds converted to numbers
  const weatherParams = res.canonical.tools[0].function.parameters;
  assert.equal(weatherParams.type, 'object');
  assert.equal(weatherParams.properties.city_name.type, 'string');
  assert.equal(weatherParams.properties.city_name.minLength, 1);
  assert.equal(weatherParams.properties.city_name.maxLength, 64);
  assert.equal('example' in weatherParams.properties.city_name, false);
  assert.equal('propertyOrdering' in weatherParams, false);

  // Deterministic FIFO IDs paired cleanly & multimodal functionResponse.parts hoisted into follow-up user turn
  const assistantCalls = res.canonical.messages[1].tool_calls;
  assert.deepEqual(assistantCalls.map((c) => c.id), ['call_gemini_1', 'call_gemini_2', 'explicit_1']);
  assert.equal(JSON.parse(assistantCalls[0].function.arguments).city_name, 'Tokyo');
  assert.equal(res.canonical.messages[2].role, 'tool');
  assert.equal(res.canonical.messages[2].tool_call_id, 'call_gemini_1');
  assert.equal(JSON.parse(res.canonical.messages[2].content).temp_c, 20);
  assert.equal(res.canonical.messages[3].tool_call_id, 'explicit_1');
  assert.equal(res.canonical.messages[4].tool_call_id, 'call_gemini_2');
  assert.equal(res.canonical.messages[5].role, 'user');
  assert.equal(res.canonical.messages[5].content[1].type, 'image_url');

  // ANY with 1 allowedFunctionName -> forced named choice
  const singleAny = normalizeGeminiGenerateRequest(
    {
      tools: [{ functionDeclarations: [{ name: 'a' }, { name: 'b' }] }],
      toolConfig: { functionCallingConfig: { mode: 'ANY', allowedFunctionNames: ['b'] } },
      contents: [{ parts: [{ text: 'go' }] }],
    },
    { modelParam: 'gemini-neon' },
  );
  assert.deepEqual(singleAny.canonical.tool_choice, { type: 'function', function: { name: 'b' } });

  // NONE & VALIDATED modes
  const noneCfg = normalizeGeminiGenerateRequest(
    {
      tools: [{ functionDeclarations: [{ name: 'a' }] }],
      toolConfig: { functionCallingConfig: { mode: 'NONE' } },
      contents: [{ parts: [{ text: 'go' }] }],
    },
    { modelParam: 'gemini-neon' },
  );
  assert.equal(noneCfg.canonical.tool_choice, 'none');

  // Rejections: unknown allowedFunctionNames, unmatched response, pending call, unsupported tools
  failWith(
    () =>
      normalizeGeminiGenerateRequest(
        {
          tools: [{ functionDeclarations: [{ name: 'a' }] }],
          toolConfig: { functionCallingConfig: { mode: 'ANY', allowedFunctionNames: ['missing'] } },
          contents: [{ parts: [{ text: 'go' }] }],
        },
        { modelParam: 'gemini-neon' },
      ),
    'UNDECLARED_TOOL',
    400,
  );
  failWith(
    () =>
      normalizeGeminiGenerateRequest(
        {
          contents: [
            { role: 'user', parts: [{ text: 'hi' }] },
            { role: 'user', parts: [{ functionResponse: { name: 'a', response: {} } }] },
          ],
        },
        { modelParam: 'gemini-neon' },
      ),
    'INVALID_TOOL_RESULT',
    400,
  );
  failWith(
    () =>
      normalizeGeminiGenerateRequest(
        {
          contents: [
            { role: 'user', parts: [{ text: 'hi' }] },
            { role: 'model', parts: [{ functionCall: { name: 'a', args: {} } }] },
            { role: 'user', parts: [{ text: 'skip response' }] },
          ],
        },
        { modelParam: 'gemini-neon' },
      ),
    'PENDING_TOOL_CALLS',
    400,
  );

  for (const unsupportedTool of [
    { codeExecution: {} },
    { urlContext: {} },
    { googleMaps: {} },
    { computerUse: {} },
    { fileSearch: {} },
    { googleSearchRetrieval: { dynamicRetrievalConfig: { mode: 'MODE_DYNAMIC' } } },
  ]) {
    failWith(
      () => normalizeGeminiGenerateRequest({ tools: [unsupportedTool], contents: [{ parts: [{ text: 'hi' }] }] }, { modelParam: 'gemini-neon' }),
      'UNSUPPORTED_TOOL_TYPE',
      400,
    );
  }
});

test('googleSearch sets native_search + allow_unobserved_native_search and enforces compatibility guards', () => {
  const gs = normalizeGeminiGenerateRequest(
    {
      tools: [{ googleSearch: {} }],
      contents: [{ role: 'user', parts: [{ text: 'Latest news?' }, { inlineData: { mimeType: 'image/png', data: PNG_B64 } }] }],
    },
    { modelParam: 'gemini-hydrogen' },
  );
  assert.equal(gs.canonical.native_search, true);
  assert.equal(gs.canonical.allow_unobserved_native_search, true);

  // Reject carbon / flash-lite
  failWith(
    () => normalizeGeminiGenerateRequest({ tools: [{ googleSearch: {} }], contents: [{ parts: [{ text: 'hi' }] }] }, { modelParam: 'gemini-carbon' }),
    'UNSUPPORTED_NATIVE_SEARCH_MODE',
    400,
  );
  failWith(
    () => normalizeGeminiGenerateRequest({ tools: [{ googleSearch: {} }], contents: [{ parts: [{ text: 'hi' }] }] }, { modelParam: 'gemini-flash-lite' }),
    'UNSUPPORTED_NATIVE_SEARCH_MODE',
    400,
  );
  // Reject combining with caller tools, structured output, YouTube, PDF
  failWith(
    () => normalizeGeminiGenerateRequest({ tools: [{ googleSearch: {} }, { functionDeclarations: [{ name: 'f' }] }], contents: [{ parts: [{ text: 'hi' }] }] }, { modelParam: 'gemini-neon' }),
    'NATIVE_SEARCH_TOOL_CONFLICT',
    400,
  );
  failWith(
    () => normalizeGeminiGenerateRequest({ tools: [{ googleSearch: {} }], generationConfig: { responseMimeType: 'application/json' }, contents: [{ parts: [{ text: 'hi' }] }] }, { modelParam: 'gemini-neon' }),
    'NATIVE_SEARCH_RESPONSE_FORMAT_CONFLICT',
    400,
  );
  failWith(
    () => normalizeGeminiGenerateRequest({ tools: [{ googleSearch: {} }], contents: [{ parts: [{ fileData: { fileUri: 'https://youtu.be/dQw4w9WgXcQ' } }] }] }, { modelParam: 'gemini-neon' }),
    'NATIVE_TOOL_CONFLICT',
    400,
  );
  failWith(
    () => normalizeGeminiGenerateRequest({ tools: [{ googleSearch: {} }], contents: [{ parts: [{ text: 'q' }, { inlineData: { mimeType: 'application/pdf', data: PDF_B64 } }] }] }, { modelParam: 'gemini-neon' }),
    'NATIVE_SEARCH_MEDIA_UNSUPPORTED',
    400,
  );
});

// ---------------------------------------------------------------------------
// 7. Structured Outputs (application/json, responseSchema, responseJsonSchema)
// ---------------------------------------------------------------------------

test('structured outputs support schemaless json_value, OpenAPI responseSchema, and standard responseJsonSchema', () => {
  const schemaless = normalizeGeminiGenerateRequest(
    {
      contents: [{ parts: [{ text: 'Return JSON array' }] }],
      generationConfig: { responseMimeType: 'application/json' },
    },
    { modelParam: 'gemini-neon' },
  );
  assert.deepEqual(schemaless.canonical.response_format, { type: 'json_value' });

  const openApi = normalizeGeminiGenerateRequest(
    {
      contents: [{ parts: [{ text: 'Return person' }] }],
      generationConfig: {
        responseMimeType: 'application/json',
        responseSchema: {
          type: 'OBJECT',
          properties: {
            full_name: { type: 'STRING', minLength: '1' },
            age: { type: 'INTEGER', nullable: true },
          },
          required: ['full_name'],
          propertyOrdering: ['full_name', 'age'],
        },
      },
    },
    { modelParam: 'gemini-neon' },
  );
  assert.equal(openApi.canonical.response_format.type, 'json_schema');
  assert.equal(openApi.canonical.response_format.json_schema.name, 'gemini_response_schema');
  assert.equal(openApi.canonical.response_format.json_schema.schema.properties.full_name.type, 'string');
  assert.equal(openApi.canonical.response_format.json_schema.schema.properties.full_name.minLength, 1);

  const jsonSchema = normalizeGeminiGenerateRequest(
    {
      contents: [{ parts: [{ text: 'Return status' }] }],
      generationConfig: {
        responseMimeType: 'application/json',
        responseJsonSchema: {
          type: 'object',
          properties: { ok_flag: { type: 'boolean' } },
          required: ['ok_flag'],
          additionalProperties: false,
        },
      },
    },
    { modelParam: 'gemini-neon' },
  );
  assert.equal(jsonSchema.canonical.response_format.type, 'json_schema');
  assert.equal(jsonSchema.canonical.response_format.json_schema.schema.properties.ok_flag.type, 'boolean');

  // Errors: schema without application/json, both schemas, text/x.enum
  failWith(
    () => normalizeGeminiGenerateRequest({ contents: [{ parts: [{ text: 'x' }] }], generationConfig: { responseSchema: { type: 'OBJECT' } } }, { modelParam: 'gemini-neon' }),
    'INVALID_RESPONSE_FORMAT',
    400,
  );
  failWith(
    () =>
      normalizeGeminiGenerateRequest(
        {
          contents: [{ parts: [{ text: 'x' }] }],
          generationConfig: {
            responseMimeType: 'application/json',
            responseSchema: { type: 'OBJECT' },
            responseJsonSchema: { type: 'object' },
          },
        },
        { modelParam: 'gemini-neon' },
      ),
    'CONFLICTING_RESPONSE_SCHEMA',
    400,
  );
  failWith(
    () => normalizeGeminiGenerateRequest({ contents: [{ parts: [{ text: 'x' }] }], generationConfig: { responseMimeType: 'text/x.enum' } }, { modelParam: 'gemini-neon' }),
    'UNSUPPORTED_RESPONSE_MIME_TYPE',
    400,
  );
});

// ---------------------------------------------------------------------------
// 8. Image Generation via responseModalities / Nano Banana
// ---------------------------------------------------------------------------

test('responseModalities IMAGE and nano-banana auto-routing normalize image requests with inline + remote references', () => {
  // Explicit TEXT + IMAGE with inline & remote reference images
  const imgReq = normalizeGeminiGenerateRequest(
    {
      contents: [
        {
          role: 'user',
          parts: [
            { text: 'Combine these into a sunset landscape' },
            { inlineData: { mimeType: 'image/png', data: PNG_B64 } },
            { fileData: { mimeType: 'image/png', fileUri: 'https://example.com/style.png' } },
          ],
        },
      ],
      generationConfig: {
        responseModalities: ['TEXT', 'IMAGE'],
        imageConfig: { aspectRatio: '16:9' },
      },
    },
    { modelParam: 'gemini-neon' },
  );
  assert.equal(imgReq.kind, 'image');
  assert.equal(imgReq.model, 'gemini-neon');
  assert.equal(imgReq.includeText, true);
  assert.equal(imgReq.hasRemoteImages, true);
  assert.equal(imgReq.imageRequest.aspectRatio, '16:9');
  assert.equal(imgReq.imageRequest.images.length, 2);
  assert.ok(Buffer.isBuffer(imgReq.imageRequest.images[0].data));
  assert.equal(imgReq.imageRequest.images[1].url, 'https://example.com/style.png');
  assert.match(imgReq.imageRequest.effectivePrompt, /edited image based on the attached reference image/);

  // Auto-routing nano-banana when responseModalities omitted
  const autoNano = normalizeGeminiGenerateRequest(
    { contents: [{ parts: [{ text: 'A cute banana astronaut' }] }] },
    { modelParam: 'nano-banana' },
  );
  assert.equal(autoNano.kind, 'image');
  assert.equal(autoNano.model, 'nano-banana');
  assert.equal(autoNano.includeText, true);
  assert.equal(autoNano.hasRemoteImages, false);

  // Rejections: AUDIO modality, explicit TEXT-only on nano-banana, carbon with IMAGE, imageSize, >4 refs
  failWith(
    () => normalizeGeminiGenerateRequest({ contents: [{ parts: [{ text: 'hi' }] }], generationConfig: { responseModalities: ['AUDIO'] } }, { modelParam: 'gemini-neon' }),
    'UNSUPPORTED_RESPONSE_MODALITY',
    400,
  );
  failWith(
    () => normalizeGeminiGenerateRequest({ contents: [{ parts: [{ text: 'hi' }] }], generationConfig: { responseModalities: ['TEXT'] } }, { modelParam: 'nano-banana' }),
    'UNSUPPORTED_RESPONSE_MODALITY',
    400,
  );
  failWith(
    () => normalizeGeminiGenerateRequest({ contents: [{ parts: [{ text: 'hi' }] }], generationConfig: { responseModalities: ['IMAGE'] } }, { modelParam: 'gemini-carbon' }),
    'UNSUPPORTED_MODEL',
    400,
  );
  // imageConfig.imageSize and top-level labels are ignored cleanly on Nano Banana
  const nanoWithSize = normalizeGeminiGenerateRequest(
    {
      labels: { job: 'banner' },
      contents: [{ parts: [{ text: 'hi' }] }],
      generationConfig: { responseModalities: ['IMAGE'], imageConfig: { aspectRatio: '16:9', imageSize: '2K' } },
    },
    { modelParam: 'nano-banana' },
  );
  assert.equal(nanoWithSize.kind, 'image');
  assert.equal(nanoWithSize.imageRequest.aspectRatio, '16:9');
  assert.ok(nanoWithSize.ignoredParameters.includes('labels'));
  assert.ok(nanoWithSize.ignoredParameters.includes('imageSize'));
  failWith(
    () =>
      normalizeGeminiGenerateRequest(
        {
          contents: [
            {
              parts: [
                { text: 'too many refs' },
                { inlineData: { mimeType: 'image/png', data: PNG_B64 } },
                { inlineData: { mimeType: 'image/png', data: PNG_B64 } },
                { inlineData: { mimeType: 'image/png', data: PNG_B64 } },
                { inlineData: { mimeType: 'image/png', data: PNG_B64 } },
                { inlineData: { mimeType: 'image/png', data: PNG_B64 } },
              ],
            },
          ],
          generationConfig: { responseModalities: ['IMAGE'] },
        },
        { modelParam: 'nano-banana' },
      ),
    'IMAGE_COUNT_EXCEEDED',
    413,
  );
});

// ---------------------------------------------------------------------------
// 9. normalizeGeminiCountTokensRequest
// ---------------------------------------------------------------------------

test('normalizeGeminiCountTokensRequest supports direct contents and wrapped generateContentRequest with modality breakdown', () => {
  const direct = normalizeGeminiCountTokensRequest(
    {
      contents: [
        {
          role: 'user',
          parts: [
            { text: 'Describe this image in detail.' },
            { inlineData: { mimeType: 'image/png', data: PNG_B64 } },
          ],
        },
      ],
    },
    { modelParam: 'gemini-neon' },
  );

  const wrapped = normalizeGeminiCountTokensRequest(
    {
      generateContentRequest: {
        model: 'models/gemini-argon',
        contents: [
          {
            role: 'user',
            parts: [
              { text: 'Describe this image in detail.' },
              { inlineData: { mimeType: 'image/png', data: PNG_B64 } },
            ],
          },
        ],
      },
    },
    { modelParam: 'gemini-neon' },
  );

  assert.deepEqual(wrapped, direct);
  assert.ok(direct.totalTokens > TOKENS_PER_IMAGE);
  const textModality = direct.promptTokensDetails.find((d) => d.modality === 'TEXT');
  const imgModality = direct.promptTokensDetails.find((d) => d.modality === 'IMAGE');
  assert.ok(textModality && textModality.tokenCount > 0);
  assert.equal(imgModality.tokenCount, TOKENS_PER_IMAGE);
  assert.equal(textModality.tokenCount + imgModality.tokenCount, direct.totalTokens);

  // Mutually exclusive check
  failWith(
    () =>
      normalizeGeminiCountTokensRequest(
        {
          contents: [{ parts: [{ text: 'a' }] }],
          generateContentRequest: { contents: [{ parts: [{ text: 'a' }] }] },
        },
        { modelParam: 'gemini-neon' },
      ),
    'INVALID_REQUEST',
    400,
  );
  // Model mismatch check
  failWith(
    () =>
      normalizeGeminiCountTokensRequest(
        {
          generateContentRequest: { model: 'gemini-hydrogen', contents: [{ parts: [{ text: 'a' }] }] },
        },
        { modelParam: 'gemini-neon' },
      ),
    'INVALID_REQUEST',
    400,
  );
  // Image-only model rejected on countTokens
  failWith(
    () => normalizeGeminiCountTokensRequest({ contents: [{ parts: [{ text: 'a' }] }] }, { modelParam: 'nano-banana' }),
    'UNSUPPORTED_MODEL',
    400,
  );
});

// ---------------------------------------------------------------------------
// 10. createGeminiResponseDelivery: JSON, SSE (no [DONE]), JSON-Array (no keepalive)
// ---------------------------------------------------------------------------

test('createGeminiResponseDelivery non-streaming JSON emits lowerCamelCase response, headers, groundingMetadata, and functionCall parts', async () => {
  const res = new MockRes();
  const delivery = createGeminiResponseDelivery({
    res,
    model: 'gemini-neon',
    streamFormat: null,
    responseId: 'resp_fixed123',
    promptChars: 70,
    imageCount: 0,
    ignoredParameters: ['temperature', 'maxOutputTokens'],
    ignoredTokenParameters: ['maxOutputTokens'],
    requestedThinkingLevel: 1,
  });
  delivery.setCachedPromptChars(35, 0);

  const groundingMetadata = {
    groundingChunks: [{ web: { uri: 'https://example.com', title: 'Example' } }],
    groundingSupports: [{ segment: { partIndex: 0, startIndex: 0, endIndex: 5, text: 'Hello' }, groundingChunkIndices: [0] }],
  };

  await delivery.complete({
    content: 'Hello',
    calls: [{ id: 'call_abc', type: 'function', function: { name: 'lookup', arguments: '{"q":"test"}' } }],
    thinkingLevel: 1,
    resolvedModeCategory: 3,
    groundingMetadata,
  });

  assert.equal(res.status, 200);
  assert.equal(res.headers['X-Gemini-Usage'], 'estimated');
  assert.equal(res.headers['X-Native-Mode'], '3');
  assert.equal(res.headers['X-Requested-Thinking-Level'], '1');
  assert.equal(res.headers['X-Thinking-Level'], '1');
  assert.equal(res.headers['X-Gemini-Token-Limit'], 'not-enforced');
  assert.equal(res.headers['X-Gemini-Ignored-Parameters'], 'temperature, maxOutputTokens');

  const body = JSON.parse(res.text());
  assert.equal(body.modelVersion, 'gemini-neon');
  assert.equal(body.responseId, 'resp_fixed123');
  assert.equal(body.candidates[0].finishReason, 'STOP');
  assert.deepEqual(body.candidates[0].content, {
    role: 'model',
    parts: [
      { text: 'Hello' },
      { functionCall: { id: 'call_abc', name: 'lookup', args: { q: 'test' } } },
    ],
  });
  assert.deepEqual(body.candidates[0].groundingMetadata, groundingMetadata);
  assert.equal(body.usageMetadata.promptTokenCount, 20);
  assert.equal(body.usageMetadata.cachedContentTokenCount, 10);
  assert.equal(body.usageMetadata.totalTokenCount, body.usageMetadata.promptTokenCount + body.usageMetadata.candidatesTokenCount);

  assert.equal(delivery.completed, true);
  assert.equal(delivery.incomplete, false);
  assert.equal(delivery.committed, true);
  assert.equal(delivery.deliveredText, 'Hello');
  assert.equal(delivery.deliveredCalls.length, 1);
  assert.equal(delivery.deliveredLength, 5);
  assert.deepEqual(delivery.emittedUsage, body.usageMetadata);
});

test('createGeminiResponseDelivery SSE streams without [DONE], enforces 2048B prefix hold, and supports deferred keepalive headers', async () => {
  const res = new MockRes();
  const delivery = createGeminiResponseDelivery({
    res,
    model: 'gemini-neon',
    streamFormat: 'sse',
    promptChars: 35,
    deferEmptyStart: true,
    keepaliveHeadersDelayMs: 15,
    keepaliveMs: 1000,
  });

  // Hold sub-2048B prefix without sending headers
  await delivery.accept({ content: 'x'.repeat(1000) });
  assert.equal(res.headersSent, false);
  assert.equal(delivery.publishedBytes, 0);
  assert.equal(delivery.retryableShortfall, true);
  assert.deepEqual(delivery.attemptDisposition({ code: 'NATIVE_STREAM_CLOSED_EARLY' }), {
    replayBlocked: false,
    shortOutput: true,
  });

  // Discard clears held fragment cleanly so retry does not splice
  delivery.discard();
  assert.equal(delivery.hasContent, false);
  assert.equal(delivery.publishedBytes, 0);

  // Wait for deferred SSE keepalive comment headers
  await new Promise((r) => setTimeout(r, 35));
  assert.equal(delivery.wirePhase, 'comments_only');
  assert.equal(delivery.keepaliveOnlyHeaders, true);
  assert.equal(res.headers['X-Gemini-Keepalive-Headers'], '1');
  assert.ok(res.text().includes(': keepalive\n\n'));
  assert.equal(delivery.attemptDisposition({ code: 'NATIVE_STREAM_CLOSED_EARLY' }).replayBlocked, false);

  // Cross 2048B gate -> commits and streams incremental text
  const chunk1 = 'a'.repeat(2100);
  const chunk2 = 'b'.repeat(100);
  await delivery.accept({ content: chunk1 });
  assert.equal(delivery.wirePhase, 'events_started');
  assert.equal(delivery.publishedBytes, 2100);
  assert.equal(delivery.streamed, true);
  assert.equal(delivery.attemptDisposition({ code: 'NATIVE_STREAM_CLOSED_EARLY' }).replayBlocked, true);

  await delivery.accept({ content: chunk2 });
  await delivery.complete({ content: chunk1 + chunk2, calls: [] });

  const raw = res.text();
  assert.equal(raw.includes('[DONE]'), false, 'Gemini SSE MUST NOT emit [DONE]');
  const payloads = res.ssePayloads();
  assert.equal(payloads.length, 3);
  assert.equal(payloads[0].candidates[0].content.parts[0].text, chunk1);
  assert.equal(payloads[1].candidates[0].content.parts[0].text, chunk2);
  assert.equal(payloads[2].candidates[0].finishReason, 'STOP');
  assert.ok(payloads[2].usageMetadata.totalTokenCount > 0);
});

test('createGeminiResponseDelivery JSON-array stream emits valid JSON array and strictly disables keepalives', async () => {
  const res = new MockRes();
  const delivery = createGeminiResponseDelivery({
    res,
    model: 'gemini-hydrogen',
    streamFormat: 'json',
    promptChars: 35,
    deferEmptyStart: true,
    keepaliveHeadersDelayMs: 5,
    keepaliveMs: 5,
  });

  // Even after waiting past keepalive timers, zero keepalive bytes may be emitted!
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(delivery.wirePhase, 'pending');
  assert.equal(res.headersSent, false);
  assert.equal(res.keepalives.length, 0);

  const part1 = 'p'.repeat(2050);
  const part2 = 'q'.repeat(50);
  await delivery.accept({ content: part1 });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(res.keepalives.length, 0, 'JSON-array stream must NEVER emit SSE keepalives');
  await delivery.accept({ content: part2 });
  await delivery.complete({ content: part1 + part2, calls: [] });

  assert.equal(res.headers['Content-Type'], 'application/json; charset=utf-8');
  const parsed = JSON.parse(res.text());
  assert.ok(Array.isArray(parsed));
  assert.equal(parsed.length, 3);
  assert.equal(parsed[0].candidates[0].content.parts[0].text, part1);
  assert.equal(parsed[1].candidates[0].content.parts[0].text, part2);
  assert.equal(parsed[2].candidates[0].finishReason, 'STOP');
  assert.ok(parsed[2].usageMetadata.totalTokenCount > 0);
});

test('createGeminiResponseDelivery interrupt handles usable partial (>=2048B, tool call, postOutputIdleStall), sub-2048B error frame, and zero-output pending false', async () => {
  // 1. Zero-output pending -> returns false (caller sends HTTP 422 FAILED_PRECONDITION)
  {
    const res = new MockRes();
    const delivery = createGeminiResponseDelivery({ res, model: 'gemini-neon', streamFormat: 'sse', deferEmptyStart: true });
    assert.equal(await delivery.interrupt({ code: 'GENERATION_FAILED', status: 422, terminalNoOutput: true }), false);
    assert.equal(res.text(), '');
  }

  // 2. Usable >= 2048B text interrupted -> finishReason: STOP (never OTHER or MAX_TOKENS), res.incomplete: true
  {
    const res = new MockRes();
    const delivery = createGeminiResponseDelivery({ res, model: 'gemini-neon', streamFormat: 'sse', promptChars: 35 });
    await delivery.accept({ content: 'z'.repeat(2048) });
    assert.equal(await delivery.interrupt({ code: 'NATIVE_STREAM_CLOSED_EARLY', status: 502 }), true);
    assert.equal(res.incomplete, true);
    assert.equal(delivery.incomplete, true);
    const payloads = res.ssePayloads();
    const last = payloads.at(-1);
    assert.equal(last.candidates[0].finishReason, 'STOP');
    assert.notEqual(last.candidates[0].finishReason, 'MAX_TOKENS');
    assert.equal(last.candidates[0].finishMessage, undefined);
    assert.ok(last.usageMetadata);
  }

  // 3. Validated tool call interrupted -> finishReason: STOP (no finishMessage), res.incomplete: true
  {
    const res = new MockRes();
    const delivery = createGeminiResponseDelivery({ res, model: 'gemini-neon', streamFormat: 'sse' });
    await delivery.accept({ call: { id: 'call_1', type: 'function', function: { name: 'lookup', arguments: '{"k":"v"}' } } });
    assert.equal(await delivery.interrupt({ code: 'NATIVE_STREAM_CLOSED_EARLY', status: 502 }), true);
    assert.equal(res.incomplete, true);
    const last = res.ssePayloads().at(-1);
    assert.equal(last.candidates[0].finishReason, 'STOP');
    assert.equal(last.candidates[0].finishMessage, undefined);
  }

  // 4. Short < 2048B verified postOutputIdleStall -> usable partial with X-Gemini-Incomplete: true header + STOP
  {
    const res = new MockRes();
    const delivery = createGeminiResponseDelivery({ res, model: 'gemini-neon', streamFormat: 'sse', deferEmptyStart: true });
    await delivery.accept({ content: 'Short verified answer.' });
    const err = Object.assign(new Error('idle stall'), { code: 'NATIVE_TURN_TIMEOUT', status: 504, postOutputIdleStall: true });
    assert.equal(await delivery.interrupt(err), true);
    assert.equal(res.headers['X-Gemini-Incomplete'], 'true');
    const payloads = res.ssePayloads();
    assert.equal(payloads[0].candidates[0].content.parts[0].text, 'Short verified answer.');
    assert.equal(payloads[0].candidates[0].finishReason, 'STOP');
    assert.equal(payloads[0].candidates[0].finishMessage, undefined);
  }

  // 5. Short < 2048B ordinary failure (not usable) -> ends with Google error payload (no STOP/MAX_TOKENS)
  {
    const res = new MockRes();
    const delivery = createGeminiResponseDelivery({ res, model: 'gemini-neon', streamFormat: 'json' });
    await delivery.accept({ content: 'tiny fragment' });
    assert.equal(await delivery.interrupt({ code: 'NATIVE_STREAM_CLOSED_EARLY', status: 502 }), true);
    const parsed = JSON.parse(res.text());
    assert.equal(parsed[0].candidates[0].content.parts[0].text, 'tiny fragment');
    assert.equal(parsed[1].error.code, 502);
    assert.equal(parsed[1].error.status, 'UNAVAILABLE');
  }

  // 6. Non-streaming partial interrupt -> HTTP 200 + X-Gemini-Incomplete: true + finishReason: STOP (no finishMessage)
  {
    const res = new MockRes();
    const delivery = createGeminiResponseDelivery({ res, model: 'gemini-neon', streamFormat: null });
    assert.equal(
      await delivery.interrupt({
        code: 'NATIVE_STREAM_CLOSED_EARLY',
        status: 502,
        partialResult: { content: 'Partial non-stream answer', calls: [] },
      }),
      true,
    );
    assert.equal(res.status, 200);
    assert.equal(res.headers['X-Gemini-Incomplete'], 'true');
    const body = JSON.parse(res.text());
    assert.equal(body.candidates[0].finishReason, 'STOP');
    assert.equal(body.candidates[0].finishMessage, undefined);
  }
});

// ---------------------------------------------------------------------------
// 11. buildGeminiImageResponse & writeGeminiImageResponse
// ---------------------------------------------------------------------------

test('buildGeminiImageResponse and writeGeminiImageResponse format Nano Banana output for JSON, SSE, and JSON-array', () => {
  const imgResult = {
    model: 'nano-banana',
    text: 'Here is your generated image.',
    images: [{ data: Buffer.from('fake-png-bytes'), mimeType: 'image/png' }],
  };

  const withoutText = buildGeminiImageResponse({
    model: 'nano-banana',
    result: imgResult,
    includeText: false,
    responseId: 'resp_img_1',
    promptChars: 35,
    imageCount: 0,
  });
  assert.equal(withoutText.modelVersion, 'nano-banana');
  assert.equal(withoutText.responseId, 'resp_img_1');
  assert.equal(withoutText.candidates[0].finishReason, 'STOP');
  assert.deepEqual(withoutText.candidates[0].content, {
    role: 'model',
    parts: [{ inlineData: { mimeType: 'image/png', data: Buffer.from('fake-png-bytes').toString('base64') } }],
  });
  assert.equal(withoutText.usageMetadata.promptTokenCount, 10);
  assert.equal(withoutText.usageMetadata.candidatesTokenCount, TOKENS_PER_IMAGE);

  const withText = buildGeminiImageResponse({
    model: 'gemini-neon',
    result: imgResult,
    includeText: true,
    responseId: 'resp_img_2',
    promptChars: 35,
    imageCount: 1,
  });
  assert.equal(withText.candidates[0].content.parts.length, 2);
  assert.deepEqual(withText.candidates[0].content.parts[0], { text: 'Here is your generated image.' });
  assert.equal(withText.candidates[0].content.parts[1].inlineData.mimeType, 'image/png');

  // SSE single chunk (no [DONE])
  const sseRes = new MockRes();
  writeGeminiImageResponse(sseRes, { model: 'nano-banana', result: imgResult, includeText: true, streamFormat: 'sse', responseId: 'resp_img_sse' });
  assert.equal(sseRes.headers['Content-Type'], 'text/event-stream; charset=utf-8');
  assert.equal(sseRes.headers['X-Gemini-Usage'], 'estimated');
  assert.equal(sseRes.text().includes('[DONE]'), false);
  assert.equal(sseRes.ssePayloads().length, 1);
  assert.equal(sseRes.ssePayloads()[0].responseId, 'resp_img_sse');

  // JSON-array single chunk
  const jsonArrRes = new MockRes();
  writeGeminiImageResponse(jsonArrRes, { model: 'nano-banana', result: imgResult, includeText: false, streamFormat: 'json', responseId: 'resp_img_arr' });
  assert.equal(jsonArrRes.headers['Content-Type'], 'application/json; charset=utf-8');
  const arr = JSON.parse(jsonArrRes.text());
  assert.equal(arr.length, 1);
  assert.equal(arr[0].responseId, 'resp_img_arr');
});

test('additional edge cases: ContinuationCache eligibility, OpenAPI schema validation, omitted mimeType remote image, comments_only zero-output interrupt, and non-monotonic reset', async () => {
  // 1. ContinuationCache integrates cleanly with Gemini canonical IR
  const multiTurn = normalizeGeminiGenerateRequest(
    {
      contents: [
        { role: 'user', parts: [{ text: 'Hello' }] },
        { role: 'model', parts: [{ text: 'Hi there!' }] },
        { role: 'user', parts: [{ text: 'How are you?' }] },
      ],
    },
    { modelParam: 'gemini-neon' },
  );
  const plan = buildContinuationPlan(multiTurn.canonical);
  assert.equal(plan.eligible, true);
  assert.equal(plan.canHit, true);

  // 2. Compiled OpenAPI responseSchema validates output values via validateOutputValue
  const enumSchemaReq = normalizeGeminiGenerateRequest(
    {
      contents: [{ parts: [{ text: 'Classify sentiment' }] }],
      generationConfig: {
        responseMimeType: 'application/json',
        responseSchema: {
          type: 'OBJECT',
          properties: {
            sentiment_label: { type: 'STRING', format: 'enum', enum: ['POS', 'NEG'] },
            scores: { type: 'ARRAY', items: { type: 'NUMBER' }, minItems: '1', maxItems: '3' },
          },
          required: ['sentiment_label', 'scores'],
          additionalProperties: false,
        },
      },
    },
    { modelParam: 'gemini-neon' },
  );
  const compiled = enumSchemaReq.canonical.response_format.json_schema.schema;
  assert.equal(validateOutputValue({ sentiment_label: 'POS', scores: [0.9] }, compiled), true);
  assert.throws(() => validateOutputValue({ sentiment_label: 'NEUTRAL', scores: [0.5] }, compiled));
  assert.throws(() => validateOutputValue({ sentiment_label: 'POS', scores: [] }, compiled));

  // 3. fileData remote image with omitted mimeType normalizes to image_url
  const omittedMime = normalizeGeminiGenerateRequest(
    {
      contents: [{ parts: [{ fileData: { fileUri: 'https://example.com/photo.jpg' } }] }],
    },
    { modelParam: 'gemini-neon' },
  );
  assert.equal(omittedMime.hasRemoteImages, true);
  assert.equal(omittedMime.canonical.messages[0].content[0].type, 'image_url');
  assert.equal(buildContinuationPlan(omittedMime.canonical).eligible, false);

  // 4. FunctionCall with omitted args defaults to {} and role-omitted functionResponse pairs cleanly
  const noArgCall = normalizeGeminiGenerateRequest(
    {
      tools: [{ functionDeclarations: [{ name: 'ping' }] }],
      contents: [
        { parts: [{ text: 'ping please' }] },
        { role: 'model', parts: [{ functionCall: { name: 'ping' } }] },
        { parts: [{ functionResponse: { name: 'ping', response: { ok: true } } }] },
      ],
    },
    { modelParam: 'gemini-neon' },
  );
  assert.equal(noArgCall.canonical.messages[1].tool_calls[0].function.arguments, '{}');
  assert.equal(noArgCall.canonical.messages[2].tool_call_id, 'call_gemini_1');

  // 5. SSE comments_only zero-output interrupt emits Google error envelope chunk (no [DONE])
  {
    const res = new MockRes();
    const delivery = createGeminiResponseDelivery({
      res,
      model: 'gemini-neon',
      streamFormat: 'sse',
      deferEmptyStart: true,
      keepaliveHeadersDelayMs: 10,
      keepaliveMs: 1000,
    });
    await new Promise((r) => setTimeout(r, 30));
    assert.equal(delivery.wirePhase, 'comments_only');
    const err = Object.assign(new Error('exhausted'), {
      code: 'GENERATION_FAILED',
      status: 422,
      terminalNoOutput: true,
      upstreamCode: 'EMPTY_NATIVE_RESPONSE',
      upstreamStatus: 502,
    });
    assert.equal(await delivery.interrupt(err), true);
    assert.equal(res.text().includes('[DONE]'), false);
    const payloads = res.ssePayloads();
    assert.equal(payloads.length, 1);
    assert.equal(payloads[0].error.code, 422);
    assert.equal(payloads[0].error.status, 'FAILED_PRECONDITION');
    // Subsequent interrupt/complete are no-ops
    const snap = res.text();
    assert.equal(await delivery.interrupt(err), false);
    await delivery.complete({ content: 'ignored', calls: [] });
    assert.equal(res.text(), snap);
  }

  // 6. Non-monotonic reset safety
  {
    const res = new MockRes();
    const delivery = createGeminiResponseDelivery({ res, model: 'gemini-neon', streamFormat: 'sse' });
    await delivery.accept({ content: 'short' });
    await delivery.accept({ reset: true, sameResponseIdentity: true });
    assert.equal(delivery.hasContent, false);
    await delivery.accept({ content: 'a'.repeat(2100) });
    await assert.rejects(
      () => delivery.accept({ reset: true, sameResponseIdentity: true }),
      (err) => err?.code === 'NON_MONOTONIC_NATIVE_RESPONSE' && err?.status === 502,
    );
    delivery.close();
  }

  // 7. Duplicate ?alt=sse query parameter rejected
  failWith(
    () => parseGeminiRoute('POST', '/v1beta/models/gemini-neon:streamGenerateContent', new URL('http://127.0.0.1/v1beta/models/gemini-neon:streamGenerateContent?alt=sse&alt=sse')),
    'UNSUPPORTED_QUERY_PARAMETER',
    400,
  );

  // 8. /upload/v1beta* and /upload/v1/files* match Gemini paths as unsupported (leaving /v1/files OpenAI)
  for (const [p, expectedVer] of [
    ['/upload/v1beta', 'v1beta'],
    ['/upload/v1beta/files', 'v1beta'],
    ['/upload/v1beta/files/abc', 'v1beta'],
    ['/upload/v1/files', 'v1'],
    ['/upload/v1/files/abc', 'v1'],
  ]) {
    assert.equal(isGeminiPath(p), true, p);
    const parsed = parseGeminiRoute('POST', p, new URL(`http://127.0.0.1${p}`));
    assert.equal(parsed.action, 'unsupported');
    assert.equal(parsed.apiVersion, expectedVer);
    assert.equal(parsed.templatePath, `/${expectedVer}/[unsupported]`);
  }
  assert.equal(isGeminiPath('/v1/files'), false);

  // 9. isGoogleFilesApiUri rejects /v1alpha/files/* and /upload/v1{,beta}/files/* with 400 UNSUPPORTED_FILE_URI
  for (const badFilesUri of [
    'https://generativelanguage.googleapis.com/v1alpha/files/abc123',
    'https://generativelanguage.googleapis.com/upload/v1beta/files/abc123',
    'https://generativelanguage.googleapis.com/upload/v1/files',
  ]) {
    failWith(
      () =>
        normalizeGeminiGenerateRequest(
          { contents: [{ parts: [{ fileData: { fileUri: badFilesUri } }] }] },
          { modelParam: 'gemini-neon' },
        ),
      'UNSUPPORTED_FILE_URI',
      400,
    );
  }

  // 10. nativeYoutubeEnabled: false fails fast with 403 NATIVE_YOUTUBE_DISABLED even on disallowed modes
  failWith(
    () =>
      normalizeGeminiGenerateRequest(
        {
          contents: [
            {
              role: 'user',
              parts: [
                { text: 'Summarize' },
                { fileData: { mimeType: 'video/mp4', fileUri: 'https://www.youtube.com/watch?v=dQw4w9WgXcQ' } },
              ],
            },
          ],
          generationConfig: { thinkingConfig: { thinkingLevel: 'LOW' } },
        },
        { modelParam: 'gemini-carbon', nativeYoutubeEnabled: false },
      ),
    'NATIVE_YOUTUBE_DISABLED',
    403,
  );
});

