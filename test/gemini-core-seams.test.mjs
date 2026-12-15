import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { EventEmitter } from 'node:events';
import { lengthDelimited as m, varintField as v } from '../native-wire/protobuf.mjs';
import { Security } from '../src/gateway/security.mjs';
import { StateStore } from '../src/gateway/state.mjs';
import {
  TOKENS_PER_IMAGE,
  estimateUsage,
  toResponsesUsage,
  toGeminiUsageMetadata,
  toGeminiCountTokensResponse,
} from '../src/openai-usage.mjs';
import {
  normalizeChatResponseFormat,
  normalizeResponsesText,
  buildStructuredOutputInstruction,
  validateStructuredOutputText,
} from '../src/gateway/structured-output.mjs';
import {
  CITATION_LIMITS,
  INTERNAL_RAW_ANSWER,
  mapNativeSearchAnnotations,
  extractNativeSearchSources,
  mapNativeSearchGroundingMetadata,
} from '../src/gateway/native-search-citations.mjs';
import { runNativeToolTurn } from '../src/gateway/native-search-diagnostic.mjs';
import {
  normalizeImageGenerationRequest,
  generateNativeImageAsset,
  runNativeImageGeneration,
} from '../src/gateway/native-image-generation.mjs';
import { RequestResumption } from '../src/gateway/request-resumption.mjs';
import { NativeDirectProvider } from '../src/native-provider.mjs';
import { CANONICAL_BUILT, buildCanonicalPrompt } from '../src/openai-contract.mjs';

const TINY_PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
  'base64',
);
const SAMPLE_GG_DL_URL =
  'https://lh3.googleusercontent.com/gg-dl/AHlF8Zd67UPyNJ2cZ3oxuGpSvcXEoJqncSx0qgU0EyrCoCl_PjMmaWHt';

function makeStore(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gemini-core-seams-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const store = new StateStore(path.join(dir, 'state.json'));
  const k1 = store.createKey('Key One');
  const k2 = store.createKey('Key Two');
  return { store, k1, k2 };
}

function makeNativeTextFrame({
  text = 'Synthetic answer',
  mode = 3,
  thinking = 2,
  attribution = 'Used 4 Neon High model',
  toolStatuses = [],
  citations = [],
  webSources = [],
} = {}) {
  const modelParts = [
    m(1, Buffer.from('synthetic-response')),
    m(2, m(1, Buffer.from(text))),
    ...citations,
    ...webSources,
  ];
  const inner = [
    m(1, Buffer.concat(modelParts)),
    ...toolStatuses,
    ...(attribution ? [m(30, Buffer.from(attribution))] : []),
    v(9, 1),
    v(11, 0),
    v(31, 0),
    v(41, mode),
    v(42, thinking),
  ];
  return m(1003, m(1, Buffer.concat(inner)));
}

function toolStatusField(fieldNumber, toolId, stateEnum = 2) {
  return m(fieldNumber, m(2, Buffer.concat([m(1, Buffer.from(toolId)), v(3, stateEnum)])));
}

function citationProto({ startIndex, endIndex, url, title }) {
  return m(
    6,
    Buffer.concat([
      ...(startIndex !== undefined ? [v(1, startIndex)] : []),
      ...(endIndex !== undefined ? [v(2, endIndex)] : []),
      ...(url !== undefined ? [m(3, Buffer.from(url))] : []),
      ...(title !== undefined ? [m(5, Buffer.from(title))] : []),
    ]),
  );
}

function webSourceProto({ url, title, forceAccount = false }) {
  const action = Buffer.concat([
    m(1, Buffer.from(url)),
    ...(forceAccount ? [v(2, 1)] : []),
  ]);
  return m(
    14,
    Buffer.concat([
      ...(title ? [m(5, Buffer.from(title))] : []),
      m(8, action),
    ]),
  );
}

function buildImageGenFrame({ text, url = SAMPLE_GG_DL_URL } = {}) {
  const dims = Buffer.concat([v(1, 512), v(2, 512), v(3, TINY_PNG.length)]);
  const asset = Buffer.concat([
    m(4, Buffer.from(url)),
    m(12, Buffer.from('image/png')),
    m(16, dims),
  ]);
  const content31 = Buffer.concat([
    m(1, m(4, asset)),
    m(4, m(19, Buffer.from('imagen_default.ultra'))),
    m(9, Buffer.from('im_core_seam_1')),
  ]);
  const genImg = Buffer.concat([
    m(1, Buffer.from(url)),
    m(3, m(1, content31)),
    m(8, m(12, Buffer.from('image/png'))),
    m(10, Buffer.from('im_core_seam_1')),
  ]);
  const modelResp = Buffer.concat([
    m(1, Buffer.from('rc_img_seam')),
    m(2, m(1, Buffer.from(text))),
    m(5, m(1, m(21, m(1, genImg)))),
  ]);
  return m(
    1003,
    m(
      1,
      Buffer.concat([
        m(1, modelResp),
        v(9, 1),
        m(30, Buffer.from('Used Nano Banana 3 model')),
        m(52, Buffer.from('Nano Banana 3')),
      ]),
    ),
  );
}

test('Security.geminiApiOwner accepts x-goog-api-key, Bearer, and ?key= while enforcing conflict, duplicate, and cookie isolation', (t) => {
  const { store, k1, k2 } = makeStore(t);
  const security = new Security(store);
  const adminSession = security.issueSession('127.0.0.1');
  const plainUrl = new URL('http://127.0.0.1/v1beta/models/gemini-neon:generateContent');

  // Single carriers
  assert.equal(security.geminiApiOwner({ headers: { 'x-goog-api-key': ` ${k1.key} ` } }, plainUrl), k1.id);
  assert.equal(security.geminiApiOwner({ headers: { authorization: `Bearer ${k1.key}` } }, plainUrl), k1.id);
  assert.equal(
    security.geminiApiOwner({ headers: {} }, new URL(`http://127.0.0.1/v1beta/models?key=${encodeURIComponent(k1.key)}`)),
    k1.id,
  );

  // Matching multi-carrier and identical duplicate rawHeaders
  assert.equal(
    security.geminiApiOwner(
      {
        headers: { 'x-goog-api-key': k1.key, authorization: `Bearer ${k1.key}` },
        rawHeaders: ['x-goog-api-key', k1.key, 'x-goog-api-key', k1.key, 'Authorization', `Bearer ${k1.key}`],
      },
      new URL(`http://127.0.0.1/v1beta/models?key=${encodeURIComponent(k1.key)}`),
    ),
    k1.id,
  );

  // Conflicting carriers never leak key values
  const assertConflict = (fn) => {
    assert.throws(fn, (err) => {
      assert.equal(err.status, 401);
      assert.equal(err.code, 'CONFLICTING_API_KEY');
      assert.ok(!err.message.includes(k1.key));
      assert.ok(!err.message.includes(k2.key));
      return true;
    });
  };
  assertConflict(() =>
    security.geminiApiOwner({ headers: { 'x-goog-api-key': k1.key, authorization: `Bearer ${k2.key}` } }, plainUrl),
  );
  assertConflict(() =>
    security.geminiApiOwner(
      { headers: { 'x-goog-api-key': k1.key } },
      new URL(`http://127.0.0.1/v1beta/models?key=${encodeURIComponent(k2.key)}`),
    ),
  );
  assertConflict(() =>
    security.geminiApiOwner(
      { headers: { authorization: `Bearer ${k1.key}` } },
      new URL(`http://127.0.0.1/v1beta/models?key=${encodeURIComponent(k2.key)}`),
    ),
  );
  assertConflict(() =>
    security.geminiApiOwner({ headers: { 'x-goog-api-key': [k1.key, k2.key] } }, plainUrl),
  );
  assertConflict(() =>
    security.geminiApiOwner(
      {
        headers: { 'x-goog-api-key': `${k1.key}, ${k2.key}` },
        rawHeaders: ['x-goog-api-key', k1.key, 'x-goog-api-key', k2.key],
      },
      plainUrl,
    ),
  );

  // Duplicate ?key= throws 400 DUPLICATE_API_KEY even when identical
  for (const dupUrl of [
    new URL(`http://127.0.0.1/v1beta/models?key=${encodeURIComponent(k1.key)}&key=${encodeURIComponent(k2.key)}`),
    new URL(`http://127.0.0.1/v1beta/models?key=${encodeURIComponent(k1.key)}&key=${encodeURIComponent(k1.key)}`),
  ]) {
    assert.throws(
      () => security.geminiApiOwner({ headers: {} }, dupUrl),
      { code: 'DUPLICATE_API_KEY', status: 400 },
    );
  }

  // Empty, malformed, unknown, missing, and admin-cookie-only fail with 401 INVALID_API_KEY
  for (const [req, url] of [
    [{ headers: {} }, plainUrl],
    [{ headers: { cookie: `gateway_admin=${adminSession.token}` } }, plainUrl],
    [{ headers: { 'x-goog-api-key': '   ' } }, plainUrl],
    [{ headers: { 'x-goog-api-key': '' } }, plainUrl],
    [{ headers: { authorization: 'Basic dXNlcjpwYXNz' } }, plainUrl],
    [{ headers: { authorization: 'Bearer   ' } }, plainUrl],
    [{ headers: { 'x-goog-api-key': k1.key, authorization: 'Basic bad' } }, plainUrl],
    [{ headers: {} }, new URL('http://127.0.0.1/v1beta/models?key=')],
    [{ headers: { 'x-goog-api-key': 'gsk_nonexistent' } }, plainUrl],
  ]) {
    assert.throws(() => security.geminiApiOwner(req, url), { code: 'INVALID_API_KEY', status: 401 });
  }

  // Existing apiOwner remains unchanged (Bearer-only)
  assert.equal(security.apiOwner({ headers: { authorization: `Bearer ${k1.key}` } }), k1.id);
  assert.throws(() => security.apiOwner({ headers: { 'x-goog-api-key': k1.key } }), { code: 'INVALID_API_KEY', status: 401 });
});

test('openai-usage exports toGeminiUsageMetadata and toGeminiCountTokensResponse without breaking existing helpers', () => {
  const plain = estimateUsage({ promptChars: 350, outputBytes: 70 });
  assert.deepEqual(toGeminiUsageMetadata(plain), {
    promptTokenCount: 100,
    candidatesTokenCount: 20,
    totalTokenCount: 120,
  });
  assert.equal('cachedContentTokenCount' in toGeminiUsageMetadata(plain), false);

  const cached = estimateUsage({ promptChars: 350, outputBytes: 70, cachedPromptChars: 140 });
  assert.deepEqual(toGeminiUsageMetadata(cached), {
    promptTokenCount: 100,
    candidatesTokenCount: 20,
    totalTokenCount: 120,
    cachedContentTokenCount: 40,
  });

  // Also supports flat cached_tokens field
  assert.deepEqual(
    toGeminiUsageMetadata({ prompt_tokens: 10, completion_tokens: 5, total_tokens: 15, cached_tokens: 4 }),
    { promptTokenCount: 10, candidatesTokenCount: 5, totalTokenCount: 15, cachedContentTokenCount: 4 },
  );
  assert.equal(toGeminiUsageMetadata(null), null);

  // toGeminiCountTokensResponse
  const textAndImages = estimateUsage({ promptChars: 35, imageCount: 2, outputBytes: 0 });
  assert.deepEqual(toGeminiCountTokensResponse(textAndImages, { imageCount: 2 }), {
    totalTokens: 10 + 2 * TOKENS_PER_IMAGE,
    promptTokensDetails: [
      { modality: 'TEXT', tokenCount: 10 },
      { modality: 'IMAGE', tokenCount: 2 * TOKENS_PER_IMAGE },
    ],
  });

  const textOnly = estimateUsage({ promptChars: 35, imageCount: 0 });
  assert.deepEqual(toGeminiCountTokensResponse(textOnly), {
    totalTokens: 10,
    promptTokensDetails: [{ modality: 'TEXT', tokenCount: 10 }],
  });

  const imageOnly = estimateUsage({ promptChars: 0, imageCount: 1 });
  assert.deepEqual(toGeminiCountTokensResponse(imageOnly, { imageCount: 1 }), {
    totalTokens: TOKENS_PER_IMAGE,
    promptTokensDetails: [{ modality: 'IMAGE', tokenCount: TOKENS_PER_IMAGE }],
  });

  const empty = estimateUsage({ promptChars: 0, imageCount: 0 });
  assert.deepEqual(toGeminiCountTokensResponse(empty), { totalTokens: 0 });

  // Existing toResponsesUsage unchanged
  assert.deepEqual(toResponsesUsage(cached), {
    input_tokens: 100,
    output_tokens: 20,
    total_tokens: 120,
    estimated: true,
    input_tokens_details: { cached_tokens: 40 },
  });
});

test('structured-output supports json_value for any JSON root value while keeping OpenAI json_object plainObject-only', () => {
  const instruction = buildStructuredOutputInstruction({ type: 'json_value' });
  assert.match(instruction, /json_value/);
  assert.match(instruction, /object, array, string, number, boolean, or null/i);

  for (const sample of ['{"a":1}', '[1, "two", true]', '"hello"', '42', 'false', 'null']) {
    assert.equal(validateStructuredOutputText(sample, { type: 'json_value' }), sample);
  }
  assert.equal(
    validateStructuredOutputText('```json\n[1, 2, 3]\n```', { type: 'json_value' }),
    '[1, 2, 3]',
  );
  assert.throws(
    () => validateStructuredOutputText('not valid json', { type: 'json_value' }),
    { code: 'INVALID_STRUCTURED_OUTPUT_JSON', status: 502 },
  );
  assert.throws(
    () => validateStructuredOutputText('[1, 2] trailing', { type: 'json_value' }),
    { code: 'INVALID_STRUCTURED_OUTPUT_JSON', status: 502 },
  );

  // Existing OpenAI contracts unchanged
  assert.throws(
    () => validateStructuredOutputText('[1, 2, 3]', { type: 'json_object' }),
    { code: 'STRUCTURED_OUTPUT_SCHEMA_MISMATCH', status: 502 },
  );
  assert.throws(() => normalizeChatResponseFormat({ type: 'json_value' }), { code: 'INVALID_RESPONSE_FORMAT', status: 400 });
  assert.throws(() => normalizeResponsesText({ format: { type: 'json_value' } }), { code: 'INVALID_RESPONSE_FORMAT', status: 400 });
});

test('mapNativeSearchGroundingMetadata emits UTF-8 byte offsets for CJK/emoji, merges duplicate segments, and enforces safety filters', () => {
  // '你好' (6 bytes, 2 UTF-16) + '🌍' (4 bytes, 2 UTF-16) + '世界' (6 bytes, 2 UTF-16) = 16 UTF-8 bytes
  const answerText = '你好🌍世界';
  const rawAnswer = '你好[span_0](start_span)🌍世[span_0](end_span)界';
  const rawStart = Buffer.byteLength('你好[span_0](start_span)', 'utf8');
  const rawEnd = rawStart + Buffer.byteLength('🌍世', 'utf8');

  const report = {
    lastTextFrameIndex: 2,
    [INTERNAL_RAW_ANSWER]: rawAnswer,
    citations: [
      // Stale frame should be excluded
      { frameIndex: 1, startIndex: 0, endIndex: 6, link: 'https://stale.example/page', title: 'Stale' },
      // Unsafe and forceAccount URLs excluded
      { frameIndex: 2, startIndex: 0, endIndex: 6, link: 'http://127.0.0.1/secret', title: 'Local' },
      { frameIndex: 2, startIndex: 0, endIndex: 6, link: 'https://private.example/doc', title: 'Private' },
      // Two safe citations sharing the exact same span (added in order: A then B, then A again)
      { frameIndex: 2, startIndex: rawStart, endIndex: rawEnd, link: 'https://alpha.example/article', untrustedHtmlTitle: '<b>Alpha</b> Title' },
      { frameIndex: 2, startIndex: rawStart, endIndex: rawEnd, link: 'https://beta.example/article', title: 'Beta Title' },
      { frameIndex: 2, startIndex: rawStart, endIndex: rawEnd, link: 'https://ALPHA.EXAMPLE/article', title: 'Alpha Duplicate' },
      // Another span referencing Beta first then Alpha to verify ascending chunk indices
      { frameIndex: 2, startIndex: 0, endIndex: 6, link: 'https://beta.example/article', title: 'Beta Title' },
      { frameIndex: 2, startIndex: 0, endIndex: 6, link: 'https://alpha.example/article', title: 'Alpha Title' },
    ],
    webSources: [
      { frameIndex: 2, url: 'https://private.example/doc', forceAccount: true, sourceTitle: 'Private' },
      { frameIndex: 2, url: 'https://gamma.example/extra', sourceTitle: 'Gamma\tSource\nName' },
    ],
  };

  const metadata = mapNativeSearchGroundingMetadata(answerText, report);
  assert.ok(metadata);
  assert.deepEqual(metadata.groundingChunks, [
    { web: { uri: 'https://alpha.example/article', title: 'Alpha Title' } },
    { web: { uri: 'https://beta.example/article', title: 'Beta Title' } },
    { web: { uri: 'https://gamma.example/extra', title: 'Gamma Source Name' } },
  ]);

  const expectedStart = Buffer.byteLength('你好', 'utf8'); // 6
  const expectedEnd = Buffer.byteLength('你好🌍世', 'utf8'); // 13
  assert.deepEqual(metadata.groundingSupports, [
    {
      segment: { partIndex: 0, startIndex: expectedStart, endIndex: expectedEnd, text: '🌍世' },
      groundingChunkIndices: [0, 1],
    },
    {
      segment: { partIndex: 0, startIndex: 0, endIndex: 6, text: '你好' },
      groundingChunkIndices: [0, 1],
    },
  ]);

  // Verify byte offsets slice the exact UTF-8 buffer back to segment.text
  const utf8Buf = Buffer.from(answerText, 'utf8');
  for (const support of metadata.groundingSupports) {
    assert.equal(
      utf8Buf.subarray(support.segment.startIndex, support.segment.endIndex).toString('utf8'),
      support.segment.text,
    );
  }

  // Empty/all-filtered returns undefined
  assert.equal(
    mapNativeSearchGroundingMetadata('Hello', {
      lastTextFrameIndex: 1,
      citations: [{ frameIndex: 1, startIndex: 0, endIndex: 5, link: 'http://localhost/x' }],
      webSources: [],
    }),
    undefined,
  );

  // Chunks without spans omit groundingSupports
  assert.deepEqual(
    mapNativeSearchGroundingMetadata('Hello world', {
      lastTextFrameIndex: 1,
      citations: [],
      webSources: [{ frameIndex: 1, url: 'https://docs.example/ref', sourceTitle: 'Docs' }],
    }),
    {
      groundingChunks: [{ web: { uri: 'https://docs.example/ref', title: 'Docs' } }],
    },
  );

  // 64-entry cap enforced
  const manySources = Array.from({ length: 80 }, (_, idx) => ({
    frameIndex: 1,
    url: `https://site-${idx}.example/page`,
    sourceTitle: `Site ${idx}`,
  }));
  const capped = mapNativeSearchGroundingMetadata('Hello', { lastTextFrameIndex: 1, citations: [], webSources: manySources });
  assert.equal(capped.groundingChunks.length, CITATION_LIMITS.MAX_ANNOTATIONS);

  // Existing OpenAI citation mappers remain unaffected
  const openaiAnnotations = mapNativeSearchAnnotations(answerText, report);
  assert.equal(openaiAnnotations[0].start_index, 2); // UTF-16 offset
  assert.equal(openaiAnnotations[0].end_index, 5);   // UTF-16 offset
  assert.equal(extractNativeSearchSources(report).length, 3);
});

test('runNativeToolTurn enforces strict default, supports allow_unobserved_native_search, attaches groundingMetadata, and merges ignoredTokenParameters', async () => {
  const makeProvider = (frameBytes) =>
    new NativeDirectProvider(
      { getValidAccessToken: async () => 'synthetic-token' },
      {
        openTurn: () => ({
          cancel() {},
          events: (async function* () {
            yield { type: 'frame', bytes: frameBytes };
            yield { type: 'end', httpStatus: 200, grpcStatus: 0 };
          })(),
        }),
      },
    );

  const makeBody = (extra = {}) => {
    const base = {
      model: 'gemini-neon',
      messages: [{ role: 'user', content: 'Latest news?' }],
      tools: [],
      thinking_level: 2,
      native_search: true,
      ...extra,
    };
    base[CANONICAL_BUILT] = { ...buildCanonicalPrompt(base), allowAutoModel: false };
    return base;
  };

  // 1. Default strict mode rejects unobserved google tool
  const unobservedFrame = makeNativeTextFrame({ text: 'Direct answer without search' });
  await assert.rejects(
    runNativeToolTurn({
      provider: makeProvider(unobservedFrame),
      accountId: 'acc-1',
      body: makeBody(),
      onDelta: async () => {},
      context: { timeoutMs: 5000 },
    }),
    { code: 'NATIVE_SEARCH_NOT_OBSERVED', status: 502 },
  );

  // 2. allow_unobserved_native_search: true proceeds cleanly without nativeSearch/groundingMetadata/annotations
  const unobservedResult = await runNativeToolTurn({
    provider: makeProvider(unobservedFrame),
    accountId: 'acc-1',
    body: makeBody({ allow_unobserved_native_search: true, ignored_token_parameters: ['maxOutputTokens'] }),
    onDelta: async () => {},
    context: { timeoutMs: 5000 },
  });
  assert.equal(unobservedResult.content, 'Direct answer without search');
  assert.equal('nativeSearch' in unobservedResult, false);
  assert.equal('groundingMetadata' in unobservedResult, false);
  assert.equal('annotations' in unobservedResult, false);
  assert.deepEqual(unobservedResult.ignoredTokenParameters, ['maxOutputTokens']);

  // 3. allow_unobserved_native_search: true still rejects foreign native tool status
  const foreignToolFrame = makeNativeTextFrame({
    text: 'Foreign tool output',
    toolStatuses: [toolStatusField(8, 'maps_tool', 2)],
  });
  await assert.rejects(
    runNativeToolTurn({
      provider: makeProvider(foreignToolFrame),
      accountId: 'acc-1',
      body: makeBody({ allow_unobserved_native_search: true }),
      onDelta: async () => {},
      context: { timeoutMs: 5000 },
    }),
    { code: 'UNSUPPORTED_NATIVE_TOOL_REPORT', status: 502 },
  );

  // 4. Observed google tool emits both nativeSearch and groundingMetadata (with UTF-8 offsets) + merged ignoredTokenParameters
  const answer = '東京☀️晴れ';
  const startByte = Buffer.byteLength('東京', 'utf8');
  const endByte = startByte + Buffer.byteLength('☀️晴', 'utf8');
  const observedFrame = makeNativeTextFrame({
    text: answer,
    toolStatuses: [toolStatusField(8, 'google', 2)],
    citations: [citationProto({ startIndex: startByte, endIndex: endByte, url: 'https://weather.example/tokyo', title: 'Tokyo Weather' })],
    webSources: [webSourceProto({ url: 'https://weather.example/tokyo', title: 'Tokyo Weather' })],
  });
  const observedResult = await runNativeToolTurn({
    provider: makeProvider(observedFrame),
    accountId: 'acc-1',
    body: makeBody({ max_tokens: 128, ignored_token_parameters: ['maxOutputTokens', 'max_tokens'] }),
    onDelta: async () => {},
    context: { timeoutMs: 5000 },
  });
  assert.equal(observedResult.nativeSearch.googleToolReported, true);
  assert.deepEqual(observedResult.groundingMetadata, {
    groundingChunks: [{ web: { uri: 'https://weather.example/tokyo', title: 'Tokyo Weather' } }],
    groundingSupports: [
      {
        segment: { partIndex: 0, startIndex: startByte, endIndex: endByte, text: '☀️晴' },
        groundingChunkIndices: [0],
      },
    ],
  });
  assert.deepEqual(observedResult.ignoredTokenParameters, ['max_tokens', 'maxOutputTokens']);
});

test('native-image-generation exposes sanitized cleanedText from generateNativeImageAsset and runNativeImageGeneration', async () => {
  const normalized = normalizeImageGenerationRequest({ prompt: 'A red cat' });

  const makeTurnWithText = (text) => () => ({
    cancel() {},
    events: (async function* () {
      yield { type: 'frame', bytes: buildImageGenFrame({ text }) };
      yield { type: 'end', httpStatus: 200, grpcStatus: 0 };
    })(),
  });

  // Caption with placeholder URL stripped and sensitive email sanitized
  const generated = await generateNativeImageAsset('synthetic-oauth-token', normalized, {
    openTurn: makeTurnWithText('Here is your red cat.\n\nhttp://googleusercontent.com/generated_image_content/0\n'),
  });
  assert.equal(generated.text, 'Here is your red cat.');

  const fullResult = await runNativeImageGeneration('synthetic-oauth-token', normalized, {
    openTurn: makeTurnWithText('Caption with contact user@example.com http://googleusercontent.com/image_generation_content/1'),
    downloadImage: async () => ({ data: TINY_PNG, mimeType: 'image/png', width: 1, height: 1 }),
  });
  assert.equal(fullResult.text, 'Caption with contact [email redacted]');
  assert.equal(fullResult.images.length, 1);

  // Placeholder-only text yields null
  const placeholderOnly = await runNativeImageGeneration('synthetic-oauth-token', normalized, {
    openTurn: makeTurnWithText('\n\nhttp://googleusercontent.com/generated_image_content/0\n\n'),
    downloadImage: async () => ({ data: TINY_PNG, mimeType: 'image/png', width: 1, height: 1 }),
  });
  assert.equal(placeholderOnly.text, null);
});

test('RequestResumption accepts explicit streaming boolean for routes without body.stream', async () => {
  const registry = new RequestResumption();
  const makeWire = () => {
    const req = new EventEmitter();
    req.headers = {};
    const res = new EventEmitter();
    res.writableEnded = false;
    res.destroyed = false;
    res.headers = {};
    res.chunks = [];
    res.setHeader = (k, v) => { res.headers[k.toLowerCase()] = v; };
    res.writeHead = (status, hdrs = {}) => {
      res.statusCode = status;
      for (const [k, v] of Object.entries(hdrs)) res.headers[k.toLowerCase()] = v;
    };
    res.write = (chunk) => { res.chunks.push(Buffer.from(chunk).toString('utf8')); return true; };
    res.end = (chunk) => {
      if (chunk !== undefined) res.write(chunk);
      res.writableEnded = true;
      res.emit('finish');
    };
    return { req, res };
  };

  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const geminiBody = { contents: [{ role: 'user', parts: [{ text: 'hello' }] }] }; // no body.stream
  const leader = makeWire();
  const follower = makeWire();

  const p1 = registry.run(
    { ...leader, owner: 'owner-1', sessionId: 'sess-1', route: 'gemini:gemini-neon:streamGenerateContent:sse', body: geminiBody, streaming: true },
    async (_req, sharedRes) => {
      sharedRes.writeHead(200, { 'content-type': 'text/event-stream' });
      sharedRes.write('data: {"chunk":1}\n\n');
      await gate;
      sharedRes.write('data: {"chunk":2}\n\n');
      sharedRes.end();
    },
  );

  // Leader receives chunk 1 live before completion
  assert.deepEqual(leader.res.chunks, ['data: {"chunk":1}\n\n']);
  assert.equal(leader.res.headers['x-gemini-request-resumed'], 'false');

  // Concurrent follower attaches live and immediately receives buffered chunk 1
  const p2 = registry.run(
    { ...follower, owner: 'owner-1', sessionId: 'sess-1', route: 'gemini:gemini-neon:streamGenerateContent:sse', body: geminiBody, streaming: true },
    async () => { assert.fail('follower must not invoke execute'); },
  );
  assert.deepEqual(follower.res.chunks, ['data: {"chunk":1}\n\n']);
  assert.equal(follower.res.headers['x-gemini-request-resumed'], 'true');

  release();
  await Promise.all([p1, p2]);
  assert.deepEqual(leader.res.chunks, ['data: {"chunk":1}\n\n', 'data: {"chunk":2}\n\n']);
  assert.deepEqual(follower.res.chunks, ['data: {"chunk":1}\n\n', 'data: {"chunk":2}\n\n']);

  // Explicit streaming: false overrides body.stream: true
  const buffered = makeWire();
  let releaseBuffered;
  const bufferedGate = new Promise((resolve) => { releaseBuffered = resolve; });
  const p3 = registry.run(
    { ...buffered, owner: 'owner-1', sessionId: 'sess-2', route: 'buffered', body: { stream: true }, streaming: false },
    async (_req, sharedRes) => {
      sharedRes.writeHead(200, { 'content-type': 'application/json' });
      sharedRes.write('{"part":1}');
      await bufferedGate;
      sharedRes.end();
    },
  );
  assert.deepEqual(buffered.res.chunks, []);
  releaseBuffered();
  await p3;
  assert.deepEqual(buffered.res.chunks, ['{"part":1}']);
  registry.close();
});

test('NativeDirectProvider unions body.ignored_token_parameters and validates json_value structured outputs', async () => {
  const provider = new NativeDirectProvider(
    { getValidAccessToken: async () => 'synthetic-token' },
    {
      openTurn: () => ({
        cancel() {},
        events: (async function* () {
          yield { type: 'frame', bytes: makeNativeTextFrame({ text: '```json\n["one", 2, true]\n```' }) };
          yield { type: 'end', httpStatus: 200, grpcStatus: 0 };
        })(),
      }),
    },
  );

  const preNormalizedBody = {
    model: 'gemini-neon',
    messages: [{ role: 'user', content: 'Return a JSON array' }],
    tools: [],
    thinking_level: 2,
    max_tokens: 64,
    ignored_token_parameters: ['maxOutputTokens', 'max_tokens'],
    response_format: { type: 'json_value' },
  };
  preNormalizedBody[CANONICAL_BUILT] = { ...buildCanonicalPrompt(preNormalizedBody), allowAutoModel: false };

  const deltas = [];
  const result = await provider.runTurn(
    'acc-1',
    preNormalizedBody,
    async (ev) => { deltas.push(ev); },
    { preNormalized: true, incrementalOutput: true },
  );

  assert.equal(result.content, '["one", 2, true]');
  assert.deepEqual(result.ignoredTokenParameters, ['max_tokens', 'maxOutputTokens']);
  assert.equal(deltas.length, 1);
  assert.deepEqual(deltas[0].response.ignoredTokenParameters, ['max_tokens', 'maxOutputTokens']);
});
