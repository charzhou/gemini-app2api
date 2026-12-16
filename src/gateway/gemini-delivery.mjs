/** Gemini GenAI response delivery (JSON, SSE without `[DONE]`, and chunked JSON array).
 * Mirrors `src/gateway/response-delivery.mjs` commit boundaries, 2,048 B prefix hold,
 * SSE keepalive deferral (strictly disabled on JSON-array streaming), and partial-output policy.
 */
import crypto from 'node:crypto';
import { plainObject, protocolError as fault, parseBoundedJson } from '../tool-protocol.mjs';
import { estimateUsage as estimateTokenUsage, toGeminiUsageMetadata, TOKENS_PER_IMAGE } from '../openai-usage.mjs';
import { canCompleteInterruptedOutput } from './output-recovery.mjs';
import { geminiErrorPayload } from './gemini-contract.mjs';

const MAX = 8 * 1024 * 1024;
const PREFIX_BYTES = 2048;

const commonPrefixBytes = (prior, next) => {
  const limit = Math.min(prior.length, next.length);
  let i = 0;
  while (i < limit && prior.charCodeAt(i) === next.charCodeAt(i)) i++;
  return Buffer.byteLength(prior.slice(0, i));
};

function abortReasonFault(signal) {
  return signal?.reason?.code === 'REQUEST_DEADLINE'
    ? fault('NATIVE_TURN_TIMEOUT', 504)
    : fault('REQUEST_CANCELLED', 499);
}

async function writeChunk(res, chunk, signal = null, writeTimeoutMs = 30000, onWrite = null) {
  if (res.destroyed || res.writableEnded) throw fault('REQUEST_CANCELLED', 499);
  const flushed = res.write(chunk);
  if (typeof onWrite === 'function') try { onWrite(); } catch {}
  if (flushed !== false) return;
  if (signal?.aborted) {
    if (!res.destroyed && !res.writableEnded) res.destroy?.();
    throw abortReasonFault(signal);
  }
  await new Promise((resolve, reject) => {
    let timer = null;
    const cleanup = () => {
      if (timer !== null) clearTimeout(timer);
      res.off?.('drain', drain);
      res.off?.('close', close);
      res.off?.('error', close);
      signal?.removeEventListener?.('abort', onAbort);
    };
    const drain = () => { cleanup(); resolve(); };
    const close = () => { cleanup(); reject(fault('REQUEST_CANCELLED', 499)); };
    const onAbort = () => {
      cleanup();
      if (!res.destroyed && !res.writableEnded) res.destroy?.();
      reject(abortReasonFault(signal));
    };
    const onTimeout = () => {
      cleanup();
      if (!res.destroyed && !res.writableEnded) res.destroy?.();
      reject(fault('NATIVE_TURN_TIMEOUT', 504));
    };
    res.once?.('drain', drain);
    res.once?.('close', close);
    res.once?.('error', close);
    signal?.addEventListener?.('abort', onAbort, { once: true });
    if (Number.isFinite(writeTimeoutMs) && writeTimeoutMs > 0) {
      timer = setTimeout(onTimeout, writeTimeoutMs);
    }
    if (res.destroyed || res.writableEnded) close();
    else if (signal?.aborted) onAbort();
  });
}

function toGeminiFunctionCallPart(call) {
  const fn = call?.function ?? call;
  const name = fn?.name;
  let args = {};
  if (typeof fn?.arguments === 'string') {
    args = parseBoundedJson(fn.arguments, { status: 502 });
  } else if (plainObject(fn?.arguments)) {
    args = fn.arguments;
  } else if (plainObject(call?.args)) {
    args = call.args;
  }
  const id = typeof call?.id === 'string' && call.id.length
    ? call.id
    : 'call_' + crypto.randomBytes(12).toString('hex');
  return {
    functionCall: {
      id,
      name,
      args,
    },
  };
}

const SAFE_IGNORED_HEADER_TOKEN_RE = /^[A-Za-z0-9_.-]{1,64}$/;
const MAX_IGNORED_HEADER_ENTRIES = 32;

function mergeIgnoredList(ignoredParameters, ignoredTokenParameters) {
  const merged = [];
  for (const list of [ignoredParameters, ignoredTokenParameters]) {
    if (!Array.isArray(list)) continue;
    for (const item of list) {
      if (
        typeof item === 'string' &&
        SAFE_IGNORED_HEADER_TOKEN_RE.test(item) &&
        !merged.includes(item)
      ) {
        merged.push(item);
        if (merged.length >= MAX_IGNORED_HEADER_ENTRIES) return merged;
      }
    }
  }
  return merged;
}

function buildGeminiHeaders(meta, { incomplete = false, extraHeaders = {} } = {}) {
  const allIgnored = mergeIgnoredList(meta.ignoredParameters, meta.ignoredTokenParameters);
  return {
    'X-Gemini-Usage': 'estimated',
    ...(Number.isSafeInteger(meta.resolvedModeCategory) ? { 'X-Native-Mode': String(meta.resolvedModeCategory) } : {}),
    ...(meta.requestedThinkingLevel !== undefined && meta.requestedThinkingLevel !== null
      ? { 'X-Requested-Thinking-Level': String(meta.requestedThinkingLevel) }
      : {}),
    ...(Number.isSafeInteger(meta.thinkingLevel) ? { 'X-Thinking-Level': String(meta.thinkingLevel) } : {}),
    ...(Array.isArray(meta.ignoredTokenParameters) && meta.ignoredTokenParameters.length
      ? { 'X-Gemini-Token-Limit': 'not-enforced' }
      : {}),
    ...(allIgnored.length ? { 'X-Gemini-Ignored-Parameters': allIgnored.join(', ') } : {}),
    ...(incomplete ? { 'X-Gemini-Incomplete': 'true' } : {}),
    ...extraHeaders,
  };
}

function normalizeResponseId(raw) {
  if (typeof raw === 'string' && raw.length) return raw;
  return 'resp_' + crypto.randomBytes(16).toString('hex');
}

export function createGeminiResponseDelivery(optionsOrRes = {}, maybeOptions = null) {
  const opts =
    maybeOptions && optionsOrRes && typeof optionsOrRes.writeHead === 'function'
      ? { ...maybeOptions, res: optionsOrRes }
      : optionsOrRes;

  const {
    res,
    model,
    streamFormat = null,
    responseId: explicitResponseId,
    promptChars = 0,
    imageCount = 0,
    ignoredParameters = [],
    ignoredTokenParameters = [],
    requestedThinkingLevel,
    thinkingLevel,
    deferEmptyStart = false,
    signal = null,
    writeTimeoutMs = 30000,
    keepaliveMs = 15000,
    keepaliveHeadersDelayMs = 45000,
    onFirstPublishedText = null,
  } = opts;

  if (streamFormat !== null && streamFormat !== undefined && streamFormat !== 'sse' && streamFormat !== 'json') {
    throw fault('UNSUPPORTED_QUERY_PARAMETER', 400);
  }
  const isSse = streamFormat === 'sse';
  const isJsonArray = streamFormat === 'json';
  const isStreaming = isSse || isJsonArray;

  let meta = {
    id: null,
    responseId: normalizeResponseId(explicitResponseId),
    model,
    requestedThinkingLevel: requestedThinkingLevel !== undefined ? requestedThinkingLevel : thinkingLevel,
    ignoredParameters: Array.isArray(ignoredParameters) ? [...ignoredParameters] : [],
    ignoredTokenParameters: Array.isArray(ignoredTokenParameters) ? [...ignoredTokenParameters] : [],
  };

  // Monotonic wire lifecycle: 'pending' -> 'comments_only' (SSE only) -> 'events_started' -> 'settled'.
  // discard() clears attempt buffers without rewinding wirePhase.
  let wirePhase = 'pending';
  let eventsEverStarted = false;
  let completedFlag = false;
  let incompleteFlag = false;
  let content = '';
  let calls = [];
  let bytes = 0;
  let publishedLength = 0;
  let publishedBytes = 0;
  let firstTextPublished = false;
  let jsonArrayOpened = false;
  let jsonChunkCount = 0;
  let lastEmittedUsage = null;
  let localHeadersSent = false;

  const noteFirstPublishedText = () => {
    if (firstTextPublished) return;
    firstTextPublished = true;
    if (typeof onFirstPublishedText === 'function') try { onFirstPublishedText(); } catch {}
  };

  let keepaliveTimer = null;
  let deferredHeaderTimer = null;

  const isSettled = () => wirePhase === 'settled';
  const hasWireHeaders = () => wirePhase === 'comments_only' || wirePhase === 'events_started';

  const stopDeferredHeaderTimer = () => {
    if (deferredHeaderTimer !== null) {
      clearTimeout(deferredHeaderTimer);
      deferredHeaderTimer = null;
    }
  };

  const stopKeepalive = () => {
    stopDeferredHeaderTimer();
    if (keepaliveTimer !== null) {
      clearTimeout(keepaliveTimer);
      keepaliveTimer = null;
    }
    res.off?.('close', stopKeepalive);
    res.off?.('error', stopKeepalive);
    signal?.removeEventListener?.('abort', stopKeepalive);
  };

  // Keepalive comments are ONLY legal on SSE (`?alt=sse`); strictly disabled on JSON-array streams.
  const armKeepalive = () => {
    if (!isSse || isSettled() || !hasWireHeaders() || !Number.isFinite(keepaliveMs) || keepaliveMs <= 0) return;
    if (keepaliveTimer !== null) clearTimeout(keepaliveTimer);
    keepaliveTimer = setTimeout(() => {
      keepaliveTimer = null;
      if (isSettled() || res.destroyed || res.writableEnded) { stopKeepalive(); return; }
      if (!res.writableNeedDrain) {
        try {
          if (typeof res.writeKeepalive === 'function') res.writeKeepalive(': keepalive\n\n');
          else res.write(': keepalive\n\n');
        } catch { stopKeepalive(); return; }
      }
      armKeepalive();
    }, keepaliveMs);
    keepaliveTimer.unref?.();
  };

  const writeStreamHeaders = ({ incomplete = false, extraHeaders = {} } = {}) => {
    if (res.headersSent || localHeadersSent) return;
    localHeadersSent = true;
    const baseHeaders = isSse
      ? {
          'Content-Type': 'text/event-stream; charset=utf-8',
          'Cache-Control': 'no-cache',
          Connection: 'keep-alive',
          'X-Accel-Buffering': 'no',
        }
      : {
          'Content-Type': 'application/json; charset=utf-8',
          'Cache-Control': 'no-cache',
          'X-Accel-Buffering': 'no',
        };
    res.writeHead(200, {
      ...baseHeaders,
      ...buildGeminiHeaders(meta, { incomplete, extraHeaders }),
    });
    res.flushHeaders?.();
  };

  const flushKeepaliveHeaders = () => {
    deferredHeaderTimer = null;
    if (!isSse || !deferEmptyStart || wirePhase !== 'pending' || res.headersSent || res.destroyed || res.writableEnded || signal?.aborted) return;
    try {
      res.removeHeader?.('X-Gemini-Provider-Attempts');
      res.removeHeader?.('X-Gemini-Failover-Count');
      res.removeHeader?.('X-Gemini-Failover-Reason');
      res.removeHeader?.('X-Gemini-Recovery-Errors');
      res.removeHeader?.('X-Gemini-Prefix-Cache');
      writeStreamHeaders({ extraHeaders: { 'X-Gemini-Keepalive-Headers': '1' } });
      wirePhase = 'comments_only';
      if (!res.writableNeedDrain) {
        if (typeof res.writeKeepalive === 'function') res.writeKeepalive(': keepalive\n\n');
        else res.write(': keepalive\n\n');
      }
      armKeepalive();
    } catch {
      stopKeepalive();
    }
  };

  if (isSse && deferEmptyStart && Number.isFinite(keepaliveHeadersDelayMs) && keepaliveHeadersDelayMs > 0) {
    res.once?.('close', stopKeepalive);
    res.once?.('error', stopKeepalive);
    signal?.addEventListener?.('abort', stopKeepalive, { once: true });
    deferredHeaderTimer = setTimeout(flushKeepaliveHeaders, keepaliveHeadersDelayMs);
    deferredHeaderTimer.unref?.();
  }

  let cachedPromptChars = 0;
  let cachedImageCount = 0;
  const setCachedPromptChars = (chars, images = 0) => {
    cachedPromptChars = Number.isFinite(chars) && chars > 0 ? Math.floor(chars) : 0;
    cachedImageCount = Number.isInteger(images) && images > 0 ? images : 0;
  };
  const estimateUsage = (outputBytes = bytes) =>
    estimateTokenUsage({ promptChars, imageCount, outputBytes, cachedPromptChars, cachedImageCount });

  const applyMeta = (identity) => {
    if (!identity || typeof identity !== 'object') return;
    const preserveResponseId = meta.responseId;
    const preserveIgnored = meta.ignoredParameters;
    const preserveIgnoredTokens = meta.ignoredTokenParameters;
    const preserveReqThinking = meta.requestedThinkingLevel;
    meta = {
      ...meta,
      ...identity,
      responseId: preserveResponseId,
      model: identity.model ?? meta.model,
      requestedThinkingLevel: preserveReqThinking !== undefined ? preserveReqThinking : identity.requestedThinkingLevel,
      ignoredParameters: mergeIgnoredList(preserveIgnored, identity.ignoredParameters),
      ignoredTokenParameters: mergeIgnoredList(preserveIgnoredTokens, identity.ignoredTokenParameters),
    };
  };

  const buildResponseChunk = ({ parts, finishReason = null, finishMessage = null, groundingMetadata = null, usageMetadata = null }) => {
    const candidate = {
      index: 0,
      content: {
        role: 'model',
        parts,
      },
      ...(finishReason ? { finishReason } : {}),
      ...(finishMessage ? { finishMessage } : {}),
      ...(groundingMetadata ? { groundingMetadata } : {}),
    };
    return {
      candidates: [candidate],
      ...(usageMetadata ? { usageMetadata } : {}),
      modelVersion: meta.model,
      responseId: meta.responseId,
    };
  };

  const emitChunk = async (payload, onWrite = null) => {
    const serialized = JSON.stringify(payload);
    if (isSse) {
      await writeChunk(res, `data: ${serialized}\n\n`, signal, writeTimeoutMs, onWrite);
      armKeepalive();
      return;
    }
    // JSON-array stream (`streamFormat === 'json'`)
    const prefix = jsonChunkCount === 0 ? '' : ',\n';
    jsonChunkCount++;
    await writeChunk(res, prefix + serialized, signal, writeTimeoutMs, onWrite);
  };

  async function start(identity, { incomplete = false } = {}) {
    if (isSettled()) return;
    if (wirePhase !== 'events_started' && identity) applyMeta(identity);
    if (!isStreaming || wirePhase === 'events_started') return;
    stopDeferredHeaderTimer();
    wirePhase = 'events_started';
    eventsEverStarted = true;
    writeStreamHeaders({ incomplete });
    res.off?.('close', stopKeepalive);
    res.off?.('error', stopKeepalive);
    res.once?.('close', stopKeepalive);
    res.once?.('error', stopKeepalive);
    if (isSse) armKeepalive();
    if (isJsonArray && !jsonArrayOpened) {
      jsonArrayOpened = true;
      await writeChunk(res, '[\n', signal, writeTimeoutMs);
    }
  }

  async function emitText(delta) {
    if (!isStreaming || !delta) return;
    await emitChunk(buildResponseChunk({ parts: [{ text: delta }] }), noteFirstPublishedText);
    publishedBytes += Buffer.byteLength(delta);
  }

  async function emitHeld() {
    if (!isStreaming || content.length <= publishedLength) return;
    const delta = content.slice(publishedLength);
    publishedLength = content.length;
    await emitText(delta);
  }

  async function finishJsonArrayIfNeeded() {
    if (isJsonArray && jsonArrayOpened) {
      await writeChunk(res, '\n]\n', signal, writeTimeoutMs);
    }
  }

  async function accept(event) {
    if (isSettled()) throw fault('OUTPUT_ALREADY_FINISHED', 502);
    if (event.reset) {
      if (event.sameResponseIdentity !== true || (isStreaming && (publishedBytes > 0 || calls.length > 0))) {
        throw Object.assign(fault('NON_MONOTONIC_NATIVE_RESPONSE', 502), {
          nativeEvidence: {
            phase: 'output',
            nonMonotonicSite: 'delivery_reset',
            sameResponseIdentity: event.sameResponseIdentity === true,
            snapshotPriorBytes: Buffer.byteLength(content),
            snapshotNextBytes: 0,
            snapshotCommonPrefixBytes: 0,
            publishedBytes,
            toolCallCount: calls.length,
          },
        });
      }
      content = '';
      calls = [];
      bytes = 0;
      publishedLength = 0;
      publishedBytes = 0;
      return;
    }
    if (event.start) {
      if (deferEmptyStart && wirePhase !== 'events_started') applyMeta(event.response);
      else await start(event.response);
      return;
    }
    if (event.response && wirePhase !== 'events_started') applyMeta(event.response);
    if (typeof event.content === 'string' && event.content.length) {
      const nextBytes = bytes + Buffer.byteLength(event.content);
      if (nextBytes > MAX) throw fault('RESPONSE_TOO_LARGE', 502);
      bytes = nextBytes;
      const holdPrefix = isStreaming && deferEmptyStart && wirePhase !== 'events_started' && !publishedLength && nextBytes < PREFIX_BYTES;
      if (!holdPrefix) await start(event.response);
      content += event.content;
      if (!isStreaming) return;
      if (!publishedLength && bytes < PREFIX_BYTES) return;
      await emitHeld();
    }
    if (event.call) {
      const nextBytes = bytes + Buffer.byteLength(JSON.stringify(event.call));
      if (calls.length >= 32 || nextBytes > MAX) throw fault('RESPONSE_TOO_LARGE', 502);
      bytes = nextBytes;
      await start(event.response);
      calls.push(event.call);
      if (!isStreaming) return;
      await emitHeld();
      await emitChunk(buildResponseChunk({ parts: [toGeminiFunctionCallPart(event.call)] }));
    }
  }

  async function complete(result) {
    if (isSettled()) return;
    stopDeferredHeaderTimer();
    const resultContent = typeof result?.content === 'string' ? result.content : '';
    const resultCalls = Array.isArray(result?.calls) ? result.calls : [];

    if (!isStreaming) {
      const outputBytes = Buffer.byteLength(resultContent) +
        resultCalls.reduce((total, call) => total + Buffer.byteLength(JSON.stringify(call)), 0);
      if (resultCalls.length > 32 || outputBytes > MAX) throw fault('RESPONSE_TOO_LARGE', 502);
      applyMeta(result);
      content = resultContent;
      calls = [...resultCalls];
      bytes = outputBytes;
      const usageMetadata = toGeminiUsageMetadata(estimateUsage(outputBytes));
      lastEmittedUsage = usageMetadata;
      const parts = [];
      if (resultContent.length > 0) parts.push({ text: resultContent });
      for (const call of resultCalls) parts.push(toGeminiFunctionCallPart(call));
      if (!parts.length) parts.push({ text: '' });
      const payload = buildResponseChunk({
        parts,
        finishReason: 'STOP',
        groundingMetadata: result?.groundingMetadata ?? meta.groundingMetadata ?? null,
        usageMetadata,
      });
      wirePhase = 'settled';
      completedFlag = true;
      res.writeHead(200, {
        'Content-Type': 'application/json; charset=utf-8',
        ...buildGeminiHeaders(meta),
      });
      res.end(JSON.stringify(payload));
      if (resultContent.length > 0) noteFirstPublishedText();
      return;
    }

    if (wirePhase !== 'events_started') applyMeta(result);
    else {
      for (const key of ['nativeSearch', 'nativeYoutube', 'thinkingLevel', 'resolvedModeCategory', 'groundingMetadata']) {
        if (result?.[key] !== undefined) meta[key] = result[key];
      }
      if (Array.isArray(result?.ignoredTokenParameters)) {
        meta.ignoredTokenParameters = mergeIgnoredList(meta.ignoredTokenParameters, result.ignoredTokenParameters);
      }
    }

    if (!resultContent.startsWith(content)) {
      const sameResponse = result?.id === meta.id && result?.nativeEvidence?.nativeResponseIdentityVerified === true;
      if (publishedBytes > 0 || calls.length > 0 || !sameResponse) {
        throw Object.assign(fault('NON_MONOTONIC_NATIVE_RESPONSE', 502), {
          nativeEvidence: {
            phase: 'output',
            nonMonotonicSite: 'delivery_final',
            sameResponseIdentity: sameResponse,
            snapshotPriorBytes: Buffer.byteLength(content),
            snapshotNextBytes: Buffer.byteLength(resultContent),
            snapshotCommonPrefixBytes: commonPrefixBytes(content, resultContent),
            publishedBytes,
            toolCallCount: calls.length,
          },
        });
      }
      content = '';
      bytes = 0;
      publishedLength = 0;
    }

    if (resultContent.length > content.length) {
      await accept({ content: resultContent.slice(content.length), response: meta });
    }
    for (const call of resultCalls) {
      if (!calls.some((prior) => prior.id === call.id)) {
        await accept({ call, response: meta });
      }
    }
    if (calls.length !== resultCalls.length || calls.some((call, i) => JSON.stringify(call) !== JSON.stringify(resultCalls[i]))) {
      throw fault('INVALID_NATIVE_RESPONSE', 502);
    }

    await start(meta);
    const remainingText = content.slice(publishedLength);
    if (remainingText.length > 0) {
      publishedLength = content.length;
      publishedBytes += Buffer.byteLength(remainingText);
    }
    const usageMetadata = toGeminiUsageMetadata(estimateUsage());
    lastEmittedUsage = usageMetadata;

    const finalParts = remainingText.length > 0 ? [{ text: remainingText }] : [];
    await emitChunk(
      buildResponseChunk({
        parts: finalParts,
        finishReason: 'STOP',
        groundingMetadata: result?.groundingMetadata ?? meta.groundingMetadata ?? null,
        usageMetadata,
      }),
      remainingText.length > 0 ? noteFirstPublishedText : null,
    );
    await finishJsonArrayIfNeeded();
    wirePhase = 'settled';
    completedFlag = true;
    stopKeepalive();
    res.end();
  }

  async function interrupt(error) {
    stopDeferredHeaderTimer();
    if (isSettled() || res.destroyed || res.writableEnded) {
      stopKeepalive();
      return false;
    }
    if (error?.unverifiedOutput === true) {
      if (wirePhase !== 'events_started') {
        discard();
        if (wirePhase === 'pending') {
          stopKeepalive();
          return false;
        }
      }
      content = content.slice(0, publishedLength);
      bytes = Buffer.byteLength(content) + calls.reduce((total, call) => total + Buffer.byteLength(JSON.stringify(call)), 0);
    }

    const partial = error?.partialResult ?? { ...meta, content, calls };
    const partialContent = typeof partial?.content === 'string' ? partial.content : '';
    const partialCalls = Array.isArray(partial?.calls) ? partial.calls : [];
    const partialBytes = Buffer.byteLength(partialContent) +
      partialCalls.reduce((total, call) => total + Buffer.byteLength(JSON.stringify(call)), 0);

    if (partialCalls.length > 32 || partialBytes > MAX) {
      if (wirePhase !== 'events_started') discard();
      stopKeepalive();
      throw fault('RESPONSE_TOO_LARGE', 502);
    }
    if (wirePhase === 'pending' && error?.code === 'RESPONSE_TOO_LARGE') {
      discard();
      stopKeepalive();
      return false;
    }
    if (wirePhase === 'pending' && !partialContent.length && !partialCalls.length) {
      stopKeepalive();
      return false;
    }

    const usable = canCompleteInterruptedOutput({
      error,
      publishedBytes,
      callCount: calls.length,
      hasVisibleText: content.trim().length > 0,
      prefixBytes: PREFIX_BYTES,
      allowPrefixPartialOnTransport: true,
    });

    res.incomplete = true;
    incompleteFlag = true;

    if (!isStreaming) {
      applyMeta(partial);
      content = partialContent;
      calls = [...partialCalls];
      bytes = partialBytes;
      const usageMetadata = toGeminiUsageMetadata(estimateUsage(partialBytes));
      lastEmittedUsage = usageMetadata;
      const parts = [];
      if (partialContent.length > 0) parts.push({ text: partialContent });
      for (const call of partialCalls) parts.push(toGeminiFunctionCallPart(call));
      if (!parts.length) parts.push({ text: '' });
      const payload = buildResponseChunk({
        parts,
        // Deliberate delivery-completion compatibility matching OpenAI Chat `stop`
        // and Responses `response.completed`: Google's GenAI clients (e.g. OneHarness)
        // discard the entire delivered output and burn retry loops on `finishReason: "OTHER"`.
        // Interruption visibility is preserved via `X-Gemini-Incomplete: true` and `res.incomplete`.
        finishReason: 'STOP',
        usageMetadata,
      });
      wirePhase = 'settled';
      res.writeHead(200, {
        'Content-Type': 'application/json; charset=utf-8',
        ...buildGeminiHeaders(meta, { incomplete: true }),
      });
      res.end(JSON.stringify(payload));
      if (partialContent.length > 0) noteFirstPublishedText();
      return true;
    }

    const keepaliveZeroOutput = wirePhase === 'comments_only' && publishedBytes === 0 && !partialCalls.length && !partialContent.length;
    if (keepaliveZeroOutput) {
      await emitChunk(geminiErrorPayload(error));
      wirePhase = 'settled';
      stopKeepalive();
      res.end();
      return true;
    }

    if (usable) {
      if (wirePhase !== 'events_started') await start(partial, { incomplete: true });
      const remainingText = content.slice(publishedLength);
      if (remainingText.length > 0) {
        publishedLength = content.length;
        publishedBytes += Buffer.byteLength(remainingText);
      }
      const usageMetadata = toGeminiUsageMetadata(estimateUsage());
      lastEmittedUsage = usageMetadata;
      await emitChunk(
        buildResponseChunk({
          parts: remainingText.length > 0 ? [{ text: remainingText }] : [],
          // Deliberate delivery-completion compatibility matching OpenAI Chat `stop`
          // and Responses `response.completed`: emitting `OTHER` causes strict Gemini
          // agent executors (e.g. OneHarness) to discard delivered text and retry in a loop.
          // Never forge `MAX_TOKENS`; interruption visibility remains on `X-Gemini-Incomplete: true`
          // and `res.incomplete = true`.
          finishReason: 'STOP',
          usageMetadata,
        }),
        remainingText.length > 0 ? noteFirstPublishedText : null,
      );
      await finishJsonArrayIfNeeded();
      wirePhase = 'settled';
      stopKeepalive();
      res.end();
      return true;
    }

    // Non-usable partial fragment (< 2,048 B, no calls, not postOutputIdleStall):
    // flush held fragment and emit Google error envelope chunk (never normal STOP/MAX_TOKENS).
    if (wirePhase !== 'events_started') await start(partial, { incomplete: true });
    await emitHeld();
    await emitChunk(geminiErrorPayload(error));
    await finishJsonArrayIfNeeded();
    wirePhase = 'settled';
    stopKeepalive();
    res.end();
    return true;
  }

  function discard() {
    if (isSettled()) return;
    if (!isSse || res.destroyed || res.writableEnded) stopKeepalive();
    delete meta.groundingMetadata;
    cachedPromptChars = 0;
    cachedImageCount = 0;
    content = '';
    calls = [];
    bytes = 0;
    publishedLength = 0;
    publishedBytes = 0;
  }

  function attemptDisposition(error) {
    const replayBlocked =
      (res.headersSent === true && wirePhase !== 'comments_only') ||
      wirePhase === 'events_started' ||
      wirePhase === 'settled' ||
      publishedBytes > 0 ||
      calls.length > 0 ||
      res.destroyed === true;
    const shortOutput =
      !replayBlocked &&
      !error?.unverifiedOutput &&
      !error?.postOutputIdleStall &&
      bytes > 0 &&
      bytes < PREFIX_BYTES;
    return { replayBlocked, shortOutput };
  }

  return {
    accept,
    complete,
    interrupt,
    discard,
    setCachedPromptChars,
    close: stopKeepalive,
    outputCommitState: () => ({ publishedBytes, toolCallCount: isStreaming ? calls.length : 0 }),
    attemptDisposition,
    get wirePhase() { return wirePhase; },
    get started() { return wirePhase === 'events_started' || (wirePhase === 'settled' && eventsEverStarted); },
    get keepaliveOnlyHeaders() { return wirePhase === 'comments_only'; },
    get hasContent() { return content.length > 0 || calls.length > 0; },
    get callCount() { return calls.length; },
    get publishedBytes() { return publishedBytes; },
    get retryableShortfall() {
      return !isSettled() && calls.length === 0 && publishedBytes === 0 && bytes > 0 && bytes < PREFIX_BYTES;
    },
    get committed() {
      return wirePhase === 'events_started' || wirePhase === 'settled' || publishedBytes > 0 || calls.length > 0;
    },
    get completed() { return completedFlag; },
    get incomplete() { return incompleteFlag; },
    get streamed() { return isStreaming && eventsEverStarted; },
    get deliveredText() { return content; },
    get deliveredCalls() { return calls.map((call) => ({ ...call })); },
    get deliveredLength() { return content.length; },
    get outputBytes() { return bytes; },
    get emittedUsage() { return lastEmittedUsage; },
    get responseId() { return meta.responseId; },
  };
}

/** Build a Gemini GenAI `GenerateContentResponse` for a Nano Banana image generation result. */
export function buildGeminiImageResponse({
  model,
  result,
  includeText = false,
  responseId,
  promptChars = 0,
  imageCount = 0,
  streamFormat = null,
} = {}) {
  const images = Array.isArray(result?.images) ? result.images : [];
  const parts = [];
  const textOut = includeText && typeof result?.text === 'string' && result.text.trim().length > 0
    ? result.text
    : null;
  if (textOut) {
    parts.push({ text: textOut });
  }
  for (const img of images) {
    const base64 = Buffer.isBuffer(img?.data)
      ? img.data.toString('base64')
      : typeof img?.data === 'string'
        ? img.data
        : '';
    if (!base64 || typeof img?.mimeType !== 'string' || !img.mimeType.length) continue;
    parts.push({
      inlineData: {
        mimeType: img.mimeType,
        data: base64,
      },
    });
  }
  const textBytes = textOut ? Buffer.byteLength(textOut, 'utf8') : 0;
  const baseUsage = estimateTokenUsage({
    promptChars,
    imageCount,
    outputBytes: textBytes,
  });
  const imageOutTokens = images.length * TOKENS_PER_IMAGE;
  const usageMetadata = toGeminiUsageMetadata({
    prompt_tokens: baseUsage.prompt_tokens,
    completion_tokens: baseUsage.completion_tokens + imageOutTokens,
    total_tokens: baseUsage.prompt_tokens + baseUsage.completion_tokens + imageOutTokens,
  });

  const payload = {
    candidates: [
      {
        index: 0,
        content: {
          role: 'model',
          parts,
        },
        finishReason: 'STOP',
      },
    ],
    usageMetadata,
    modelVersion: model ?? result?.model ?? 'nano-banana',
    responseId: normalizeResponseId(responseId),
  };

  // Optional single-chunk stream wire encoding helper when caller requests streamFormat directly.
  if (streamFormat === 'sse') {
    return {
      payload,
      contentType: 'text/event-stream; charset=utf-8',
      body: `data: ${JSON.stringify(payload)}\n\n`,
    };
  }
  if (streamFormat === 'json') {
    return {
      payload,
      contentType: 'application/json; charset=utf-8',
      body: `[\n${JSON.stringify(payload)}\n]\n`,
    };
  }
  return payload;
}

/** Write a Nano Banana image result to an HTTP response as JSON, SSE (no `[DONE]`), or JSON-array stream. */
export function writeGeminiImageResponse(
  res,
  {
    model,
    result,
    includeText = false,
    streamFormat = null,
    responseId,
    promptChars = 0,
    imageCount = 0,
    ignoredParameters = [],
    ignoredTokenParameters = [],
    requestedThinkingLevel,
    thinkingLevel,
    resolvedModeCategory,
  } = {},
) {
  const payload = buildGeminiImageResponse({
    model,
    result,
    includeText,
    responseId,
    promptChars,
    imageCount,
  });
  const headers = buildGeminiHeaders({
    ignoredParameters,
    ignoredTokenParameters,
    requestedThinkingLevel,
    thinkingLevel,
    resolvedModeCategory,
  });

  if (streamFormat === 'sse') {
    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache',
      Connection: 'keep-alive',
      'X-Accel-Buffering': 'no',
      ...headers,
    });
    res.end(`data: ${JSON.stringify(payload)}\n\n`);
    return payload;
  }
  if (streamFormat === 'json') {
    res.writeHead(200, {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-cache',
      'X-Accel-Buffering': 'no',
      ...headers,
    });
    res.end(`[\n${JSON.stringify(payload)}\n]\n`);
    return payload;
  }
  res.writeHead(200, {
    'Content-Type': 'application/json; charset=utf-8',
    ...headers,
  });
  res.end(JSON.stringify(payload));
  return payload;
}
