// Only a fully completed, verified empty ordinary turn is recoverable automatically.
// Never promote thoughts/shareable/structured output to an assistant answer.
import { MODEL_MODES, PROMPT_MAX_BYTES, canonicalModel } from '../openai-contract.mjs';
import { parse } from '../../native-wire/protobuf.mjs';
import { protocolError } from '../tool-protocol.mjs';
export const EMPTY_RESPONSE_REASONS = Object.freeze(['no_text', 'whitespace_only', 'thoughts_only', 'post_parse_empty']);

// Upstream Robin stalls indefinitely at completenessState=1 (never emitting cs=2/END_STREAM)
// when ordinary query text matches built-in Workspace/YouTube router triggers:
// - bare `\bsheet\b` (singular, e.g. `<Sheet>`, `bottom sheet`, `Google Sheet`, `gsheet`)
// - `gdoc(s)`, `gsheet(s)`, `google\s*doc(s)`, `google\s*sheet(s)`, `docs?.google`
// - `youtube.com`, `youtube-nocookie.com`, `youtu.be`
// Inserting a zero-width space *inside* the trigger word breaks both compound and bare `\b`
// matchers cleanly while keeping canonical messages/hashes untouched, and reversible output
// unescaping strips any echoed ZWS from those exact positions.
const ZWS = '\u200b';
export const ROBIN_ESCAPE_SHEET = 1 << 0;
export const ROBIN_ESCAPE_DOC = 1 << 1;
export const ROBIN_ESCAPE_YOUTUBE = 1 << 2;
// Backwards-compatible aliases for earlier bitmask constants.
export const ROBIN_ESCAPE_G_SHORT = ROBIN_ESCAPE_DOC;
export const ROBIN_ESCAPE_GOOGLE_WORD = ROBIN_ESCAPE_SHEET;
export const ROBIN_ESCAPE_DOCS_DOMAIN = ROBIN_ESCAPE_YOUTUBE;
const ROBIN_ESCAPE_ALL = ROBIN_ESCAPE_SHEET | ROBIN_ESCAPE_DOC | ROBIN_ESCAPE_YOUTUBE;

const ESCAPE_SHEET_PREFIX_RE = /(?<![A-Za-z0-9])(g|google[ \t\r\n]{0,8})(sh)(eets?)(?![A-Za-z0-9])/gi;
const ESCAPE_SHEET_BARE_RE = /(?<![A-Za-z0-9_])(sh)(eet)(?![A-Za-z0-9_])/gi;
const ESCAPE_DOC_PREFIX_RE = /(?<![A-Za-z0-9])(g|google[ \t\r\n]{0,8})(do)(cs?)(?![A-Za-z0-9])/gi;
const ESCAPE_DOC_DOMAIN_RE = /(?<![A-Za-z0-9])(do)(cs?\.google)(?![A-Za-z0-9])/gi;
const ESCAPE_YOUTUBE_RE = /(?<![A-Za-z0-9])(you)(tube(?:-nocookie)?\.com|tu\.be)(?![A-Za-z0-9])/gi;

const UNESCAPE_SHEET_PREFIX_RE = /(?<![A-Za-z0-9])(g|google[ \t\r\n]{0,8})(sh)\u200b(eets?)(?![A-Za-z0-9])/gi;
const UNESCAPE_SHEET_BARE_RE = /(?<![A-Za-z0-9_])(sh)\u200b(eet)(?![A-Za-z0-9_])/gi;
const UNESCAPE_DOC_PREFIX_RE = /(?<![A-Za-z0-9])(g|google[ \t\r\n]{0,8})(do)\u200b(cs?)(?![A-Za-z0-9])/gi;
const UNESCAPE_DOC_DOMAIN_RE = /(?<![A-Za-z0-9])(do)\u200b(cs?\.google)(?![A-Za-z0-9])/gi;
const UNESCAPE_YOUTUBE_RE = /(?<![A-Za-z0-9])(you)\u200b(tube(?:-nocookie)?\.com|tu\.be)(?![A-Za-z0-9])/gi;

const PREFIX_SHEET_PREFIX_RE = /(?<![A-Za-z0-9])(?:g|google[ \t\r\n]{0,8})sh$/i;
const PREFIX_SHEET_BARE_RE = /(?<![A-Za-z0-9_])sh$/i;
const PREFIX_DOC_PREFIX_RE = /(?<![A-Za-z0-9])(?:g|google[ \t\r\n]{0,8})do$/i;
const PREFIX_DOC_DOMAIN_RE = /(?<![A-Za-z0-9])do$/i;
const PREFIX_YOUTUBE_RE = /(?<![A-Za-z0-9])you$/i;

const PENDING_SHEET_PREFIX_TARGETS = Object.freeze(['eet', 'eets']);
const PENDING_SHEET_BARE_TARGETS = Object.freeze(['eet']);
const PENDING_DOC_PREFIX_TARGETS = Object.freeze(['c', 'cs']);
const PENDING_DOC_DOMAIN_TARGETS = Object.freeze(['c.google', 'cs.google']);
const PENDING_YOUTUBE_TARGETS = Object.freeze(['tube.com', 'tube-nocookie.com', 'tu.be']);

function isPendingSuffix(after, targets) {
  const lower = after.toLowerCase();
  for (const target of targets) {
    if (target.startsWith(lower)) return true;
  }
  return false;
}

export function normalizeRobinWireEscapeMask(mask) {
  return Number.isSafeInteger(mask) ? (mask & ROBIN_ESCAPE_ALL) : 0;
}

export function escapeRobinStallTriggers(text, { maxBytes = PROMPT_MAX_BYTES } = {}) {
  if (typeof text !== 'string' || !text.length) {
    return { text, escapedMask: 0, literalCollisionMask: 0 };
  }
  let literalCollisionMask = 0;
  if (text.includes(ZWS)) {
    UNESCAPE_SHEET_PREFIX_RE.lastIndex = 0;
    UNESCAPE_SHEET_BARE_RE.lastIndex = 0;
    if (UNESCAPE_SHEET_PREFIX_RE.test(text) || UNESCAPE_SHEET_BARE_RE.test(text)) {
      literalCollisionMask |= ROBIN_ESCAPE_SHEET;
    }
    UNESCAPE_DOC_PREFIX_RE.lastIndex = 0;
    UNESCAPE_DOC_DOMAIN_RE.lastIndex = 0;
    if (UNESCAPE_DOC_PREFIX_RE.test(text) || UNESCAPE_DOC_DOMAIN_RE.test(text)) {
      literalCollisionMask |= ROBIN_ESCAPE_DOC;
    }
    UNESCAPE_YOUTUBE_RE.lastIndex = 0;
    if (UNESCAPE_YOUTUBE_RE.test(text)) {
      literalCollisionMask |= ROBIN_ESCAPE_YOUTUBE;
    }
  }
  let escapedMask = 0;
  let out = text.replace(ESCAPE_SHEET_PREFIX_RE, (_m, lead, sh, tail) => {
    escapedMask |= ROBIN_ESCAPE_SHEET;
    return `${lead}${sh}${ZWS}${tail}`;
  });
  out = out.replace(ESCAPE_SHEET_BARE_RE, (_m, sh, tail) => {
    escapedMask |= ROBIN_ESCAPE_SHEET;
    return `${sh}${ZWS}${tail}`;
  });
  out = out.replace(ESCAPE_DOC_PREFIX_RE, (_m, lead, d, tail) => {
    escapedMask |= ROBIN_ESCAPE_DOC;
    return `${lead}${d}${ZWS}${tail}`;
  });
  out = out.replace(ESCAPE_DOC_DOMAIN_RE, (_m, d, tail) => {
    escapedMask |= ROBIN_ESCAPE_DOC;
    return `${d}${ZWS}${tail}`;
  });
  out = out.replace(ESCAPE_YOUTUBE_RE, (_m, you, tail) => {
    escapedMask |= ROBIN_ESCAPE_YOUTUBE;
    return `${you}${ZWS}${tail}`;
  });
  if (escapedMask === 0) {
    return { text, escapedMask: 0, literalCollisionMask };
  }
  if (Number.isSafeInteger(maxBytes) && maxBytes > 0 && Buffer.byteLength(out, 'utf8') > maxBytes) {
    return { text, escapedMask: 0, literalCollisionMask };
  }
  return { text: out, escapedMask, literalCollisionMask };
}

function findPendingRobinUnescapeHold(text, mask) {
  const lastZws = text.lastIndexOf(ZWS);
  if (lastZws < 0) return -1;
  const after = text.slice(lastZws + 1);
  if (after.length > 20) return -1;
  const before = text.slice(Math.max(0, lastZws - 20), lastZws);
  if (mask & ROBIN_ESCAPE_SHEET) {
    if (
      (PREFIX_SHEET_PREFIX_RE.test(before) && isPendingSuffix(after, PENDING_SHEET_PREFIX_TARGETS)) ||
      (PREFIX_SHEET_BARE_RE.test(before) && isPendingSuffix(after, PENDING_SHEET_BARE_TARGETS))
    ) {
      return lastZws;
    }
  }
  if (mask & ROBIN_ESCAPE_DOC) {
    if (
      (PREFIX_DOC_PREFIX_RE.test(before) && isPendingSuffix(after, PENDING_DOC_PREFIX_TARGETS)) ||
      (PREFIX_DOC_DOMAIN_RE.test(before) && isPendingSuffix(after, PENDING_DOC_DOMAIN_TARGETS))
    ) {
      return lastZws;
    }
  }
  if ((mask & ROBIN_ESCAPE_YOUTUBE) && PREFIX_YOUTUBE_RE.test(before) && isPendingSuffix(after, PENDING_YOUTUBE_TARGETS)) {
    return lastZws;
  }
  return -1;
}

export function unescapeRobinStallTriggers(text, mask, { final = true } = {}) {
  const activeMask = normalizeRobinWireEscapeMask(mask);
  if (!activeMask || typeof text !== 'string' || !text.includes(ZWS)) return text;
  let slice = text;
  if (!final) {
    const holdFrom = findPendingRobinUnescapeHold(text, activeMask);
    if (holdFrom >= 0) slice = text.slice(0, holdFrom);
  }
  if (!slice.includes(ZWS)) return slice;
  let out = slice;
  if (activeMask & ROBIN_ESCAPE_YOUTUBE) {
    out = out.replace(UNESCAPE_YOUTUBE_RE, '$1$2');
  }
  if (activeMask & ROBIN_ESCAPE_DOC) {
    out = out.replace(UNESCAPE_DOC_DOMAIN_RE, '$1$2');
    out = out.replace(UNESCAPE_DOC_PREFIX_RE, '$1$2$3');
  }
  if (activeMask & ROBIN_ESCAPE_SHEET) {
    out = out.replace(UNESCAPE_SHEET_BARE_RE, '$1$2');
    out = out.replace(UNESCAPE_SHEET_PREFIX_RE, '$1$2$3');
  }
  return out;
}
export function inspectNativeOutput(fields, preParsedModelFields = null) {
  const singular = (list, number, wire = 2) => {
    const found = list.filter(field => field.number === number);
    if (found.length > 1 || found.some(field => field.wire !== wire)) throw protocolError('INVALID_NATIVE_RESPONSE', 502);
    return found[0];
  };
  const refusal = [13, 17].some(number => singular(fields, number) !== undefined);
  const model = singular(fields, 1);
  const mf = model ? (Array.isArray(preParsedModelFields) ? preParsedModelFields : parse(model.payload)) : [];
  const shareable = singular(mf, 7), thoughts = singular(mf, 12);
  const tf = thoughts ? parse(thoughts.payload) : [];
  const thoughtText = singular(tf, 1);
  let thoughtBytes = thoughtText?.payload.length ?? 0;
  for (const field of tf) {
    if (field.number === 3 && field.wire === 2 && field.payload.length > 0) thoughtBytes += field.payload.length;
  }
  // Structured thought headers (ModelResponse field 16) can repeat; sum wire===2 payloads without singular().
  let structuredThoughtHeaderBytes = 0;
  for (const field of mf) {
    if (field.number === 16 && field.wire === 2 && field.payload.length > 0) structuredThoughtHeaderBytes += field.payload.length;
  }
  const nativeThoughtBytes = thoughtBytes + structuredThoughtHeaderBytes;
  const thoughtsPresent = thoughtBytes > 0;
  // Descriptor model field19 is completenessState. Retain only the bounded raw
  // enum for diagnostics; its values are not established as acceptance rules.
  const completeness = mf.filter(field => field.number === 19);
  const cf = completeness.length === 1 && completeness[0].wire === 0 ? completeness[0] : null;
  const completenessState = cf && cf.payload.length <= 5
    ? cf.payload.reduce((value, byte, i) => value + (byte & 127) * 2 ** (7 * i), 0) : null;
  // Native media/tree/artifact/goal channels are not caller-owned prompt tools.
  const structured = [4, 5, 13, 21, 23, 24, 25].some(number => mf.some(field => field.number === number && field.payload.length > 0));
  return { nativeShareableTextBytes: shareable?.payload.length ?? 0, nativeThoughtsPresent: thoughtsPresent,
    nativeThoughtBytes,
    nativeStructuredOutputPresent: structured, nativeRefusalPresent: refusal,
    ...(Number.isSafeInteger(completenessState) && completenessState >= 0 && completenessState <= 0x7fffffff ? { nativeCompletenessState: completenessState } : {}) };
}
export function isVerifiedEmptyResponse(error, model, { allowAutoModel = false } = {}) {
  const resolvedModel = canonicalModel(model);
  const e = error?.nativeEvidence;
  const isAuto = allowAutoModel === true && resolvedModel === 'gemini-auto';
  const modeOk = isAuto
    ? (e?.observedMode === null || e?.observedMode === undefined || (Number.isSafeInteger(e.observedMode) && e.observedMode >= 0 && e.observedMode <= 64))
    : (MODEL_MODES[resolvedModel] !== undefined && e?.observedMode === MODEL_MODES[resolvedModel]);
  return error?.status === 502 && error.code === 'EMPTY_NATIVE_RESPONSE' &&
    e?.phase === 'validate' && e.upstreamHttpStatus === 200 && e.grpcStatus === 0 &&
    e.wireEnded === true && e.modelCompleted === true && modeOk &&
    ['no_text', 'whitespace_only', 'thoughts_only'].includes(e.emptyResponseReason) &&
    Number.isSafeInteger(e.nativeTextBytes) && e.nativeTextBytes >= 0 && e.nativeTextBytes <= 8 * 1024 * 1024 &&
    (e.emptyResponseReason === 'whitespace_only' ? e.nativeTextBytes > 0 : e.nativeTextBytes === 0) &&
    typeof e.nativeThoughtsPresent === 'boolean' && (e.emptyResponseReason !== 'thoughts_only' || e.nativeThoughtsPresent === true) &&
    e.nativeShareableTextBytes === 0 && e.nativeStructuredOutputPresent === false && e.nativeRefusalPresent === false &&
    e.http2ResetCode === undefined &&
    (isAuto || ((e.fallback === undefined || e.fallback === 0) && (e.downgradeReason === undefined || e.downgradeReason === 0)));
}

/**
 * Shared terminal-outcome gate for interrupted turns across HTTP Gateway, Pi,
 * OpenClaw, and OpenCode. Unverified output (refusal/downgrade/missing mode)
 * and caller aborts NEVER qualify for partial-success completion.
 */
export function canCompleteInterruptedOutput({
  error,
  publishedBytes = 0,
  callCount = 0,
  hasVisibleText = false,
  prefixBytes = 2048,
  aborted = false,
  allowPrefixPartialOnTransport = false,
  salvageToolErrors = false,
  toolErrors = null,
} = {}) {
  if (aborted || error?.unverifiedOutput === true) return false;
  if (allowPrefixPartialOnTransport) {
    return (
      publishedBytes >= prefixBytes ||
      callCount > 0 ||
      (error?.postOutputIdleStall === true && hasVisibleText)
    );
  }
  const usableTimeout =
    error?.code === 'NATIVE_TURN_TIMEOUT' &&
    (callCount > 0 || (error?.postOutputIdleStall === true && hasVisibleText));
  const salvageValidatedCalls = Boolean(
    salvageToolErrors && callCount > 0 && toolErrors?.has?.(error?.code),
  );
  return usableTimeout || salvageValidatedCalls;
}
