/** Official Gemini GenAI REST protocol contract adapter (`/v1beta/models*` & `/v1/models/{model}*`).
 * Bridges Proto3 JSON (camelCase & snake_case) onto the shared gateway canonical IR and
 * Nano Banana image pipeline without external runtime dependencies.
 */
import {
  NATIVE_MODELS,
  MODEL_ALIASES,
  MODEL_SPECS,
  isNativeSearchModeAllowed,
  isNativeYoutubeModeAllowed,
  extractPublicYouTubeVideoId,
  normalizePublicYouTubeUrl,
  PROMPT_MAX_BYTES,
  REQUEST_MAX_NON_IMAGE_BYTES,
  MAX_STRIPPED_REASONING_BYTES,
  MAX_MESSAGES,
  CANONICAL_BUILT,
  CANONICAL_PROMPT_CHARS,
  CANONICAL_IMAGE_COUNT,
  buildCanonicalPrompt,
} from '../openai-contract.mjs';
import {
  plainObject,
  protocolError,
  compileToolPolicy,
  getCompiledSerializedTools,
  validateToolCall,
} from '../tool-protocol.mjs';
import {
  compileOutputSchema,
  stripSchemaAnnotations,
} from '../prompt-tool-schema.mjs';
import {
  MAX_IMAGES,
  MAX_IMAGE_URL_BYTES,
  MAX_TOTAL_IMAGE_URL_BYTES,
  SUPPORTED_IMAGE_MIMES,
  AUDIO_FORMAT_MIMES,
  VIDEO_MIME_ALIASES,
  DOCUMENT_MIME_ALIASES,
  createValidatedImageCache,
  normalizeImageUrl,
  normalizeAudioInput,
  normalizeVideoUrl,
  normalizeDocumentFile,
  resolveMaxImages,
} from '../image-input.mjs';
import { parseRemoteImageUrl } from '../image-url.mjs';
import { estimateUsage, toGeminiCountTokensResponse } from '../openai-usage.mjs';
import {
  MAX_IMAGE_GEN_PROMPT_BYTES,
  MAX_IMAGE_GEN_REFERENCE_IMAGES,
  IMAGE_GEN_ASPECT_RATIOS,
  IMAGE_GEN_MODEL_SPECS,
  normalizeImageGenerationRequest,
  buildImageGenerationPrompt,
} from './native-image-generation.mjs';
import {
  QUOTA_DOWNGRADE_REASONS,
  quotaDowngradeCode,
  isExplicitQuotaFailure,
} from './quota-failover.mjs';

const fail = (code, status = 400, param = null, publicMessage = null) => {
  const err = protocolError(code, status, param);
  if (typeof publicMessage === 'string' && publicMessage.length) err.publicMessage = publicMessage;
  throw err;
};

const REQUEST_MAX_NODES = 131072;
const configuredChars = Number(process.env.GEMINI_PROMPT_MAX_CHARS);
const MAX_CHARS =
  Number.isSafeInteger(configuredChars) && configuredChars > 0
    ? Math.min(configuredChars, PROMPT_MAX_BYTES)
    : PROMPT_MAX_BYTES;

const SUPPORTED_IMAGE_MIME_SET = new Set(SUPPORTED_IMAGE_MIMES);
const AUDIO_MIME_TO_FORMAT = Object.freeze({
  'audio/mpeg': 'mp3',
  'audio/mp3': 'mp3',
  'audio/wav': 'wav',
  'audio/x-wav': 'wav',
  'audio/mp4': 'm4a',
  'audio/m4a': 'm4a',
  'audio/x-m4a': 'm4a',
  'audio/aac': 'aac',
  'audio/ogg': 'ogg',
  'audio/opus': 'opus',
  'audio/flac': 'flac',
  'audio/x-flac': 'flac',
  'audio/webm': 'webm',
});
// Verify every format in AUDIO_MIME_TO_FORMAT is recognized by AUDIO_FORMAT_MIMES.
for (const fmt of Object.values(AUDIO_MIME_TO_FORMAT)) {
  if (!Object.hasOwn(AUDIO_FORMAT_MIMES, fmt)) {
    throw new Error(`Invalid internal audio format mapping: ${fmt}`);
  }
}

const IMAGE_ONLY_MODELS = Object.freeze(['nano-banana', 'nano-banana-3']);
const IMAGE_ONLY_MODEL_SET = new Set(IMAGE_ONLY_MODELS);
const CHAT_MODEL_SET = new Set(NATIVE_MODELS);
const GEMINI_IMAGE_CAPABLE_MODELS = new Set(
  Object.keys(IMAGE_GEN_MODEL_SPECS).filter((id) => id !== 'gemini-auto'),
);
const TOOL_NAME_RE = /^[A-Za-z0-9_-]{1,64}$/;
const CALL_ID_RE = /^[A-Za-z0-9_-]{1,256}$/;

const MODEL_DESCRIPTIONS = Object.freeze({
  'gemini-neon': 'Gemini Neon (Pro mode) native model via gemini-app2api.',
  'gemini-carbon': 'Gemini Carbon (Ultra mode) native model via gemini-app2api.',
  'gemini-hydrogen': 'Gemini Hydrogen (Fast mode) native model via gemini-app2api.',
  'gemini-flash-lite': 'Gemini Flash Lite native model via gemini-app2api.',
  'nano-banana': 'Nano Banana native image generation model (generateContent with IMAGE modality).',
  'nano-banana-3': 'Nano Banana 3 native image generation model (generateContent with IMAGE modality).',
});

const GEMINI_MODELS_BY_ID = Object.freeze(
  Object.fromEntries([
    ...NATIVE_MODELS.map((id) => {
      const spec = MODEL_SPECS[id];
      return [
        id,
        Object.freeze({
          name: `models/${id}`,
          baseModelId: id,
          version: '1.0',
          displayName: spec?.name ?? id,
          description: MODEL_DESCRIPTIONS[id] ?? `${id} native model.`,
          inputTokenLimit: spec?.advertiseContextWindow ? spec.contextWindow : (spec?.contextWindow ?? 128000),
          outputTokenLimit: 65536,
          supportedGenerationMethods: Object.freeze(['generateContent', 'countTokens']),
          thinking: true,
        }),
      ];
    }),
    ...IMAGE_ONLY_MODELS.map((id) => [
      id,
      Object.freeze({
        name: `models/${id}`,
        baseModelId: id,
        version: '1.0',
        displayName: id === 'nano-banana-3' ? 'Nano Banana 3' : 'Nano Banana',
        description: MODEL_DESCRIPTIONS[id],
        inputTokenLimit: 32768,
        outputTokenLimit: 8192,
        supportedGenerationMethods: Object.freeze(['generateContent']),
        thinking: false,
      }),
    ]),
  ]),
);

const GEMINI_MODEL_LIST = Object.freeze([
  ...NATIVE_MODELS.map((id) => GEMINI_MODELS_BY_ID[id]),
  ...IMAGE_ONLY_MODELS.map((id) => GEMINI_MODELS_BY_ID[id]),
]);

function cloneModelResource(entry) {
  return {
    ...entry,
    supportedGenerationMethods: [...entry.supportedGenerationMethods],
  };
}

function resolveGeminiModelId(rawModel) {
  if (typeof rawModel !== 'string' || !rawModel.length) fail('MODEL_NOT_FOUND', 404, 'model');
  if (rawModel.startsWith('models/models/')) fail('MODEL_NOT_FOUND', 404, 'model');
  const stripped = rawModel.startsWith('models/') ? rawModel.slice(7) : rawModel;
  if (!stripped || stripped.includes('/') || stripped !== stripped.trim() || /[\u0000-\u001f\u007f]/.test(stripped)) {
    fail('MODEL_NOT_FOUND', 404, 'model');
  }
  const resolved = Object.hasOwn(MODEL_ALIASES, stripped) ? MODEL_ALIASES[stripped] : stripped;
  if (!Object.hasOwn(GEMINI_MODELS_BY_ID, resolved)) {
    fail('MODEL_NOT_FOUND', 404, 'model');
  }
  return resolved;
}

// ---------------------------------------------------------------------------
// 1. Path detection & route parsing
// ---------------------------------------------------------------------------

/** Returns true for Gemini GenAI paths (`/v1beta`, `/v1beta/...`, `/v1/models/...`,
 * `/upload/v1beta`, `/upload/v1beta/...`, `/upload/v1/files`, `/upload/v1/files/...`).
 * Strictly false for exact `/v1/models` (OpenAI list) and other `/v1/*` routes.
 */
export function isGeminiPath(pathname) {
  if (typeof pathname !== 'string') return false;
  return (
    pathname === '/v1beta' ||
    pathname.startsWith('/v1beta/') ||
    pathname.startsWith('/v1/models/') ||
    pathname === '/upload/v1beta' ||
    pathname.startsWith('/upload/v1beta/') ||
    pathname === '/upload/v1/files' ||
    pathname.startsWith('/upload/v1/files/')
  );
}

function parseSearchParams(url) {
  if (!url) return new URLSearchParams();
  if (url instanceof URL) return url.searchParams;
  if (url instanceof URLSearchParams) return url;
  if (typeof url === 'string') {
    try {
      return new URL(url, 'http://localhost').searchParams;
    } catch {
      return new URLSearchParams();
    }
  }
  if (url.searchParams instanceof URLSearchParams) return url.searchParams;
  return new URLSearchParams();
}

function parsePageSizeValue(raw) {
  if (raw === undefined || raw === null) return undefined;
  let num;
  if (typeof raw === 'string') {
    if (!/^[1-9]\d{0,3}$/.test(raw)) fail('INVALID_PAGE_SIZE', 400, 'pageSize');
    num = Number.parseInt(raw, 10);
  } else if (typeof raw === 'number') {
    if (!Number.isSafeInteger(raw)) fail('INVALID_PAGE_SIZE', 400, 'pageSize');
    num = raw;
  } else {
    fail('INVALID_PAGE_SIZE', 400, 'pageSize');
  }
  if (num < 1 || num > 1000) fail('INVALID_PAGE_SIZE', 400, 'pageSize');
  return num;
}

function validateRouteQuery(searchParams, allowedKeys) {
  const allowed = new Set(allowedKeys);
  const seen = new Set();
  const values = Object.create(null);
  for (const [key, value] of searchParams.entries()) {
    if (!allowed.has(key) || seen.has(key)) {
      // Never echo raw query keys or secret ?key= values in error messages.
      fail('UNSUPPORTED_QUERY_PARAMETER', 400);
    }
    seen.add(key);
    values[key] = value;
  }
  return values;
}

function safeDecodeModelActionTail(rawTail) {
  if (!rawTail || rawTail.includes('/')) return null;
  let decoded;
  try {
    decoded = decodeURIComponent(rawTail);
  } catch {
    return null;
  }
  if (!decoded || decoded.includes('/') || decoded.includes('\\') || /[\u0000-\u001f\u007f]/.test(decoded)) {
    return null;
  }
  return decoded;
}

/** Parse Gemini GenAI REST routes on `/v1beta/models*` and `/v1/models/{model}*`.
 * Returns `null` for non-Gemini paths (including `GET /v1/models` and all OpenAI routes).
 */
export function parseGeminiRoute(method, pathname, url = null) {
  if (!isGeminiPath(pathname)) return null;
  if (pathname === '/upload/v1beta' || pathname.startsWith('/upload/v1beta/')) {
    return {
      apiVersion: 'v1beta',
      action: 'unsupported',
      model: null,
      templatePath: '/v1beta/[unsupported]',
      streamFormat: null,
    };
  }
  if (pathname === '/upload/v1/files' || pathname.startsWith('/upload/v1/files/')) {
    return {
      apiVersion: 'v1',
      action: 'unsupported',
      model: null,
      templatePath: '/v1/[unsupported]',
      streamFormat: null,
    };
  }
  const upperMethod = typeof method === 'string' ? method.toUpperCase() : '';
  const match = /^\/(v1beta|v1)(?:\/(.*))?$/.exec(pathname);
  if (!match) return null;
  const apiVersion = match[1];
  const rest = match[2] ?? '';
  const unsupported = (extra = null) => ({
    apiVersion,
    action: 'unsupported',
    model: null,
    templatePath: `/${apiVersion}/[unsupported]`,
    streamFormat: null,
    ...(extra ?? {}),
  });

  const searchParams = parseSearchParams(url);

  // GET /v1beta/models
  if (apiVersion === 'v1beta' && rest === 'models') {
    if (upperMethod !== 'GET') {
      return unsupported({ methodNotAllowed: true, allowedMethods: ['GET'] });
    }
    const q = validateRouteQuery(searchParams, ['key', 'pageSize', 'pageToken']);
    const pageSize = q.pageSize !== undefined ? parsePageSizeValue(q.pageSize) : undefined;
    const pageToken = q.pageToken !== undefined ? q.pageToken : undefined;
    return {
      apiVersion,
      action: 'listModels',
      model: null,
      templatePath: '/v1beta/models',
      streamFormat: null,
      pageSize,
      pageToken,
    };
  }

  // /<ver>/models/{model} or /<ver>/models/{model}:{action}
  if (!rest.startsWith('models/')) {
    return unsupported();
  }
  const rawTail = rest.slice('models/'.length);
  const decodedTail = safeDecodeModelActionTail(rawTail);
  if (!decodedTail) {
    return unsupported();
  }

  const colonIdx = decodedTail.indexOf(':');
  if (colonIdx === -1) {
    if (upperMethod !== 'GET') {
      return unsupported({ methodNotAllowed: true, allowedMethods: ['GET'] });
    }
    validateRouteQuery(searchParams, ['key']);
    return {
      apiVersion,
      action: 'getModel',
      model: decodedTail,
      templatePath: `/${apiVersion}/models/:get`,
      streamFormat: null,
    };
  }

  const modelSegment = decodedTail.slice(0, colonIdx);
  const actionSegment = decodedTail.slice(colonIdx + 1);
  if (!modelSegment || !actionSegment) {
    return unsupported();
  }

  if (actionSegment === 'generateContent') {
    if (upperMethod !== 'POST') {
      return unsupported({ methodNotAllowed: true, allowedMethods: ['POST'] });
    }
    validateRouteQuery(searchParams, ['key']);
    return {
      apiVersion,
      action: 'generateContent',
      model: modelSegment,
      templatePath: `/${apiVersion}/models/:generateContent`,
      streamFormat: null,
    };
  }

  if (actionSegment === 'streamGenerateContent') {
    if (upperMethod !== 'POST') {
      return unsupported({ methodNotAllowed: true, allowedMethods: ['POST'] });
    }
    const q = validateRouteQuery(searchParams, ['key', 'alt']);
    let streamFormat = 'json';
    if (q.alt !== undefined) {
      if (q.alt !== 'sse') {
        fail('UNSUPPORTED_QUERY_PARAMETER', 400);
      }
      streamFormat = 'sse';
    }
    return {
      apiVersion,
      action: 'streamGenerateContent',
      model: modelSegment,
      templatePath: `/${apiVersion}/models/:streamGenerateContent`,
      streamFormat,
    };
  }

  if (actionSegment === 'countTokens') {
    if (upperMethod !== 'POST') {
      return unsupported({ methodNotAllowed: true, allowedMethods: ['POST'] });
    }
    validateRouteQuery(searchParams, ['key']);
    return {
      apiVersion,
      action: 'countTokens',
      model: modelSegment,
      templatePath: `/${apiVersion}/models/:countTokens`,
      streamFormat: null,
    };
  }

  return unsupported();
}

// ---------------------------------------------------------------------------
// 2. Google REST Error Envelope & Status Mapping
// ---------------------------------------------------------------------------

const HTTP_TO_GRPC_STATUS = Object.freeze({
  400: 'INVALID_ARGUMENT',
  401: 'UNAUTHENTICATED',
  403: 'PERMISSION_DENIED',
  404: 'NOT_FOUND',
  405: 'INVALID_ARGUMENT',
  409: 'ABORTED',
  413: 'INVALID_ARGUMENT',
  415: 'INVALID_ARGUMENT',
  422: 'FAILED_PRECONDITION',
  429: 'RESOURCE_EXHAUSTED',
  499: 'CANCELLED',
  500: 'INTERNAL',
  501: 'UNIMPLEMENTED',
  502: 'UNAVAILABLE',
  503: 'UNAVAILABLE',
  504: 'DEADLINE_EXCEEDED',
});

export function geminiErrorStatus(error) {
  const status = error?.status;
  return Number.isInteger(status) && status >= 400 && status <= 599 ? status : 500;
}

function grpcStatusForHttp(httpStatus) {
  if (Object.hasOwn(HTTP_TO_GRPC_STATUS, httpStatus)) {
    return HTTP_TO_GRPC_STATUS[httpStatus];
  }
  return httpStatus < 500 ? 'INVALID_ARGUMENT' : 'INTERNAL';
}

function isSafePublicMessage(text) {
  if (typeof text !== 'string' || !text.length || text.length > 512) return false;
  if (/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/.test(text)) return false;
  // Defense-in-depth: never leak gateway keys, Google keys, or raw query tokens.
  if (/(?:gsk_[A-Za-z0-9_-]{4,}|AIza[A-Za-z0-9_-]{8,}|[?&]key=|\bBearer\s+\S+)/i.test(text)) return false;
  return true;
}

export function geminiErrorPayload(error) {
  const httpStatus = geminiErrorStatus(error);
  const grpcStatus = grpcStatusForHttp(httpStatus);
  const errorCode =
    typeof error?.code === 'string' && /^[A-Z0-9_]{1,80}$/.test(error.code)
      ? error.code
      : 'INTERNAL_ERROR';
  const param =
    typeof error?.param === 'string' && /^[A-Za-z0-9_.\[\]-]{1,160}$/.test(error.param)
      ? error.param
      : null;
  const terminal = errorCode === 'GENERATION_FAILED' && error?.terminalNoOutput === true;
  const toolReason = error?.nativeEvidence?.toolProtocolReason ?? error?.toolProtocolReason;
  const toolProtocolReason =
    errorCode === 'MALFORMED_TOOL_CALL' &&
    ['opening_fence', 'closing_fence', 'hallucinated_caller_result'].includes(toolReason)
      ? toolReason
      : null;
  const downgradeReason = error?.nativeEvidence?.downgradeReason;
  const quotaReason =
    isExplicitQuotaFailure(error) && quotaDowngradeCode(downgradeReason) === errorCode
      ? QUOTA_DOWNGRADE_REASONS[downgradeReason]
      : null;

  let message;
  if (terminal) {
    message = 'Generation ended without output. Gateway recovery is exhausted; this turn has failed.';
  } else if (errorCode === 'MALFORMED_TOOL_CALL' && toolProtocolReason === 'hallucinated_caller_result') {
    message = `${errorCode}: upstream emitted a synthetic caller tool result marker. No tool call was released.`;
  } else if (errorCode === 'MALFORMED_TOOL_CALL' && toolProtocolReason) {
    message = `${errorCode}: invalid ${toolProtocolReason} layout. No tool call was released.`;
  } else if (errorCode === 'UNSUPPORTED_PARAMETER' && param) {
    message = `UNSUPPORTED_PARAMETER: ${param}`;
  } else if (errorCode === 'MODEL_NOT_FOUND' || errorCode === 'UNSUPPORTED_MODEL') {
    message = isSafePublicMessage(error?.publicMessage)
      ? `${errorCode}: ${error.publicMessage}`
      : `${errorCode}: supported models are gemini-neon, gemini-carbon, gemini-hydrogen, gemini-flash-lite, nano-banana, nano-banana-3 (alias: gemini-argon -> gemini-neon)`;
  } else if (errorCode === 'INVALID_API_KEY') {
    message = 'API key not valid or missing.';
  } else if (errorCode === 'CONFLICTING_API_KEY') {
    message = 'Conflicting API keys provided across authentication credentials.';
  } else if (errorCode === 'DUPLICATE_API_KEY') {
    message = 'Duplicate API key query parameter is not allowed.';
  } else if (errorCode === 'UNSUPPORTED_QUERY_PARAMETER') {
    message = 'Unsupported or duplicate query parameter.';
  } else if (errorCode === 'NATIVE_UPSTREAM_UNAVAILABLE') {
    message = 'NATIVE_UPSTREAM_UNAVAILABLE: upstream Google service temporarily unavailable (HTTP 503 / gRPC UNAVAILABLE)';
  } else if (errorCode === 'SERVER_SHUTDOWN') {
    message = 'SERVER_SHUTDOWN: gateway is restarting; retry the request';
  } else if (errorCode === 'IMAGE_COUNT_EXCEEDED') {
    message = 'IMAGE_COUNT_EXCEEDED: Request exceeds the attachment count limit. Reduce attached media or raise maxRequestImages in gateway settings.';
  } else if (errorCode === 'IMAGES_TOO_LARGE') {
    message = 'IMAGES_TOO_LARGE: Request exceeds the total media payload size limit.';
  } else if (errorCode === 'PROMPT_TOO_LARGE' || errorCode === 'PROMPT_SIZE_LIMIT' || errorCode === 'REQUEST_TOO_LARGE') {
    message = `${errorCode}: Request exceeds the gateway payload or prompt size limit.`;
  } else if (errorCode === 'NATIVE_YOUTUBE_DISABLED') {
    message = 'NATIVE_YOUTUBE_DISABLED: Native YouTube analysis is disabled in gateway settings.';
  } else if (errorCode === 'NATIVE_YOUTUBE_URL_REQUIRED') {
    message = 'NATIVE_YOUTUBE_URL_REQUIRED: Native YouTube requests must include a public YouTube video URL.';
  } else if (errorCode === 'REMOTE_IMAGES_DISABLED') {
    message = 'REMOTE_IMAGES_DISABLED: Remote HTTP(S) image URLs are disabled in gateway settings.';
  } else if (isSafePublicMessage(error?.publicMessage)) {
    message = `${errorCode}: ${error.publicMessage}`;
  } else {
    message = errorCode;
  }

  const metadata = {};
  if (param) metadata.param = param;
  if (terminal && typeof error?.upstreamCode === 'string' && /^[A-Z0-9_]{1,80}$/.test(error.upstreamCode)) {
    metadata.upstreamCode = error.upstreamCode;
  }
  if (terminal && Number.isInteger(error?.upstreamStatus)) {
    metadata.upstreamStatus = String(error.upstreamStatus);
  }
  if (quotaReason) metadata.quotaReason = quotaReason;
  if (toolProtocolReason) metadata.toolProtocolReason = toolProtocolReason;

  return {
    error: {
      code: httpStatus,
      message,
      status: grpcStatus,
      details: [
        {
          '@type': 'type.googleapis.com/google.rpc.ErrorInfo',
          reason: errorCode,
          domain: 'gemini-app2api',
          ...(Object.keys(metadata).length ? { metadata } : {}),
        },
      ],
    },
  };
}

// ---------------------------------------------------------------------------
// 3. Model Registry (listGeminiModels & getGeminiModel)
// ---------------------------------------------------------------------------

function encodePageToken(offset) {
  return Buffer.from(`v1:${offset}`, 'utf8').toString('base64url');
}

function decodePageToken(token) {
  if (typeof token !== 'string' || !token.length || token.length > 64 || !/^[A-Za-z0-9_-]+$/.test(token)) {
    fail('INVALID_PAGE_TOKEN', 400, 'pageToken');
  }
  let decoded;
  try {
    decoded = Buffer.from(token, 'base64url').toString('utf8');
  } catch {
    fail('INVALID_PAGE_TOKEN', 400, 'pageToken');
  }
  const m = /^v1:([1-9]\d{0,5})$/.exec(decoded);
  if (!m) fail('INVALID_PAGE_TOKEN', 400, 'pageToken');
  const offset = Number.parseInt(m[1], 10);
  if (encodePageToken(offset) !== token || offset >= GEMINI_MODEL_LIST.length) {
    fail('INVALID_PAGE_TOKEN', 400, 'pageToken');
  }
  return offset;
}

export function listGeminiModels({ pageSize, pageToken } = {}) {
  const limit = pageSize !== undefined && pageSize !== null ? parsePageSizeValue(pageSize) : 50;
  const offset = pageToken !== undefined && pageToken !== null && pageToken !== ''
    ? decodePageToken(pageToken)
    : 0;
  const models = GEMINI_MODEL_LIST.slice(offset, offset + limit).map(cloneModelResource);
  const nextOffset = offset + limit;
  return {
    models,
    ...(nextOffset < GEMINI_MODEL_LIST.length ? { nextPageToken: encodePageToken(nextOffset) } : {}),
  };
}

export function getGeminiModel(modelParam) {
  const resolved = resolveGeminiModelId(modelParam);
  return cloneModelResource(GEMINI_MODELS_BY_ID[resolved]);
}

// ---------------------------------------------------------------------------
// 4. Case Normalization, Budget, Schema & Tool Helpers
// ---------------------------------------------------------------------------

function camelToSnake(name) {
  return name.replace(/[A-Z]/g, (ch) => `_${ch.toLowerCase()}`);
}

function snakeToCamel(name) {
  return name.replace(/_([a-z0-9])/g, (_, ch) => ch.toUpperCase());
}

const SAFE_IGNORED_PARAM_RE = /^[A-Za-z0-9_.-]{1,64}$/;
const MAX_IGNORED_PARAMETERS = 32;

function pushIgnoredParam(ignoredParameters, name) {
  if (!Array.isArray(ignoredParameters) || typeof name !== 'string') return;
  if (!SAFE_IGNORED_PARAM_RE.test(name)) return;
  if (ignoredParameters.length >= MAX_IGNORED_PARAMETERS) return;
  if (!ignoredParameters.includes(name)) ignoredParameters.push(name);
}

/** Normalize camelCase & snake_case keys on a protocol object.
 * Rejects duplicate camel+snake pairs on the same object with 400 INVALID_REQUEST.
 * Unknown keys fail with 400 UNSUPPORTED_PARAMETER unless `allowExtra` is true,
 * in which case `onExtra` is notified for non-null values.
 */
function normalizeKeys(
  obj,
  allowedCamelKeys,
  prefix = '',
  { unknownCode = 'UNSUPPORTED_PARAMETER', allowExtra = false, onExtra = null } = {},
) {
  if (!plainObject(obj)) fail('INVALID_REQUEST', 400, prefix || null);
  const aliasToCamel = Object.create(null);
  for (const camel of allowedCamelKeys) {
    aliasToCamel[camel] = camel;
    const snake = camelToSnake(camel);
    if (snake !== camel) aliasToCamel[snake] = camel;
  }
  const seenNormalized = new Set();
  const out = Object.create(null);
  for (const rawKey of Object.keys(obj)) {
    const canon = Object.hasOwn(aliasToCamel, rawKey)
      ? aliasToCamel[rawKey]
      : (rawKey.includes('_') ? snakeToCamel(rawKey) : rawKey);
    if (seenNormalized.has(canon)) {
      const safeParam = /^[A-Za-z0-9_.-]{1,64}$/.test(canon)
        ? (prefix ? `${prefix}.${canon}` : canon)
        : (prefix || null);
      fail('INVALID_REQUEST', 400, safeParam);
    }
    seenNormalized.add(canon);
    if (!Object.hasOwn(aliasToCamel, rawKey)) {
      if (allowExtra) {
        if (onExtra && obj[rawKey] !== undefined && obj[rawKey] !== null) {
          onExtra(canon, rawKey, obj[rawKey]);
        }
        out[rawKey] = obj[rawKey];
        continue;
      }
      const safeParam = /^[A-Za-z0-9_.-]{1,64}$/.test(rawKey)
        ? (prefix ? `${prefix}.${rawKey}` : rawKey)
        : (prefix || null);
      fail(unknownCode, 400, safeParam);
    }
    out[canon] = obj[rawKey];
  }
  return out;
}

function textValue(value, param = null) {
  if (typeof value !== 'string' || !value.isWellFormed()) fail('INVALID_TEXT', 400, param);
  if (value.length > MAX_CHARS || Buffer.byteLength(value) > PROMPT_MAX_BYTES) fail('PROMPT_TOO_LARGE', 413, param);
  return value;
}

function strippedText(value, param = null) {
  if (typeof value !== 'string') fail('INVALID_TEXT', 400, param);
  if (Buffer.byteLength(value) > PROMPT_MAX_BYTES) fail('REQUEST_TOO_LARGE', 413, param);
  if (!value.isWellFormed()) fail('INVALID_TEXT', 400, param);
  return value;
}

function validBoundedUtf8(value, maxBytes) {
  return typeof value === 'string' && value.isWellFormed() && Buffer.byteLength(value, 'utf8') <= maxBytes;
}

function canonicalJsonStringify(value) {
  if (value === null || typeof value !== 'object') return JSON.stringify(value);
  if (Array.isArray(value)) {
    return '[' + value.map((item) => (item === undefined ? 'null' : canonicalJsonStringify(item))).join(',') + ']';
  }
  const keys = Object.keys(value).sort();
  const parts = [];
  for (const key of keys) {
    const child = value[key];
    if (child === undefined) continue;
    parts.push(JSON.stringify(key) + ':' + canonicalJsonStringify(child));
  }
  return '{' + parts.join(',') + '}';
}

function geminiRequestBudget(root, { maxImages = MAX_IMAGES } = {}) {
  const imageLimit = resolveMaxImages(maxImages);
  let nodes = 0, bytes = 0, mediaBytes = 0, strippedBytes = 0, attachmentCount = 0;
  const mediaSlots = new WeakMap();
  const strippedSlots = new WeakMap();

  const markInline = (inlineObj) => {
    if (!plainObject(inlineObj)) return;
    if (++attachmentCount > imageLimit) fail('IMAGE_COUNT_EXCEEDED', 413);
    const rawMime = inlineObj.mimeType ?? inlineObj.mime_type;
    const isImage = typeof rawMime === 'string' && rawMime.trim().toLowerCase().startsWith('image/');
    mediaSlots.set(inlineObj, { key: 'data', kind: isImage ? 'image' : 'media' });
  };

  const scanPart = (part) => {
    if (!plainObject(part)) return;
    const inline = part.inlineData ?? part.inline_data;
    if (plainObject(inline)) markInline(inline);
    const strippedKeySet = new Set();
    if (Object.hasOwn(part, 'thoughtSignature')) strippedKeySet.add('thoughtSignature');
    if (Object.hasOwn(part, 'thought_signature')) strippedKeySet.add('thought_signature');
    if (part.thought === true && Object.hasOwn(part, 'text')) strippedKeySet.add('text');
    if (strippedKeySet.size > 0) strippedSlots.set(part, strippedKeySet);
    const fnResp = part.functionResponse ?? part.function_response;
    if (plainObject(fnResp) && Array.isArray(fnResp.parts) && fnResp.parts.length <= 1024) {
      for (const subPart of fnResp.parts) {
        if (!plainObject(subPart)) continue;
        const subInline = subPart.inlineData ?? subPart.inline_data;
        if (plainObject(subInline)) markInline(subInline);
      }
    }
  };

  const rootContents = root?.contents;
  if (Array.isArray(rootContents)) {
    for (const item of rootContents.slice(0, MAX_MESSAGES)) {
      if (plainObject(item) && Array.isArray(item.parts) && item.parts.length <= 1024) {
        for (const part of item.parts) scanPart(part);
      }
    }
  }

  const ancestors = new Set();
  const visit = (value, depth, slot = null) => {
    if (++nodes > REQUEST_MAX_NODES || depth > 32) fail('REQUEST_TOO_LARGE', 413);
    if (typeof value === 'string') {
      const len = Buffer.byteLength(value);
      if (slot === 'image' || slot === 'media') {
        if (len > MAX_IMAGE_URL_BYTES) fail(slot === 'media' ? 'MEDIA_TOO_LARGE' : 'IMAGE_TOO_LARGE', 413);
        mediaBytes += len;
      } else if (slot === 'stripped') {
        if (len > PROMPT_MAX_BYTES) fail('REQUEST_TOO_LARGE', 413);
        strippedBytes += len;
      } else {
        bytes += len;
      }
    } else if (value === null || value === undefined || typeof value === 'boolean') {
      bytes += 4;
    } else if (typeof value === 'number' && Number.isFinite(value)) {
      bytes += 8;
    } else {
      if (!Array.isArray(value) && !plainObject(value)) fail('INVALID_REQUEST', 400);
      if (ancestors.has(value)) fail('INVALID_REQUEST', 400);
      ancestors.add(value);
      if (Array.isArray(value)) {
        if (value.length > 32768) fail('REQUEST_TOO_LARGE', 413);
        for (let i = 0; i < value.length; i++) {
          if (!Object.hasOwn(value, i)) fail('INVALID_REQUEST', 400);
          visit(value[i], depth + 1);
        }
      } else {
        const entries = Object.entries(value);
        if (entries.length > 4096) fail('REQUEST_TOO_LARGE', 413);
        const mediaSlot = mediaSlots.get(value);
        const strippedSet = strippedSlots.get(value);
        for (const [k, child] of entries) {
          bytes += Buffer.byteLength(k);
          const childSlot =
            mediaSlot?.key === k
              ? mediaSlot.kind
              : strippedSet?.has(k)
                ? 'stripped'
                : null;
          visit(child, depth + 1, childSlot);
        }
      }
      ancestors.delete(value);
    }
    if (
      bytes > REQUEST_MAX_NON_IMAGE_BYTES ||
      mediaBytes > MAX_TOTAL_IMAGE_URL_BYTES ||
      strippedBytes > MAX_STRIPPED_REASONING_BYTES
    ) {
      fail('REQUEST_TOO_LARGE', 413);
    }
  };
  visit(root, 0);
}

const OPENAPI_TYPE_MAP = Object.freeze({
  OBJECT: 'object',
  STRING: 'string',
  ARRAY: 'array',
  INTEGER: 'integer',
  NUMBER: 'number',
  BOOLEAN: 'boolean',
  NULL: 'null',
  object: 'object',
  string: 'string',
  array: 'array',
  integer: 'integer',
  number: 'number',
  boolean: 'boolean',
  null: 'null',
});

const SCHEMA_INT_BOUND_KEYS = new Set([
  'minItems',
  'maxItems',
  'minLength',
  'maxLength',
  'minProperties',
  'maxProperties',
]);

const SCHEMA_NUMERIC_KEYS = new Set([
  'minimum',
  'maximum',
  'exclusiveMinimum',
  'exclusiveMaximum',
  'multipleOf',
]);

const OPENAPI_SCHEMA_SNAKE_MAP = Object.freeze({
  min_items: 'minItems',
  max_items: 'maxItems',
  min_length: 'minLength',
  max_length: 'maxLength',
  min_properties: 'minProperties',
  max_properties: 'maxProperties',
  any_of: 'anyOf',
  one_of: 'oneOf',
  all_of: 'allOf',
  property_ordering: 'propertyOrdering',
  additional_properties: 'additionalProperties',
  additional_items: 'additionalItems',
  prefix_items: 'prefixItems',
  pattern_properties: 'patternProperties',
  exclusive_minimum: 'exclusiveMinimum',
  exclusive_maximum: 'exclusiveMaximum',
  multiple_of: 'multipleOf',
  unique_items: 'uniqueItems',
  read_only: 'readOnly',
  write_only: 'writeOnly',
});

const OPENAPI_STRIP_KEYS = new Set(['propertyOrdering', 'example']);

function parseProtoInt64Bound(value, key, errCode) {
  if (typeof value === 'number') {
    if (!Number.isSafeInteger(value) || value < 0) fail(errCode, 400, key);
    return value;
  }
  if (typeof value === 'string' && /^(?:0|[1-9]\d{0,15})$/.test(value)) {
    const num = Number(value);
    if (Number.isSafeInteger(num) && num >= 0) return num;
  }
  fail(errCode, 400, key);
}

function parseProtoNumberBound(value, key, errCode) {
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) fail(errCode, 400, key);
    return value;
  }
  if (typeof value === 'string' && /^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(value)) {
    const num = Number(value);
    if (Number.isFinite(num)) return num;
  }
  fail(errCode, 400, key);
}

/** Normalize Gemini OpenAPI Schema (uppercase Type enums, proto3 numeric string bounds,
 * snake_case schema keywords, inert `propertyOrdering`/`example`) into standard JSON Schema
 * while preserving caller-defined property names verbatim.
 */
function normalizeGeminiOpenApiSchema(schema, { depth = 0, seen = new Set(), errCode = 'UNSUPPORTED_TOOL_SCHEMA' } = {}) {
  if (depth > 32) fail('TOOL_SIZE_LIMIT', 400);
  if (typeof schema === 'boolean') return schema;
  if (!plainObject(schema)) fail(errCode, 400);
  if (seen.has(schema)) fail(errCode, 400);
  seen.add(schema);

  const normalized = Object.create(null);
  const seenKeys = new Set();
  for (const rawKey of Object.keys(schema)) {
    const canon = Object.hasOwn(OPENAPI_SCHEMA_SNAKE_MAP, rawKey)
      ? OPENAPI_SCHEMA_SNAKE_MAP[rawKey]
      : rawKey;
    if (seenKeys.has(canon)) {
      fail('INVALID_REQUEST', 400, canon);
    }
    seenKeys.add(canon);
    normalized[canon] = schema[rawKey];
  }

  const out = {};
  for (const [key, value] of Object.entries(normalized)) {
    if (OPENAPI_STRIP_KEYS.has(key)) continue;
    if (key === 'type') {
      if (typeof value === 'string') {
        if (!Object.hasOwn(OPENAPI_TYPE_MAP, value)) fail(errCode, 400, 'type');
        out.type = OPENAPI_TYPE_MAP[value];
      } else if (Array.isArray(value)) {
        if (!value.length) fail(errCode, 400, 'type');
        out.type = value.map((item) => {
          if (typeof item !== 'string' || !Object.hasOwn(OPENAPI_TYPE_MAP, item)) fail(errCode, 400, 'type');
          return OPENAPI_TYPE_MAP[item];
        });
      } else {
        fail(errCode, 400, 'type');
      }
      continue;
    }
    if (SCHEMA_INT_BOUND_KEYS.has(key)) {
      out[key] = parseProtoInt64Bound(value, key, errCode);
      continue;
    }
    if (SCHEMA_NUMERIC_KEYS.has(key)) {
      out[key] = parseProtoNumberBound(value, key, errCode);
      continue;
    }
    if (key === 'properties' || key === '$defs' || key === 'definitions' || key === 'patternProperties') {
      if (!plainObject(value)) fail(errCode, 400, key);
      const mapOut = {};
      for (const [propName, propSchema] of Object.entries(value)) {
        mapOut[propName] = normalizeGeminiOpenApiSchema(propSchema, { depth: depth + 1, seen, errCode });
      }
      out[key] = mapOut;
      continue;
    }
    if (key === 'items') {
      if (Array.isArray(value)) {
        out.items = value.map((item) => normalizeGeminiOpenApiSchema(item, { depth: depth + 1, seen, errCode }));
      } else {
        out.items = normalizeGeminiOpenApiSchema(value, { depth: depth + 1, seen, errCode });
      }
      continue;
    }
    if (key === 'additionalProperties' || key === 'additionalItems' || key === 'not' || key === 'if' || key === 'then' || key === 'else') {
      out[key] = typeof value === 'boolean'
        ? value
        : normalizeGeminiOpenApiSchema(value, { depth: depth + 1, seen, errCode });
      continue;
    }
    if (key === 'anyOf' || key === 'oneOf' || key === 'allOf' || key === 'prefixItems') {
      if (!Array.isArray(value)) fail(errCode, 400, key);
      out[key] = value.map((item) => normalizeGeminiOpenApiSchema(item, { depth: depth + 1, seen, errCode }));
      continue;
    }
    out[key] = value;
  }

  seen.delete(schema);
  return out;
}

const THINKING_LEVEL_MAP = Object.freeze({
  MINIMAL: 0,
  NONE: 0,
  LOW: 1,
  MEDIUM: 2,
  HIGH: 2,
  XHIGH: 2,
  THINKING_LEVEL_UNSPECIFIED: 2,
});

function normalizeThinkingConfig(rawConfig, ignoredParameters) {
  if (rawConfig === undefined || rawConfig === null) return 2;
  const cfg = normalizeKeys(
    rawConfig,
    ['thinkingLevel', 'thinkingBudget', 'includeThoughts'],
    'generationConfig.thinkingConfig',
    {
      allowExtra: true,
      onExtra: (canon) => pushIgnoredParam(ignoredParameters, canon),
    },
  );
  const hasLevel = cfg.thinkingLevel !== undefined && cfg.thinkingLevel !== null;
  const hasBudget = cfg.thinkingBudget !== undefined && cfg.thinkingBudget !== null;
  if (hasLevel && hasBudget) {
    fail('CONFLICTING_THINKING_SETTINGS', 400, 'generationConfig.thinkingConfig');
  }

  let level = 2;
  if (hasLevel) {
    if (typeof cfg.thinkingLevel !== 'string') {
      fail('INVALID_THINKING_LEVEL', 400, 'generationConfig.thinkingConfig.thinkingLevel');
    }
    const key = cfg.thinkingLevel.trim().toUpperCase();
    if (!Object.hasOwn(THINKING_LEVEL_MAP, key)) {
      fail('INVALID_THINKING_LEVEL', 400, 'generationConfig.thinkingConfig.thinkingLevel');
    }
    level = THINKING_LEVEL_MAP[key];
  } else if (hasBudget) {
    const budget = cfg.thinkingBudget;
    if (typeof budget !== 'number' || !Number.isSafeInteger(budget) || budget < -1) {
      fail('INVALID_THINKING_BUDGET', 400, 'generationConfig.thinkingConfig.thinkingBudget');
    }
    if (budget === 0) level = 0;
    else if (budget === -1) level = 2;
    else if (budget <= 1024) level = 1;
    else level = 2;
  }

  if (cfg.includeThoughts !== undefined && cfg.includeThoughts !== null) {
    if (typeof cfg.includeThoughts !== 'boolean') {
      fail('INVALID_REQUEST', 400, 'generationConfig.thinkingConfig.includeThoughts');
    }
    if (cfg.includeThoughts === true) {
      pushIgnoredParam(ignoredParameters, 'includeThoughts');
    }
  }
  return level;
}

function normalizeGenerationConfig(rawConfig, ignoredParameters, ignoredTokenParameters) {
  if (rawConfig === undefined || rawConfig === null) {
    return {
      thinkingLevel: 2,
      responseFormat: undefined,
      modalities: null,
      imageConfig: null,
    };
  }
  const cfg = normalizeKeys(
    rawConfig,
    [
      'thinkingConfig',
      'responseMimeType',
      'responseSchema',
      'responseJsonSchema',
      'responseModalities',
      'imageConfig',
      'temperature',
      'topP',
      'topK',
      'maxOutputTokens',
      'stopSequences',
      'presencePenalty',
      'frequencyPenalty',
      'seed',
      'candidateCount',
      'responseLogprobs',
      'logprobs',
      'speechConfig',
      'mediaResolution',
      'routingConfig',
    ],
    'generationConfig',
    {
      allowExtra: true,
      onExtra: (canon) => pushIgnoredParam(ignoredParameters, canon),
    },
  );

  // Non-context generationConfig options that cannot be forwarded to Robin are
  // ignored cleanly and reported via X-Gemini-Ignored-Parameters.
  if (cfg.responseLogprobs !== undefined && cfg.responseLogprobs !== null && cfg.responseLogprobs !== false) {
    pushIgnoredParam(ignoredParameters, 'responseLogprobs');
  }
  if (cfg.logprobs !== undefined && cfg.logprobs !== null) {
    pushIgnoredParam(ignoredParameters, 'logprobs');
  }
  if (cfg.speechConfig !== undefined && cfg.speechConfig !== null) {
    pushIgnoredParam(ignoredParameters, 'speechConfig');
  }
  if (cfg.mediaResolution !== undefined && cfg.mediaResolution !== null) {
    pushIgnoredParam(ignoredParameters, 'mediaResolution');
  }
  if (cfg.routingConfig !== undefined && cfg.routingConfig !== null) {
    pushIgnoredParam(ignoredParameters, 'routingConfig');
  }

  if (cfg.candidateCount !== undefined && cfg.candidateCount !== null) {
    if (typeof cfg.candidateCount !== 'number' || !Number.isSafeInteger(cfg.candidateCount) || cfg.candidateCount !== 1) {
      fail('UNSUPPORTED_PARAMETER', 400, 'generationConfig.candidateCount');
    }
  }

  // Advisory sampling & token parameters (validated, tracked as ignored, never forwarded to Robin).
  if (cfg.temperature !== undefined && cfg.temperature !== null) {
    if (typeof cfg.temperature !== 'number' || !Number.isFinite(cfg.temperature) || cfg.temperature < 0 || cfg.temperature > 2) {
      fail('INVALID_REQUEST', 400, 'generationConfig.temperature');
    }
    pushIgnoredParam(ignoredParameters, 'temperature');
  }
  if (cfg.topP !== undefined && cfg.topP !== null) {
    if (typeof cfg.topP !== 'number' || !Number.isFinite(cfg.topP) || cfg.topP < 0 || cfg.topP > 1) {
      fail('INVALID_REQUEST', 400, 'generationConfig.topP');
    }
    pushIgnoredParam(ignoredParameters, 'topP');
  }
  if (cfg.topK !== undefined && cfg.topK !== null) {
    if (typeof cfg.topK !== 'number' || !Number.isFinite(cfg.topK) || cfg.topK < 1) {
      fail('INVALID_REQUEST', 400, 'generationConfig.topK');
    }
    pushIgnoredParam(ignoredParameters, 'topK');
  }
  if (cfg.maxOutputTokens !== undefined && cfg.maxOutputTokens !== null) {
    if (typeof cfg.maxOutputTokens !== 'number' || !Number.isSafeInteger(cfg.maxOutputTokens) || cfg.maxOutputTokens < 1) {
      fail('INVALID_REQUEST', 400, 'generationConfig.maxOutputTokens');
    }
    pushIgnoredParam(ignoredParameters, 'maxOutputTokens');
    ignoredTokenParameters.push('maxOutputTokens');
  }
  if (cfg.stopSequences !== undefined && cfg.stopSequences !== null) {
    if (
      !Array.isArray(cfg.stopSequences) ||
      cfg.stopSequences.length > 16 ||
      cfg.stopSequences.some((s) => !validBoundedUtf8(s, 256))
    ) {
      fail('INVALID_REQUEST', 400, 'generationConfig.stopSequences');
    }
    if (cfg.stopSequences.length > 0) pushIgnoredParam(ignoredParameters, 'stopSequences');
  }
  if (cfg.presencePenalty !== undefined && cfg.presencePenalty !== null) {
    if (typeof cfg.presencePenalty !== 'number' || !Number.isFinite(cfg.presencePenalty) || cfg.presencePenalty < -2 || cfg.presencePenalty > 2) {
      fail('INVALID_REQUEST', 400, 'generationConfig.presencePenalty');
    }
    pushIgnoredParam(ignoredParameters, 'presencePenalty');
  }
  if (cfg.frequencyPenalty !== undefined && cfg.frequencyPenalty !== null) {
    if (typeof cfg.frequencyPenalty !== 'number' || !Number.isFinite(cfg.frequencyPenalty) || cfg.frequencyPenalty < -2 || cfg.frequencyPenalty > 2) {
      fail('INVALID_REQUEST', 400, 'generationConfig.frequencyPenalty');
    }
    pushIgnoredParam(ignoredParameters, 'frequencyPenalty');
  }
  if (cfg.seed !== undefined && cfg.seed !== null) {
    if (typeof cfg.seed !== 'number' || !Number.isSafeInteger(cfg.seed)) {
      fail('INVALID_REQUEST', 400, 'generationConfig.seed');
    }
    pushIgnoredParam(ignoredParameters, 'seed');
  }

  const thinkingLevel = normalizeThinkingConfig(cfg.thinkingConfig, ignoredParameters);

  // Structured outputs
  const hasResponseSchema = cfg.responseSchema !== undefined && cfg.responseSchema !== null;
  const hasResponseJsonSchema = cfg.responseJsonSchema !== undefined && cfg.responseJsonSchema !== null;
  if (hasResponseSchema && hasResponseJsonSchema) {
    fail('CONFLICTING_RESPONSE_SCHEMA', 400, 'generationConfig.responseSchema');
  }
  let responseFormat;
  const rawMime = cfg.responseMimeType;
  if (rawMime === undefined || rawMime === null || rawMime === 'text/plain') {
    if (hasResponseSchema || hasResponseJsonSchema) {
      fail('INVALID_RESPONSE_FORMAT', 400, 'generationConfig.responseMimeType');
    }
  } else if (rawMime === 'application/json') {
    if (hasResponseSchema) {
      const normalizedSchema = normalizeGeminiOpenApiSchema(cfg.responseSchema, {
        errCode: 'UNSUPPORTED_OUTPUT_SCHEMA',
      });
      const compiled = compileOutputSchema(stripSchemaAnnotations(normalizedSchema));
      responseFormat = {
        type: 'json_schema',
        json_schema: {
          name: 'gemini_response_schema',
          schema: compiled,
        },
      };
    } else if (hasResponseJsonSchema) {
      if (!plainObject(cfg.responseJsonSchema)) {
        fail('INVALID_RESPONSE_FORMAT', 400, 'generationConfig.responseJsonSchema');
      }
      const compiled = compileOutputSchema(stripSchemaAnnotations(cfg.responseJsonSchema));
      responseFormat = {
        type: 'json_schema',
        json_schema: {
          name: 'gemini_response_schema',
          schema: compiled,
        },
      };
    } else {
      responseFormat = { type: 'json_value' };
    }
  } else {
    fail('UNSUPPORTED_RESPONSE_MIME_TYPE', 400, 'generationConfig.responseMimeType');
  }

  // Response modalities
  let modalities = null;
  if (cfg.responseModalities !== undefined && cfg.responseModalities !== null) {
    if (!Array.isArray(cfg.responseModalities) || !cfg.responseModalities.length || cfg.responseModalities.length > 8) {
      fail('UNSUPPORTED_RESPONSE_MODALITY', 400, 'generationConfig.responseModalities');
    }
    const normalizedModalities = [];
    for (const item of cfg.responseModalities) {
      if (typeof item !== 'string') {
        fail('UNSUPPORTED_RESPONSE_MODALITY', 400, 'generationConfig.responseModalities');
      }
      const upper = item.trim().toUpperCase();
      if (upper === 'AUDIO' || (upper !== 'TEXT' && upper !== 'IMAGE')) {
        fail('UNSUPPORTED_RESPONSE_MODALITY', 400, 'generationConfig.responseModalities');
      }
      if (!normalizedModalities.includes(upper)) normalizedModalities.push(upper);
    }
    modalities = normalizedModalities;
  }

  // Image config
  let imageConfig = null;
  if (cfg.imageConfig !== undefined && cfg.imageConfig !== null) {
    const ic = normalizeKeys(cfg.imageConfig, ['aspectRatio', 'imageSize'], 'generationConfig.imageConfig', {
      allowExtra: true,
      onExtra: (canon) => pushIgnoredParam(ignoredParameters, canon),
    });
    if (ic.imageSize !== undefined && ic.imageSize !== null) {
      pushIgnoredParam(ignoredParameters, 'imageSize');
    }
    let aspectRatio = null;
    if (ic.aspectRatio !== undefined && ic.aspectRatio !== null && ic.aspectRatio !== '') {
      if (typeof ic.aspectRatio !== 'string' || !IMAGE_GEN_ASPECT_RATIOS.includes(ic.aspectRatio.trim())) {
        fail('INVALID_ASPECT_RATIO', 400, 'generationConfig.imageConfig.aspectRatio');
      }
      aspectRatio = ic.aspectRatio.trim();
    }
    imageConfig = { aspectRatio };
  }

  return { thinkingLevel, responseFormat, modalities, imageConfig };
}

function normalizeSafetySettings(rawSettings, ignoredParameters) {
  if (rawSettings === undefined || rawSettings === null) return;
  if (!Array.isArray(rawSettings) || rawSettings.length > 32) {
    fail('INVALID_REQUEST', 400, 'safetySettings');
  }
  for (const item of rawSettings) {
    const setting = normalizeKeys(item, ['category', 'threshold'], 'safetySettings', { allowExtra: true });
    if (
      typeof setting.category !== 'string' ||
      !validBoundedUtf8(setting.category, 128) ||
      typeof setting.threshold !== 'string' ||
      !validBoundedUtf8(setting.threshold, 128)
    ) {
      fail('INVALID_REQUEST', 400, 'safetySettings');
    }
  }
  if (rawSettings.length > 0) pushIgnoredParam(ignoredParameters, 'safetySettings');
}

const UNSUPPORTED_TOOL_KEYS = new Set([
  'codeExecution',
  'urlContext',
  'googleMaps',
  'computerUse',
  'fileSearch',
  'googleSearchRetrieval',
  'enterpriseWebSearch',
  'retrieval',
]);

function normalizeToolsAndConfig(rawTools, rawToolConfig, ignoredParameters = null) {
  let googleSearch = false;
  const declaredTools = [];

  if (rawTools !== undefined && rawTools !== null) {
    if (!Array.isArray(rawTools) || rawTools.length > 256) {
      fail('INVALID_TOOLS', 400, 'tools');
    }
    for (const rawTool of rawTools) {
      const tool = normalizeKeys(
        rawTool,
        [
          'functionDeclarations',
          'googleSearch',
          'googleSearchRetrieval',
          'codeExecution',
          'urlContext',
          'googleMaps',
          'computerUse',
          'fileSearch',
          'enterpriseWebSearch',
          'retrieval',
        ],
        'tools',
        { unknownCode: 'UNSUPPORTED_TOOL_TYPE' },
      );

      for (const badKey of UNSUPPORTED_TOOL_KEYS) {
        if (tool[badKey] !== undefined && tool[badKey] !== null) {
          fail('UNSUPPORTED_TOOL_TYPE', 400, `tools.${badKey}`);
        }
      }

      const hasFnDecl = tool.functionDeclarations !== undefined && tool.functionDeclarations !== null;
      const hasGoogleSearch = tool.googleSearch !== undefined && tool.googleSearch !== null;
      if (!hasFnDecl && !hasGoogleSearch) {
        fail('INVALID_TOOLS', 400, 'tools');
      }

      if (hasGoogleSearch) {
        if (!plainObject(tool.googleSearch)) {
          fail('UNSUPPORTED_TOOL_TYPE', 400, 'tools.googleSearch');
        }
        for (const [rawKey, val] of Object.entries(tool.googleSearch)) {
          if (val !== undefined && val !== null) {
            const canon = rawKey.includes('_') ? snakeToCamel(rawKey) : rawKey;
            pushIgnoredParam(ignoredParameters, canon);
          }
        }
        googleSearch = true;
      }

      if (hasFnDecl) {
        if (!Array.isArray(tool.functionDeclarations)) {
          fail('INVALID_TOOL_DECLARATION', 400, 'tools.functionDeclarations');
        }
        for (const rawDecl of tool.functionDeclarations) {
          const decl = normalizeKeys(
            rawDecl,
            ['name', 'description', 'parameters', 'parametersJsonSchema', 'response', 'behavior'],
            'tools.functionDeclarations',
            {
              allowExtra: true,
              onExtra: (canon) => pushIgnoredParam(ignoredParameters, canon),
            },
          );
          if (decl.behavior !== undefined && decl.behavior !== null) {
            if (typeof decl.behavior !== 'string') {
              fail('INVALID_TOOL_DECLARATION', 400, 'tools.functionDeclarations.behavior');
            }
            const upperBehavior = decl.behavior.trim().toUpperCase();
            if (upperBehavior === 'NON_BLOCKING') {
              fail('UNSUPPORTED_PARAMETER', 400, 'tools.functionDeclarations.behavior');
            }
            if (upperBehavior !== 'BLOCKING' && upperBehavior !== 'UNSPECIFIED') {
              pushIgnoredParam(ignoredParameters, 'behavior');
            }
          }
          if (decl.response !== undefined && decl.response !== null) {
            pushIgnoredParam(ignoredParameters, 'response');
          }
          if (typeof decl.name !== 'string' || !TOOL_NAME_RE.test(decl.name)) {
            fail('INVALID_TOOL_DECLARATION', 400, 'tools.functionDeclarations.name');
          }
          if (decl.description !== undefined && decl.description !== null && typeof decl.description !== 'string') {
            fail('INVALID_TOOL_DECLARATION', 400, 'tools.functionDeclarations.description');
          }
          const hasParams = decl.parameters !== undefined && decl.parameters !== null;
          const hasJsonParams = decl.parametersJsonSchema !== undefined && decl.parametersJsonSchema !== null;
          if (hasParams && hasJsonParams) {
            fail('INVALID_TOOL_DECLARATION', 400, 'tools.functionDeclarations.parameters');
          }
          let parameters;
          if (hasParams) {
            parameters = stripSchemaAnnotations(
              normalizeGeminiOpenApiSchema(decl.parameters, { errCode: 'UNSUPPORTED_TOOL_SCHEMA' }),
            );
          } else if (hasJsonParams) {
            if (!plainObject(decl.parametersJsonSchema)) {
              fail('INVALID_TOOL_DECLARATION', 400, 'tools.functionDeclarations.parametersJsonSchema');
            }
            parameters = stripSchemaAnnotations(decl.parametersJsonSchema);
          }
          declaredTools.push({
            type: 'function',
            function: {
              name: decl.name,
              ...(decl.description !== undefined && decl.description !== null ? { description: decl.description } : {}),
              ...(parameters !== undefined ? { parameters } : {}),
            },
          });
        }
      }
    }
  }

  let mode = 'AUTO';
  let allowedFunctionNames = null;
  let hasToolConfig = false;

  if (rawToolConfig !== undefined && rawToolConfig !== null) {
    hasToolConfig = true;
    const tc = normalizeKeys(rawToolConfig, ['functionCallingConfig'], 'toolConfig', {
      allowExtra: true,
      onExtra: (canon) => pushIgnoredParam(ignoredParameters, canon),
    });
    if (tc.functionCallingConfig !== undefined && tc.functionCallingConfig !== null) {
      const fcc = normalizeKeys(
        tc.functionCallingConfig,
        ['mode', 'allowedFunctionNames'],
        'toolConfig.functionCallingConfig',
        {
          allowExtra: true,
          onExtra: (canon) => pushIgnoredParam(ignoredParameters, canon),
        },
      );
      if (fcc.mode !== undefined && fcc.mode !== null) {
        if (typeof fcc.mode !== 'string') {
          fail('UNSUPPORTED_TOOL_CHOICE', 400, 'toolConfig.functionCallingConfig.mode');
        }
        const upperMode = fcc.mode.trim().toUpperCase();
        if (upperMode === 'MODE_UNSPECIFIED' || upperMode === 'AUTO') mode = 'AUTO';
        else if (upperMode === 'NONE' || upperMode === 'ANY' || upperMode === 'VALIDATED') mode = upperMode;
        else fail('UNSUPPORTED_TOOL_CHOICE', 400, 'toolConfig.functionCallingConfig.mode');
      }
      if (fcc.allowedFunctionNames !== undefined && fcc.allowedFunctionNames !== null) {
        if (
          !Array.isArray(fcc.allowedFunctionNames) ||
          !fcc.allowedFunctionNames.length ||
          fcc.allowedFunctionNames.length > 256 ||
          fcc.allowedFunctionNames.some((n) => typeof n !== 'string' || !TOOL_NAME_RE.test(n)) ||
          new Set(fcc.allowedFunctionNames).size !== fcc.allowedFunctionNames.length
        ) {
          fail('UNSUPPORTED_TOOL_CHOICE', 400, 'toolConfig.functionCallingConfig.allowedFunctionNames');
        }
        allowedFunctionNames = [...fcc.allowedFunctionNames];
      }
    }
  }

  if (googleSearch && (declaredTools.length > 0 || hasToolConfig)) {
    fail('NATIVE_SEARCH_TOOL_CONFLICT', 400, 'tools');
  }

  if (googleSearch) {
    return { googleSearch: true, activeTools: [], toolChoice: 'auto', declaredToolNames: new Set() };
  }

  // Validate all declared tools first (catches duplicate names / invalid schemas even if filtered out).
  const fullPolicy = compileToolPolicy(declaredTools, 'auto');
  const declaredToolNames = new Set(fullPolicy.registry.keys());

  if (allowedFunctionNames !== null) {
    if (mode === 'NONE') {
      fail('UNSUPPORTED_TOOL_CHOICE', 400, 'toolConfig.functionCallingConfig.allowedFunctionNames');
    }
    for (const name of allowedFunctionNames) {
      if (!declaredToolNames.has(name)) {
        fail('UNDECLARED_TOOL', 400, 'toolConfig.functionCallingConfig.allowedFunctionNames');
      }
    }
  }

  let activeTools = declaredTools;
  let toolChoice = 'auto';

  if (mode === 'NONE') {
    toolChoice = 'none';
  } else if (mode === 'ANY') {
    if (!declaredTools.length) {
      fail('TOOLS_REQUIRED', 400, 'tools');
    }
    if (allowedFunctionNames !== null && allowedFunctionNames.length === 1) {
      toolChoice = { type: 'function', function: { name: allowedFunctionNames[0] } };
    } else if (allowedFunctionNames !== null && allowedFunctionNames.length >= 2) {
      const allowSet = new Set(allowedFunctionNames);
      activeTools = declaredTools.filter((t) => allowSet.has(t.function.name));
      toolChoice = 'required';
    } else {
      toolChoice = 'required';
    }
  } else {
    // AUTO or VALIDATED
    if (allowedFunctionNames !== null) {
      const allowSet = new Set(allowedFunctionNames);
      activeTools = declaredTools.filter((t) => allowSet.has(t.function.name));
    }
    toolChoice = 'auto';
  }

  return { googleSearch: false, activeTools, toolChoice, declaredToolNames };
}

function isGoogleFilesApiUri(rawUrl) {
  let parsed;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return false;
  }
  const host = parsed.hostname.toLowerCase();
  if (host === 'generativelanguage.googleapis.com' && /^\/(?:upload\/)?v1(?:alpha|beta)?\/files(?:\/|$)/i.test(parsed.pathname)) {
    return true;
  }
  return false;
}

function normalizeInlineDataPart(rawInline, imageCache, { role = 'user', paramPrefix = 'contents.parts.inlineData' } = {}) {
  const inline = normalizeKeys(rawInline, ['mimeType', 'data', 'displayName'], paramPrefix);
  if (typeof inline.mimeType !== 'string' || !inline.mimeType.trim()) {
    fail('UNSUPPORTED_MEDIA_FORMAT', 400, `${paramPrefix}.mimeType`);
  }
  if (typeof inline.data !== 'string' || !inline.data.length) {
    fail('INVALID_MEDIA_BYTES', 400, `${paramPrefix}.data`);
  }
  const rawMime = inline.mimeType.trim().toLowerCase();
  const semiIdx = rawMime.indexOf(';');
  const mime = semiIdx >= 0 ? rawMime.slice(0, semiIdx).trim() : rawMime;
  const isImage = SUPPORTED_IMAGE_MIME_SET.has(mime);
  if (role !== 'user') {
    fail(isImage ? 'UNSUPPORTED_IMAGE_ROLE' : 'UNSUPPORTED_MEDIA_ROLE', 400, paramPrefix);
  }
  if (isImage) {
    const dataUrl = `data:${mime};base64,${inline.data}`;
    return {
      kind: 'image',
      part: { type: 'image_url', image_url: { url: normalizeImageUrl(dataUrl, 'auto', imageCache), detail: 'auto' } },
      dataUrl,
    };
  }
  if (Object.hasOwn(AUDIO_MIME_TO_FORMAT, mime)) {
    const format = AUDIO_MIME_TO_FORMAT[mime];
    return {
      kind: 'audio',
      part: { type: 'input_audio', input_audio: normalizeAudioInput({ data: inline.data, format }, imageCache) },
    };
  }
  if (Object.hasOwn(VIDEO_MIME_ALIASES, mime)) {
    const canonicalMime = VIDEO_MIME_ALIASES[mime];
    const dataUrl = `data:${canonicalMime};base64,${inline.data}`;
    return {
      kind: 'video',
      part: { type: 'video_url', video_url: { url: normalizeVideoUrl(dataUrl, imageCache) } },
    };
  }
  if (Object.hasOwn(DOCUMENT_MIME_ALIASES, mime)) {
    const canonicalMime = DOCUMENT_MIME_ALIASES[mime];
    const dataUrl = `data:${canonicalMime};base64,${inline.data}`;
    const docInput = {
      file_data: dataUrl,
      ...(inline.displayName !== undefined && inline.displayName !== null ? { filename: inline.displayName } : {}),
    };
    return {
      kind: 'document',
      part: { type: 'file', file: normalizeDocumentFile(docInput, imageCache) },
    };
  }
  fail('UNSUPPORTED_MEDIA_FORMAT', 400, `${paramPrefix}.mimeType`);
}

function normalizeFileDataPart(rawFileData, imageCache, { role = 'user', allowYouTube = true, paramPrefix = 'contents.parts.fileData' } = {}) {
  const fd = normalizeKeys(rawFileData, ['mimeType', 'fileUri', 'displayName'], paramPrefix);
  if (typeof fd.fileUri !== 'string' || !fd.fileUri.trim() || !fd.fileUri.isWellFormed()) {
    fail('UNSUPPORTED_FILE_URI', 400, `${paramPrefix}.fileUri`);
  }
  const uri = fd.fileUri.trim();
  if (!/^https?:\/\//i.test(uri) || isGoogleFilesApiUri(uri)) {
    fail('UNSUPPORTED_FILE_URI', 400, `${paramPrefix}.fileUri`);
  }
  const rawMime = fd.mimeType !== undefined && fd.mimeType !== null && fd.mimeType !== ''
    ? (typeof fd.mimeType === 'string' ? fd.mimeType.trim().toLowerCase() : null)
    : null;
  if (fd.mimeType !== undefined && fd.mimeType !== null && fd.mimeType !== '' && rawMime === null) {
    fail('UNSUPPORTED_FILE_URI', 400, `${paramPrefix}.mimeType`);
  }

  // Check public YouTube URL first.
  const ytId = extractPublicYouTubeVideoId(uri);
  if (ytId) {
    if (!allowYouTube) {
      fail('NATIVE_YOUTUBE_TOOL_HISTORY_UNSUPPORTED', 400, `${paramPrefix}.fileUri`);
    }
    if (role !== 'user') {
      fail('UNSUPPORTED_MEDIA_ROLE', 400, paramPrefix);
    }
    if (rawMime !== null && !rawMime.startsWith('video/')) {
      fail('UNSUPPORTED_FILE_URI', 400, `${paramPrefix}.mimeType`);
    }
    return {
      kind: 'youtube',
      url: normalizePublicYouTubeUrl(uri),
    };
  }

  // Non-YouTube public HTTP(S) URL: only supported for images (with image MIME or omitted MIME).
  if (rawMime !== null && !SUPPORTED_IMAGE_MIME_SET.has(rawMime)) {
    fail('UNSUPPORTED_FILE_URI', 400, `${paramPrefix}.mimeType`);
  }
  if (role !== 'user') {
    fail('UNSUPPORTED_IMAGE_ROLE', 400, paramPrefix);
  }
  const normalizedUrl = normalizeImageUrl(uri, 'auto', imageCache);
  return {
    kind: 'remote_image',
    url: normalizedUrl,
    part: { type: 'image_url', image_url: { url: normalizedUrl, detail: 'auto' } },
  };
}

const PART_IGNORED_METADATA_KEYS = Object.freeze([
  'spreadsheetMetadata',
  'documentMetadata',
  'audioMetadata',
  'audioTranscription',
  'mediaResolution',
  'mediaProcessing',
  'partMetadata',
  'speechMetadata',
  'videoMetadata',
]);

const FUNCTION_RESPONSE_PART_IGNORED_METADATA_KEYS = Object.freeze([
  'spreadsheetMetadata',
  'documentMetadata',
  'audioMetadata',
  'mediaResolution',
  'mediaProcessing',
  'videoMetadata',
]);

function normalizeSystemInstruction(rawSystem, ignoredParameters = null) {
  if (rawSystem === undefined || rawSystem === null) return null;
  const sys = normalizeKeys(rawSystem, ['role', 'parts'], 'systemInstruction');
  if (sys.role !== undefined && sys.role !== null) {
    if (!['system', 'developer', 'user'].includes(sys.role)) {
      fail('UNSUPPORTED_ROLE', 400, 'systemInstruction.role');
    }
  }
  if (!Array.isArray(sys.parts) || !sys.parts.length || sys.parts.length > 1024) {
    fail('INVALID_MESSAGE_CONTENT', 400, 'systemInstruction.parts');
  }
  const texts = [];
  for (const rawPart of sys.parts) {
    const part = normalizeKeys(rawPart, ['text', 'thought', 'thoughtSignature', 'partMetadata'], 'systemInstruction.parts');
    if (part.thought !== undefined && part.thought !== null && part.thought !== false) {
      fail('UNSUPPORTED_PARAMETER', 400, 'systemInstruction.parts.thought');
    }
    if (part.thoughtSignature !== undefined && part.thoughtSignature !== null) {
      strippedText(part.thoughtSignature, 'systemInstruction.parts.thoughtSignature');
    }
    if (part.partMetadata !== undefined && part.partMetadata !== null) {
      pushIgnoredParam(ignoredParameters, 'partMetadata');
    }
    if (part.text === undefined) {
      fail('UNSUPPORTED_CONTENT_TYPE', 400, 'systemInstruction.parts');
    }
    texts.push(textValue(part.text, 'systemInstruction.parts.text'));
  }
  return texts.join('');
}

function normalizeGeminiPart(rawPart, prefix = 'contents.parts', ignoredParameters = null) {
  const part = normalizeKeys(
    rawPart,
    [
      'text',
      'thought',
      'thoughtSignature',
      'inlineData',
      'fileData',
      'functionCall',
      'functionResponse',
      'executableCode',
      'codeExecutionResult',
      'toolCall',
      'toolResponse',
      ...PART_IGNORED_METADATA_KEYS,
    ],
    prefix,
  );
  for (const metaKey of PART_IGNORED_METADATA_KEYS) {
    if (part[metaKey] !== undefined && part[metaKey] !== null) {
      pushIgnoredParam(ignoredParameters, metaKey);
    }
  }
  if (part.executableCode !== undefined && part.executableCode !== null) {
    fail('UNSUPPORTED_CONTENT_TYPE', 400, `${prefix}.executableCode`);
  }
  if (part.codeExecutionResult !== undefined && part.codeExecutionResult !== null) {
    fail('UNSUPPORTED_CONTENT_TYPE', 400, `${prefix}.codeExecutionResult`);
  }
  if (part.toolCall !== undefined && part.toolCall !== null) {
    fail('UNSUPPORTED_CONTENT_TYPE', 400, `${prefix}.toolCall`);
  }
  if (part.toolResponse !== undefined && part.toolResponse !== null) {
    fail('UNSUPPORTED_CONTENT_TYPE', 400, `${prefix}.toolResponse`);
  }
  if (part.thought !== undefined && part.thought !== null && typeof part.thought !== 'boolean') {
    fail('INVALID_REQUEST', 400, `${prefix}.thought`);
  }
  if (part.thoughtSignature !== undefined && part.thoughtSignature !== null) {
    strippedText(part.thoughtSignature, `${prefix}.thoughtSignature`);
  }
  return part;
}

// ---------------------------------------------------------------------------
// 5. GenerateContent Request Normalization
// ---------------------------------------------------------------------------

export function normalizeGeminiGenerateRequest(
  body,
  {
    modelParam,
    maxImages = MAX_IMAGES,
    maxPromptBytes = MAX_IMAGE_GEN_PROMPT_BYTES,
    maxImageGenRefs = MAX_IMAGE_GEN_REFERENCE_IMAGES,
    nativeYoutubeEnabled = undefined,
  } = {},
) {
  if (!plainObject(body)) fail('INVALID_REQUEST', 400);
  const imageLimit = resolveMaxImages(maxImages);
  geminiRequestBudget(body, { maxImages: imageLimit });

  const ignoredParameters = [];
  const ignoredTokenParameters = [];

  const root = normalizeKeys(
    body,
    [
      'model',
      'contents',
      'systemInstruction',
      'tools',
      'toolConfig',
      'generationConfig',
      'safetySettings',
      'cachedContent',
    ],
    '',
    {
      allowExtra: true,
      onExtra: (canon) => pushIgnoredParam(ignoredParameters, canon),
    },
  );

  if (root.cachedContent !== undefined && root.cachedContent !== null) {
    fail('UNSUPPORTED_PARAMETER', 400, 'cachedContent');
  }

  // Resolve and verify model identity.
  const urlModel = modelParam !== undefined && modelParam !== null ? resolveGeminiModelId(modelParam) : null;
  const bodyModel = root.model !== undefined && root.model !== null ? resolveGeminiModelId(root.model) : null;
  if (urlModel && bodyModel && urlModel !== bodyModel) {
    fail('INVALID_REQUEST', 400, 'model');
  }
  const model = urlModel ?? bodyModel;
  if (!model) fail('MODEL_NOT_FOUND', 404, 'model');

  normalizeSafetySettings(root.safetySettings, ignoredParameters);
  const { thinkingLevel, responseFormat, modalities, imageConfig } = normalizeGenerationConfig(
    root.generationConfig,
    ignoredParameters,
    ignoredTokenParameters,
  );

  const isImageOnlyModel = IMAGE_ONLY_MODEL_SET.has(model);
  const wantsImage =
    modalities !== null
      ? modalities.includes('IMAGE')
      : isImageOnlyModel;
  const includeText =
    modalities !== null
      ? modalities.includes('TEXT')
      : isImageOnlyModel;

  if (isImageOnlyModel && !wantsImage) {
    fail('UNSUPPORTED_RESPONSE_MODALITY', 400, 'generationConfig.responseModalities');
  }
  if (!wantsImage && imageConfig !== null) {
    pushIgnoredParam(ignoredParameters, 'imageConfig');
  }

  // Validate contents array upfront.
  if (!Array.isArray(root.contents) || !root.contents.length) {
    fail('MESSAGES_REQUIRED', 400, 'contents');
  }
  if (root.contents.length > MAX_MESSAGES) {
    fail('REQUEST_TOO_LARGE', 413, 'contents');
  }

  const imageCache = createValidatedImageCache();

  // -------------------------------------------------------------------------
  // Image Generation Branch (`responseModalities` contains IMAGE or nano-banana*)
  // -------------------------------------------------------------------------
  if (wantsImage) {
    if (!GEMINI_IMAGE_CAPABLE_MODELS.has(model)) {
      fail(
        'UNSUPPORTED_MODEL',
        400,
        'model',
        `Model "${model}" does not support IMAGE responseModalities. Supported: nano-banana, nano-banana-3, gemini-neon, gemini-hydrogen.`,
      );
    }
    if (root.tools !== undefined && root.tools !== null && (!Array.isArray(root.tools) || root.tools.length > 0)) {
      fail('UNSUPPORTED_PARAMETER', 400, 'tools');
    }
    if (root.toolConfig !== undefined && root.toolConfig !== null) {
      fail('UNSUPPORTED_PARAMETER', 400, 'toolConfig');
    }
    if (responseFormat !== undefined) {
      fail('UNSUPPORTED_PARAMETER', 400, 'generationConfig.responseMimeType');
    }
    if (root.systemInstruction !== undefined && root.systemInstruction !== null) {
      fail('UNSUPPORTED_PARAMETER', 400, 'systemInstruction');
    }
    if (root.contents.length !== 1) {
      fail('INVALID_REQUEST', 400, 'contents', 'Image generation requires a single-turn user content message.');
    }
    const singleContent = normalizeKeys(root.contents[0], ['role', 'parts'], 'contents');
    const role = singleContent.role === undefined || singleContent.role === null ? 'user' : singleContent.role;
    if (role !== 'user') {
      fail('UNSUPPORTED_ROLE', 400, 'contents.role');
    }
    if (!Array.isArray(singleContent.parts) || !singleContent.parts.length || singleContent.parts.length > 1024) {
      fail('INVALID_MESSAGE_CONTENT', 400, 'contents.parts');
    }

    const effectiveRefLimit =
      Number.isSafeInteger(maxImageGenRefs) && maxImageGenRefs > 0
        ? Math.min(maxImageGenRefs, MAX_IMAGE_GEN_REFERENCE_IMAGES)
        : MAX_IMAGE_GEN_REFERENCE_IMAGES;

    const textChunks = [];
    const orderedRefSpec = [];
    const inlineDataUrls = [];
    let hasRemoteImages = false;

    for (const rawPart of singleContent.parts) {
      const part = normalizeGeminiPart(rawPart, 'contents.parts', ignoredParameters);
      if (part.thought === true) {
        fail('UNSUPPORTED_PARAMETER', 400, 'contents.parts.thought');
      }
      const payloads = ['text', 'inlineData', 'fileData', 'functionCall', 'functionResponse'].filter(
        (k) => part[k] !== undefined && part[k] !== null,
      );
      if (payloads.length !== 1) fail('INVALID_MESSAGE_CONTENT', 400, 'contents.parts');
      const kind = payloads[0];
      if (kind === 'functionCall' || kind === 'functionResponse') {
        fail('UNSUPPORTED_CONTENT_TYPE', 400, `contents.parts.${kind}`);
      }
      if (kind === 'text') {
        textChunks.push(textValue(part.text, 'contents.parts.text'));
      } else if (kind === 'inlineData') {
        const normalizedInline = normalizeInlineDataPart(part.inlineData, imageCache, { role: 'user' });
        if (normalizedInline.kind !== 'image') {
          fail('UNSUPPORTED_MEDIA_FORMAT', 400, 'contents.parts.inlineData.mimeType');
        }
        if (orderedRefSpec.length >= effectiveRefLimit) {
          fail('IMAGE_COUNT_EXCEEDED', 413, 'contents.parts');
        }
        orderedRefSpec.push({ type: 'inline', inlineIndex: inlineDataUrls.length });
        inlineDataUrls.push(normalizedInline.dataUrl);
      } else if (kind === 'fileData') {
        const normalizedFile = normalizeFileDataPart(part.fileData, imageCache, { role: 'user', allowYouTube: true });
        if (normalizedFile.kind === 'youtube') {
          fail('UNSUPPORTED_PARAMETER', 400, 'contents.parts.fileData');
        }
        if (orderedRefSpec.length >= effectiveRefLimit) {
          fail('IMAGE_COUNT_EXCEEDED', 413, 'contents.parts');
        }
        hasRemoteImages = true;
        orderedRefSpec.push({ type: 'remote', url: parseRemoteImageUrl(normalizedFile.url).href });
      }
    }

    const prompt = textChunks.join('').trim();
    const baseImageRequest = normalizeImageGenerationRequest(
      {
        prompt,
        model,
        ...(imageConfig?.aspectRatio ? { aspect_ratio: imageConfig.aspectRatio } : {}),
        ...(inlineDataUrls.length ? { images: inlineDataUrls } : {}),
      },
      {
        maxReferenceImages: effectiveRefLimit,
        maxPromptBytes,
      },
    );

    let imageRequest = baseImageRequest;
    if (hasRemoteImages) {
      const mergedImages = orderedRefSpec.map((entry) =>
        entry.type === 'inline'
          ? baseImageRequest.images[entry.inlineIndex]
          : { kind: 'image', url: entry.url },
      );
      const effectivePrompt = buildImageGenerationPrompt(baseImageRequest.prompt, {
        aspectRatio: baseImageRequest.aspectRatio,
        hasReferenceImages: mergedImages.length > 0,
      });
      if (Buffer.byteLength(effectivePrompt, 'utf8') > PROMPT_MAX_BYTES) {
        fail('PROMPT_TOO_LARGE', 413);
      }
      imageRequest = {
        ...baseImageRequest,
        effectivePrompt,
        images: mergedImages,
      };
    }

    return {
      kind: 'image',
      model,
      imageRequest,
      includeText,
      hasRemoteImages,
      promptChars: imageRequest.effectivePrompt.length,
      imageCount: imageRequest.images.length,
      ignoredParameters,
      ignoredTokenParameters,
    };
  }

  // -------------------------------------------------------------------------
  // Chat / Multimodal / Tools / Structured / Search / YouTube Branch
  // -------------------------------------------------------------------------
  if (!CHAT_MODEL_SET.has(model)) {
    fail('MODEL_NOT_FOUND', 404, 'model');
  }

  const { googleSearch, activeTools, toolChoice } = normalizeToolsAndConfig(
    root.tools,
    root.toolConfig,
    ignoredParameters,
  );
  const policy = compileToolPolicy(activeTools, toolChoice);

  const messages = [];
  const systemText = normalizeSystemInstruction(root.systemInstruction, ignoredParameters);
  if (systemText !== null) {
    messages.push({ role: 'system', content: systemText });
  }

  let nativeYoutube = false;
  let hasRemoteImages = false;
  let hasToolHistory = false;
  let synthCallCounter = 0;
  const seenCallIds = new Set();
  const pendingQueue = [];
  const pendingById = new Map();
  let pendingToolMediaParts = [];

  const nextSynthCallId = () => {
    let candidate;
    do {
      candidate = `call_gemini_${++synthCallCounter}`;
    } while (seenCallIds.has(candidate));
    return candidate;
  };

  const flushToolMedia = () => {
    if (!pendingToolMediaParts.length) return;
    messages.push({
      role: 'user',
      content: [
        { type: 'text', text: '[Tool output attachments]' },
        ...pendingToolMediaParts,
      ],
    });
    pendingToolMediaParts = [];
  };

  for (const rawContent of root.contents) {
    const item = normalizeKeys(rawContent, ['role', 'parts'], 'contents');
    const role = item.role === undefined || item.role === null ? 'user' : item.role;
    if (!['user', 'model', 'function', 'tool'].includes(role)) {
      fail('UNSUPPORTED_ROLE', 400, 'contents.role');
    }
    if (!Array.isArray(item.parts) || !item.parts.length || item.parts.length > 1024) {
      fail('INVALID_MESSAGE_CONTENT', 400, 'contents.parts');
    }

    if (role === 'model') {
      if (pendingQueue.length > 0) fail('PENDING_TOOL_CALLS', 400);
      flushToolMedia();
      const textChunks = [];
      const toolCalls = [];

      for (const rawPart of item.parts) {
        const part = normalizeGeminiPart(rawPart, 'contents.parts', ignoredParameters);
        const payloads = ['text', 'inlineData', 'fileData', 'functionCall', 'functionResponse'].filter(
          (k) => part[k] !== undefined && part[k] !== null,
        );
        if (part.thought === true) {
          if (payloads.some((k) => k !== 'text')) {
            fail('UNSUPPORTED_PARAMETER', 400, 'contents.parts.thought');
          }
          if (part.text !== undefined) strippedText(part.text, 'contents.parts.text');
          continue;
        }
        if (payloads.length === 0) {
          if (part.thoughtSignature !== undefined && part.thoughtSignature !== null) continue;
          fail('INVALID_MESSAGE_CONTENT', 400, 'contents.parts');
        }
        if (payloads.length > 1) fail('INVALID_MESSAGE_CONTENT', 400, 'contents.parts');
        const kind = payloads[0];

        if (kind === 'text') {
          textChunks.push(textValue(part.text, 'contents.parts.text'));
        } else if (kind === 'functionCall') {
          hasToolHistory = true;
          const fc = normalizeKeys(part.functionCall, ['id', 'name', 'args', 'willContinue'], 'contents.parts.functionCall');
          if (fc.willContinue !== undefined && fc.willContinue !== null) {
            pushIgnoredParam(ignoredParameters, 'willContinue');
          }
          if (typeof fc.name !== 'string' || !TOOL_NAME_RE.test(fc.name)) {
            fail('INVALID_TOOL_CALL', 400, 'contents.parts.functionCall.name');
          }
          let callId;
          if (fc.id !== undefined && fc.id !== null) {
            if (typeof fc.id !== 'string' || !CALL_ID_RE.test(fc.id)) {
              fail('INVALID_TOOL_CALL_ID', 400, 'contents.parts.functionCall.id');
            }
            if (seenCallIds.has(fc.id)) {
              fail('INVALID_TOOL_CALL', 400, 'contents.parts.functionCall.id');
            }
            callId = fc.id;
          } else {
            callId = nextSynthCallId();
          }
          const args = fc.args === undefined || fc.args === null ? {} : fc.args;
          validateToolCall(fc.name, args, policy, { status: 400, historical: true });
          const serializedArgs = canonicalJsonStringify(args);
          seenCallIds.add(callId);
          const entry = { id: callId, name: fc.name };
          pendingQueue.push(entry);
          pendingById.set(callId, entry);
          if (toolCalls.length >= 32) fail('INVALID_TOOL_CALL', 400, 'contents.parts.functionCall');
          toolCalls.push({
            id: callId,
            type: 'function',
            function: { name: fc.name, arguments: serializedArgs },
          });
        } else if (kind === 'functionResponse') {
          fail('INVALID_TOOL_RESULT', 400, 'contents.parts.functionResponse');
        } else if (kind === 'inlineData') {
          normalizeInlineDataPart(part.inlineData, imageCache, { role: 'model' });
        } else if (kind === 'fileData') {
          normalizeFileDataPart(part.fileData, imageCache, { role: 'model' });
        }
      }

      const joinedText = textChunks.join('');
      const assistantMessage = {
        role: 'assistant',
        content: toolCalls.length && !joinedText.length ? null : joinedText,
        ...(toolCalls.length ? { tool_calls: toolCalls } : {}),
      };
      messages.push(assistantMessage);
      continue;
    }

    // role is 'user', 'function', or 'tool'
    const isToolOnlyRole = role === 'function' || role === 'tool';
    const userParts = [];

    for (const rawPart of item.parts) {
      const part = normalizeGeminiPart(rawPart, 'contents.parts', ignoredParameters);
      if (part.thought === true) {
        fail('UNSUPPORTED_PARAMETER', 400, 'contents.parts.thought');
      }
      const payloads = ['text', 'inlineData', 'fileData', 'functionCall', 'functionResponse'].filter(
        (k) => part[k] !== undefined && part[k] !== null,
      );
      if (payloads.length !== 1) fail('INVALID_MESSAGE_CONTENT', 400, 'contents.parts');
      const kind = payloads[0];

      if (kind === 'functionCall') {
        fail('INVALID_TOOL_CALL', 400, 'contents.parts.functionCall');
      }

      if (kind === 'functionResponse') {
        hasToolHistory = true;
        if (userParts.length > 0) {
          // Do not interleave user text before functionResponse when tool calls are pending.
          fail('INVALID_TOOL_RESULT', 400, 'contents.parts.functionResponse');
        }
        const fr = normalizeKeys(
          part.functionResponse,
          ['id', 'name', 'response', 'parts', 'willContinue', 'scheduling'],
          'contents.parts.functionResponse',
        );
        if (fr.willContinue !== undefined && fr.willContinue !== null) {
          fail('UNSUPPORTED_PARAMETER', 400, 'contents.parts.functionResponse.willContinue');
        }
        if (fr.scheduling !== undefined && fr.scheduling !== null) {
          fail('UNSUPPORTED_PARAMETER', 400, 'contents.parts.functionResponse.scheduling');
        }
        if (typeof fr.name !== 'string' || !TOOL_NAME_RE.test(fr.name)) {
          fail('INVALID_TOOL_RESULT', 400, 'contents.parts.functionResponse.name');
        }
        if (!plainObject(fr.response)) {
          fail('INVALID_TOOL_RESULT', 400, 'contents.parts.functionResponse.response');
        }
        let serializedResponse;
        try {
          serializedResponse = canonicalJsonStringify(fr.response);
        } catch {
          fail('INVALID_TOOL_RESULT', 400, 'contents.parts.functionResponse.response');
        }
        textValue(serializedResponse, 'contents.parts.functionResponse.response');

        let matchedEntry = null;
        if (fr.id !== undefined && fr.id !== null) {
          if (typeof fr.id !== 'string' || !CALL_ID_RE.test(fr.id)) {
            fail('INVALID_TOOL_CALL_ID', 400, 'contents.parts.functionResponse.id');
          }
          const found = pendingById.get(fr.id);
          if (!found || found.name !== fr.name) {
            fail('INVALID_TOOL_RESULT', 400, 'contents.parts.functionResponse.id');
          }
          matchedEntry = found;
          pendingById.delete(found.id);
          const idx = pendingQueue.indexOf(found);
          if (idx >= 0) pendingQueue.splice(idx, 1);
        } else {
          const idx = pendingQueue.findIndex((entry) => entry.name === fr.name);
          if (idx < 0) {
            fail('INVALID_TOOL_RESULT', 400, 'contents.parts.functionResponse.name');
          }
          matchedEntry = pendingQueue[idx];
          pendingQueue.splice(idx, 1);
          pendingById.delete(matchedEntry.id);
        }

        messages.push({
          role: 'tool',
          tool_call_id: matchedEntry.id,
          content: serializedResponse,
        });

        if (fr.parts !== undefined && fr.parts !== null) {
          if (!Array.isArray(fr.parts) || fr.parts.length > 1024) {
            fail('INVALID_TOOL_RESULT', 400, 'contents.parts.functionResponse.parts');
          }
          for (const rawSubPart of fr.parts) {
            const sub = normalizeKeys(
              rawSubPart,
              ['inlineData', 'fileData', ...FUNCTION_RESPONSE_PART_IGNORED_METADATA_KEYS],
              'contents.parts.functionResponse.parts',
              { unknownCode: 'UNSUPPORTED_CONTENT_TYPE' },
            );
            for (const metaKey of FUNCTION_RESPONSE_PART_IGNORED_METADATA_KEYS) {
              if (sub[metaKey] !== undefined && sub[metaKey] !== null) {
                pushIgnoredParam(ignoredParameters, metaKey);
              }
            }
            const subKinds = ['inlineData', 'fileData'].filter((k) => sub[k] !== undefined && sub[k] !== null);
            if (subKinds.length !== 1) {
              fail('INVALID_TOOL_RESULT', 400, 'contents.parts.functionResponse.parts');
            }
            if (subKinds[0] === 'inlineData') {
              const norm = normalizeInlineDataPart(sub.inlineData, imageCache, {
                role: 'user',
                paramPrefix: 'contents.parts.functionResponse.parts.inlineData',
              });
              pendingToolMediaParts.push(norm.part);
            } else {
              const norm = normalizeFileDataPart(sub.fileData, imageCache, {
                role: 'user',
                allowYouTube: false,
                paramPrefix: 'contents.parts.functionResponse.parts.fileData',
              });
              hasRemoteImages = true;
              pendingToolMediaParts.push(norm.part);
            }
          }
        }
        continue;
      }

      // Non-functionResponse part (text / inlineData / fileData)
      if (isToolOnlyRole) {
        fail('INVALID_TOOL_RESULT', 400, 'contents.parts');
      }
      if (pendingQueue.length > 0) {
        fail('PENDING_TOOL_CALLS', 400);
      }
      flushToolMedia();

      if (kind === 'text') {
        userParts.push({ type: 'text', text: textValue(part.text, 'contents.parts.text') });
      } else if (kind === 'inlineData') {
        const norm = normalizeInlineDataPart(part.inlineData, imageCache, { role: 'user' });
        userParts.push(norm.part);
      } else if (kind === 'fileData') {
        const norm = normalizeFileDataPart(part.fileData, imageCache, { role: 'user', allowYouTube: true });
        if (norm.kind === 'youtube') {
          nativeYoutube = true;
          userParts.push({ type: 'text', text: `\n${norm.url}\n` });
        } else {
          hasRemoteImages = true;
          userParts.push(norm.part);
        }
      }
    }

    if (userParts.length > 0) {
      const hasAttachment = userParts.some((p) => p.type !== 'text');
      messages.push({
        role: 'user',
        content: hasAttachment ? userParts : userParts.map((p) => p.text).join(''),
      });
    }
  }

  if (pendingQueue.length > 0) {
    fail('PENDING_TOOL_CALLS', 400);
  }
  flushToolMedia();

  if (messages.length > MAX_MESSAGES) {
    fail('REQUEST_TOO_LARGE', 413, 'contents');
  }

  // Native Search & Native YouTube compatibility guards.
  if (nativeYoutube && nativeYoutubeEnabled === false) {
    fail('NATIVE_YOUTUBE_DISABLED', 403);
  }
  if (googleSearch && nativeYoutube) {
    fail('NATIVE_TOOL_CONFLICT', 400);
  }
  if (googleSearch || nativeYoutube) {
    const prefix = nativeYoutube ? 'NATIVE_YOUTUBE' : 'NATIVE_SEARCH';
    const modeAllowed = nativeYoutube
      ? isNativeYoutubeModeAllowed(model, thinkingLevel)
      : isNativeSearchModeAllowed(model, thinkingLevel);
    if (!modeAllowed) fail(`UNSUPPORTED_${prefix}_MODE`, 400);
    if (responseFormat) fail(`${prefix}_RESPONSE_FORMAT_CONFLICT`, 400);
    if (activeTools.length > 0 || (root.toolConfig !== undefined && root.toolConfig !== null)) {
      fail(`${prefix}_TOOL_CONFLICT`, 400);
    }
    if (hasToolHistory) fail(`${prefix}_TOOL_HISTORY_UNSUPPORTED`, 400);
  }

  const serializedTools = getCompiledSerializedTools(policy);
  const clonedTools = activeTools.length ? JSON.parse(serializedTools ?? JSON.stringify(activeTools)) : [];

  const canonical = {
    model,
    thinking_level: thinkingLevel,
    stream: false,
    ...(googleSearch ? { native_search: true, allow_unobserved_native_search: true } : {}),
    ...(nativeYoutube ? { native_youtube: true } : {}),
    ...(responseFormat ? { response_format: responseFormat } : {}),
    ...(ignoredTokenParameters.length ? { ignored_token_parameters: [...ignoredTokenParameters] } : {}),
    messages,
    tools: clonedTools,
    tool_choice: plainObject(toolChoice)
      ? { type: 'function', function: { name: policy.forced } }
      : toolChoice,
  };

  // Build and budget the canonical wire prompt BEFORE any account reservation.
  const built = buildCanonicalPrompt(canonical, undefined, imageCache, policy, imageLimit);
  canonical[CANONICAL_PROMPT_CHARS] = built.messages.reduce(
    (sum, m) => sum + (typeof m?.content === 'string' ? m.content.length : 0),
    0,
  );
  canonical[CANONICAL_IMAGE_COUNT] = built.images.filter((item) => !item.kind || item.kind === 'image').length;
  Object.defineProperty(canonical, CANONICAL_BUILT, {
    value: Object.freeze({
      messages: built.messages,
      images: built.images,
      toolCount: built.toolCount,
      allowAutoModel: false,
      policy,
    }),
    enumerable: false,
  });

  return {
    kind: 'chat',
    canonical,
    model,
    hasRemoteImages,
    ignoredParameters,
    ignoredTokenParameters,
  };
}

// ---------------------------------------------------------------------------
// 6. CountTokens Request Normalization & Heuristic Estimation
// ---------------------------------------------------------------------------

export function normalizeGeminiCountTokensRequest(body, { modelParam, maxImages = MAX_IMAGES } = {}) {
  if (!plainObject(body)) fail('INVALID_REQUEST', 400);

  const urlModel = modelParam !== undefined && modelParam !== null ? resolveGeminiModelId(modelParam) : null;
  if (urlModel && IMAGE_ONLY_MODEL_SET.has(urlModel)) {
    fail(
      'UNSUPPORTED_MODEL',
      400,
      'model',
      `Model "${urlModel}" does not support countTokens.`,
    );
  }

  const top = normalizeKeys(
    body,
    [
      'generateContentRequest',
      'model',
      'contents',
      'systemInstruction',
      'tools',
      'toolConfig',
      'generationConfig',
      'safetySettings',
      'cachedContent',
    ],
    '',
    { allowExtra: true },
  );

  const hasWrapped = top.generateContentRequest !== undefined && top.generateContentRequest !== null;
  const directKeys = [
    'model',
    'contents',
    'systemInstruction',
    'tools',
    'toolConfig',
    'generationConfig',
    'safetySettings',
    'cachedContent',
  ].filter((k) => top[k] !== undefined && top[k] !== null);

  if (hasWrapped && directKeys.length > 0) {
    fail('INVALID_REQUEST', 400, 'generateContentRequest');
  }

  let innerBody;
  if (hasWrapped) {
    if (!plainObject(top.generateContentRequest)) {
      fail('INVALID_REQUEST', 400, 'generateContentRequest');
    }
    const wrapped = top.generateContentRequest;
    const wrappedModelRaw = wrapped.model;
    if (wrappedModelRaw !== undefined && wrappedModelRaw !== null) {
      const wrappedModel = resolveGeminiModelId(wrappedModelRaw);
      if (urlModel && wrappedModel !== urlModel) {
        fail('INVALID_REQUEST', 400, 'generateContentRequest.model');
      }
      if (IMAGE_ONLY_MODEL_SET.has(wrappedModel)) {
        fail('UNSUPPORTED_MODEL', 400, 'generateContentRequest.model');
      }
    }
    innerBody = wrapped;
  } else {
    innerBody = body;
  }

  const normalized = normalizeGeminiGenerateRequest(innerBody, {
    modelParam: urlModel ?? undefined,
    maxImages,
  });

  if (IMAGE_ONLY_MODEL_SET.has(normalized.model)) {
    fail('UNSUPPORTED_MODEL', 400, 'model');
  }

  const promptChars =
    normalized.kind === 'chat'
      ? (normalized.canonical[CANONICAL_PROMPT_CHARS] ?? 0)
      : (normalized.promptChars ?? 0);
  const imageCount =
    normalized.kind === 'chat'
      ? (normalized.canonical[CANONICAL_IMAGE_COUNT] ?? 0)
      : (normalized.imageCount ?? 0);

  const usage = estimateUsage({ promptChars, imageCount, outputBytes: 0 });
  return toGeminiCountTokensResponse(usage, { imageCount });
}
