import crypto from "node:crypto";
import { MAX_CONTINUATION_BYTES, MAX_CONVERSATION_ID_LENGTH } from "./native-response-limits.mjs";
import { normalizeRobinWireEscapeMask } from "./output-recovery.mjs";
import { parseBoundedJson, compileToolPolicy, isCompiledToolPolicy, getCompiledSerializedTools, formatCallerToolResult, buildToolInstruction } from "../tool-protocol.mjs";
import { NATIVE_MODELS, PROMPT_MAX_BYTES, CANONICAL_BUILT, canonicalModel, buildToolTailReminder } from "../openai-contract.mjs";
import { RESPONSE_TOOL_IDENTITIES } from "../responses-tool-namespaces.mjs";
import { collectImageInputs } from "../image-input.mjs";
import { NATIVE_ATTACHMENT_EXTENSIONS, attachmentKindForMime } from "../../native-wire/robin-current.mjs";

export const DEFAULT_MAX_CONTINUATION_ENTRIES = 128;
export const DEFAULT_MAX_CONTINUATION_PER_OWNER = 32;
export const DEFAULT_CONTINUATION_IDLE_TTL_MS = 4 * 60 * 60 * 1000;
export const DEFAULT_CONTINUATION_MAX_AGE_MS = 12 * 60 * 60 * 1000;
export const DEFAULT_MAX_TURNS_PER_CONVERSATION = 512;
export { MAX_CONTINUATION_BYTES, MAX_CONVERSATION_ID_LENGTH };

function canonicalJsonValue(value) {
  if (Array.isArray(value)) return "[" + value.map(canonicalJsonValue).join(",") + "]";
  if (value && typeof value === "object") {
    const keys = Object.keys(value).sort();
    return "{" + keys.map((k) => JSON.stringify(k) + ":" + canonicalJsonValue(value[k])).join(",") + "}";
  }
  return JSON.stringify(value);
}

const GATEWAY_STRICT_TOOL_CALL_ID_RE = /^call([0-9a-f]{24})$/;

function normalizeToolCallIdForPrefixKey(id) {
  if (typeof id !== "string") return "";
  // Canonicalize OpenClaw `toolCallIdMode: "strict"` (`call<24hex>`) back to
  // the gateway's exact emitted `call_<24hex>` form; keep all other caller IDs verbatim.
  return GATEWAY_STRICT_TOOL_CALL_ID_RE.test(id) ? `call_${id.slice(4)}` : id;
}

const ATTACHMENT_PART_TYPES = new Set(["image_url", "input_audio", "video_url", "file"]);

function normalizeMessageForPrefixKey(message, attachmentState = null, toolCallIdState = null) {
  const role = message.role;
  if (Array.isArray(message.content)) {
    const parts = [];
    let hasAttachment = false;
    for (const part of message.content) {
      if (!part || typeof part !== "object") return null;
      if (part.type === "text") {
        if (typeof part.text !== "string") return null;
        parts.push({ type: "text", text: part.text });
        continue;
      }
      if (!ATTACHMENT_PART_TYPES.has(part.type)) return null;
      if (role !== "user" || !attachmentState) return null;
      const item = attachmentState.items[attachmentState.cursor++];
      if (!item || !Buffer.isBuffer(item.data)) return null;
      hasAttachment = true;
      const kind = item.kind ?? attachmentKindForMime(item.mimeType) ?? "image";
      const sha256 = crypto.createHash("sha256").update(item.data).digest("hex");
      parts.push({
        type: part.type,
        kind,
        mimeType: typeof item.mimeType === "string" ? item.mimeType : "",
        ...(part.type === "file" && typeof part.file?.filename === "string" ? { filename: part.file.filename } : {}),
        bytes: item.data.length,
        sha256,
      });
    }
    if (!hasAttachment) {
      return { role, content: parts.map((p) => p.text).join("") };
    }
    return { role, parts };
  }
  const content = typeof message.content === "string" ? message.content : "";
  if (role === "tool") {
    const normId = normalizeToolCallIdForPrefixKey(message.tool_call_id);
    const canonicalId = toolCallIdState
      ? (toolCallIdState.byNormId.get(normId) ?? `raw:${normId}`)
      : normId;
    return { role, tool_call_id: canonicalId, content };
  }
  if (role === "assistant") {
    const calls = (message.tool_calls ?? []).map((call) => {
      const normId = normalizeToolCallIdForPrefixKey(call.id);
      let canonicalId = normId;
      if (toolCallIdState) {
        canonicalId = `pos:${toolCallIdState.nextIndex++}`;
        if (normId) toolCallIdState.byNormId.set(normId, canonicalId);
      }
      return {
        id: canonicalId,
        name: call.function.name,
        arguments: canonicalJsonValue(parseBoundedJson(call.function.arguments)),
      };
    });
    // Upstream replies (especially attachment/tool turns) often include leading/trailing
    // blank newlines that clients trim on replay; trim surrounding whitespace consistently.
    const normalizedContent = content.trim();
    return calls.length ? { role, content: normalizedContent, tool_calls: calls } : { role, content: normalizedContent };
  }
  return { role, content };
}

function hashContinuationPrefix(policyHash, normalizedMessages) {
  const h = crypto.createHash("sha256");
  h.update("v1\0");
  h.update(policyHash);
  for (const msg of normalizedMessages) {
    h.update("\0");
    h.update(JSON.stringify(msg));
  }
  return h.digest("hex");
}

/**
 * Shared single-source-of-truth planner for opt-in stateless-client Robin
 * continuation prefix caching (`temporaryChat: true`, Gateway Only).
 */
export function buildContinuationPlan(body, { compiledPolicy, allowNoStore = false } = {}) {
  const ineligible = {
    eligible: false,
    canHit: false,
    canSeed: false,
    lastAssistantIdx: -1,
    prefixHash: null,
    deltaMessages: null,
    deltaImages: null,
    deltaPrompt: null,
    fullPromptChars: 0,
    deltaPromptChars: 0,
    prefixImageCount: 0,
    prefixAttachmentBytes: 0,
    computeNextPrefixHash: () => null,
  };
  if (!body || typeof body !== "object") return ineligible;
  if ((!allowNoStore && body.store === false) || body.native_search || body.native_youtube || body.response_format) return ineligible;
  const resolvedModel = canonicalModel(body.model);
  if (resolvedModel === "gemini-auto" || !NATIVE_MODELS.includes(resolvedModel)) return ineligible;
  if (!Array.isArray(body.messages) || body.messages.length === 0) return ineligible;
  const seenNormalizedCallIds = new Map();
  let hasAnyArrayContent = false;
  for (const msg of body.messages) {
    if (Array.isArray(msg?.content)) {
      hasAnyArrayContent = true;
      for (const part of msg.content) {
        if (!part || typeof part !== "object") return ineligible;
        if (part.type === "text") continue;
        if (!ATTACHMENT_PART_TYPES.has(part.type)) return ineligible;
      }
    }
    if (msg?.role === "assistant" && Array.isArray(msg.tool_calls)) {
      for (const call of msg.tool_calls) {
        const rawId = call?.id;
        if (typeof rawId !== "string") continue;
        const normId = normalizeToolCallIdForPrefixKey(rawId);
        if (seenNormalizedCallIds.has(normId)) return ineligible;
        seenNormalizedCallIds.set(normId, rawId);
      }
    }
  }
  const built = body[CANONICAL_BUILT] ?? null;
  let resolvedAttachments = [];
  if (built && Array.isArray(built.images)) {
    resolvedAttachments = built.images;
  } else if (hasAnyArrayContent) {
    try {
      resolvedAttachments = collectImageInputs(body.messages).images;
    } catch {
      return ineligible;
    }
  }
  // Fail closed on remote HTTP(S) image URLs (content can mutate between turns).
  if (resolvedAttachments.some((item) => !item || !Buffer.isBuffer(item.data))) {
    return ineligible;
  }

  let lastAssistantIdx = -1;
  for (let i = body.messages.length - 1; i >= 0; i--) {
    if (body.messages[i]?.role === "assistant") {
      lastAssistantIdx = i;
      break;
    }
  }
  if (lastAssistantIdx === body.messages.length - 1) return ineligible;

  const policy = isCompiledToolPolicy(compiledPolicy)
    ? compiledPolicy
    : compileToolPolicy(body.tools ?? [], body.tool_choice ?? "auto");
  const serializedTools = getCompiledSerializedTools(policy) ?? "[]";
  const canonicalTools = serializedTools === "[]" ? "[]" : canonicalJsonValue(JSON.parse(serializedTools));
  const identities = body[RESPONSE_TOOL_IDENTITIES];
  const policyHash = crypto.createHash("sha256").update(JSON.stringify({
    model: resolvedModel,
    thinkingLevel: body.thinking_level ?? null,
    parallelToolCalls: body.parallel_tool_calls ?? true,
    tools: canonicalTools,
    toolChoice: policy.choice,
    namespaces: identities?.size ? [...identities.entries()] : null,
  })).digest("hex");

  const attachmentState = { items: resolvedAttachments, cursor: 0 };
  const toolCallIdState = { nextIndex: 0, byNormId: new Map() };
  const normalizedAll = [];
  let prefixAttachmentCount = 0;
  for (let i = 0; i < body.messages.length; i++) {
    const normalized = normalizeMessageForPrefixKey(body.messages[i], attachmentState, toolCallIdState);
    if (!normalized) return ineligible;
    normalizedAll.push(normalized);
    if (i === lastAssistantIdx) {
      prefixAttachmentCount = attachmentState.cursor;
    }
  }
  if (attachmentState.cursor !== resolvedAttachments.length) return ineligible;
  const fullPromptChars = built?.messages?.[0]?.content?.length ?? 0;

  let canHit = false;
  let prefixHash = null;
  let deltaPrompt = null;
  let deltaMessages = null;
  let deltaImages = null;
  let prefixImageCount = 0;
  let prefixAttachmentBytes = 0;

  if (lastAssistantIdx >= 0) {
    const rawDelta = body.messages.slice(lastAssistantIdx + 1);
    const deltaRolesSafe = rawDelta.length > 0 && rawDelta.every((m) => m.role === "user" || m.role === "tool");
    if (deltaRolesSafe) {
      const prevAssistant = body.messages[lastAssistantIdx];
      const callIndexById = new Map();
      (prevAssistant?.tool_calls ?? []).forEach((call, index) => {
        if (call?.id) callIndexById.set(call.id, { index, name: call.function?.name ?? "" });
      });
      const prefixAttachments = resolvedAttachments.slice(0, prefixAttachmentCount);
      const nextDeltaImages = resolvedAttachments.slice(prefixAttachmentCount);
      const renderedParts = [];
      let hasToolResults = false;
      let deltaAttIdx = 0;
      for (const msg of rawDelta) {
        if (msg.role === "user") {
          let renderedUser;
          if (Array.isArray(msg.content)) {
            renderedUser = msg.content.map((part) => {
              if (part.type === "text") return part.text;
              const item = nextDeltaImages[deltaAttIdx++];
              const kind = item.kind ?? attachmentKindForMime(item.mimeType) ?? "image";
              const extension = (typeof item.mimeType === "string" && Object.hasOwn(NATIVE_ATTACHMENT_EXTENSIONS, item.mimeType))
                ? NATIVE_ATTACHMENT_EXTENSIONS[item.mimeType]
                : kind;
              // Match imageAttachments(deltaImages) 1-based naming within this wire turn.
              return `\n[Attached user ${kind} ${deltaAttIdx}: ${kind}-${deltaAttIdx}.${extension}]\n`;
            }).join("");
          } else {
            renderedUser = typeof msg.content === "string" ? msg.content : "";
          }
          renderedParts.push("[User]\n" + renderedUser);
        } else {
          hasToolResults = true;
          const content = typeof msg.content === "string" ? msg.content : "";
          const linked = callIndexById.get(msg.tool_call_id);
          renderedParts.push(formatCallerToolResult({
            toolCallId: msg.tool_call_id,
            content,
            ...(linked ? { callIndex: linked.index, name: linked.name } : {}),
          }));
        }
      }
      if (deltaAttIdx === nextDeltaImages.length) {
        const tail = policy.enabled
          ? buildToolTailReminder(policy, false)
          : (hasToolResults ? "\n\n" + buildToolInstruction([], "none") : "");
        deltaPrompt = renderedParts.join("\n\n") + tail;
        if (Buffer.byteLength(deltaPrompt, "utf8") <= PROMPT_MAX_BYTES) {
          canHit = true;
          prefixHash = hashContinuationPrefix(policyHash, normalizedAll.slice(0, lastAssistantIdx + 1));
          deltaMessages = [{ role: "user", content: deltaPrompt }];
          deltaImages = nextDeltaImages;
          prefixImageCount = prefixAttachments.filter((item) => !item.kind || item.kind === "image").length;
          prefixAttachmentBytes = prefixAttachments.reduce((sum, item) => sum + (item.data?.length ?? 0), 0);
        } else {
          deltaPrompt = null;
        }
      }
    }
  }

  return {
    eligible: true,
    canHit,
    canSeed: true,
    lastAssistantIdx,
    prefixHash,
    deltaMessages,
    deltaImages,
    deltaPrompt,
    fullPromptChars,
    deltaPromptChars: deltaPrompt ? deltaPrompt.length : 0,
    prefixImageCount,
    prefixAttachmentBytes,
    computeNextPrefixHash(assistantMessage) {
      if (!assistantMessage || assistantMessage.role !== "assistant") return null;
      const nextCallState = {
        nextIndex: toolCallIdState.nextIndex,
        byNormId: new Map(toolCallIdState.byNormId),
      };
      return hashContinuationPrefix(policyHash, [
        ...normalizedAll,
        normalizeMessageForPrefixKey(assistantMessage, null, nextCallState),
      ]);
    },
  };
}

function validHandle(convId, contBytes) {
  return (
    typeof convId === "string" &&
    convId.length > 0 &&
    convId.length <= MAX_CONVERSATION_ID_LENGTH &&
    Buffer.isBuffer(contBytes) &&
    contBytes.length > 0 &&
    contBytes.length <= MAX_CONTINUATION_BYTES
  );
}

/**
 * RAM-only, bounded LRU single-writer leased conversation cursor store for
 * stateless-client Robin continuation prefix caching (`temporaryChat: true`).
 *
 * Security & correctness invariants:
 * - Keys are process-local HMAC-SHA256 digests over (owner, partition, prefixHash).
 * - Strictly 1 head per `conversationId` (no branching/fork reuse of a single cursor).
 * - Synchronous `available -> leased` lock; concurrent forks miss immediately with zero wait.
 * - Late commits after disable, owner revoke, account removal, or generation change are ignored.
 * - Never persists to disk and never exposes hashes, conversationIds, tokens, or prompts in stats.
 */
export class ContinuationCache {
  #secret = crypto.randomBytes(32);
  #byKey = new Map();
  #byConvId = new Map();
  #ownerCounts = new Map();
  #epoch = 0;
  #ownerEpochs = new Map();
  #accountEpochs = new Map();
  #hits = 0;
  #misses = 0;
  #seeds = 0;
  #fallbacks = 0;
  #bypasses = 0;
  #evictions = 0;
  #savedWireBytes = 0;

  constructor({
    maxEntries = DEFAULT_MAX_CONTINUATION_ENTRIES,
    maxEntriesPerOwner = DEFAULT_MAX_CONTINUATION_PER_OWNER,
    idleTtlMs = DEFAULT_CONTINUATION_IDLE_TTL_MS,
    maxAgeMs = DEFAULT_CONTINUATION_MAX_AGE_MS,
    maxTurnsPerConversation = DEFAULT_MAX_TURNS_PER_CONVERSATION,
    now = Date.now,
  } = {}) {
    this.maxEntries = maxEntries;
    this.maxEntriesPerOwner = maxEntriesPerOwner;
    this.idleTtlMs = idleTtlMs;
    this.maxAgeMs = maxAgeMs;
    this.maxTurnsPerConversation = maxTurnsPerConversation;
    this.now = now;
  }

  get epoch() {
    return this.#epoch;
  }

  captureGuard(owner, accountId = null) {
    return {
      epoch: this.#epoch,
      ownerEpoch: owner ? (this.#ownerEpochs.get(owner) ?? 0) : 0,
      accountEpoch: accountId ? (this.#accountEpochs.get(accountId) ?? 0) : null,
    };
  }

  #guardValid(guard, owner, accountId) {
    if (!guard || guard.epoch !== this.#epoch) return false;
    if (owner && guard.ownerEpoch !== (this.#ownerEpochs.get(owner) ?? 0)) return false;
    if (accountId && guard.accountEpoch !== null && guard.accountEpoch !== (this.#accountEpochs.get(accountId) ?? 0)) return false;
    return true;
  }

  #hmac(owner, partition, prefixHash) {
    return crypto
      .createHmac("sha256", this.#secret)
      .update(String(owner))
      .update("\0")
      .update(String(partition ?? ""))
      .update("\0")
      .update(String(prefixHash))
      .digest("hex");
  }

  #isExpired(entry, now = this.now()) {
    return (
      now - entry.lastUsedAt > this.idleTtlMs ||
      now - entry.createdAt > this.maxAgeMs ||
      entry.turns >= this.maxTurnsPerConversation
    );
  }

  #deleteEntry(entry, countEviction = false) {
    const existed = this.#byKey.get(entry.key) === entry;
    if (existed) this.#byKey.delete(entry.key);
    if (this.#byConvId.get(entry.convId) === entry) this.#byConvId.delete(entry.convId);
    if (existed) {
      const nextCount = (this.#ownerCounts.get(entry.owner) ?? 1) - 1;
      if (nextCount <= 0) this.#ownerCounts.delete(entry.owner);
      else this.#ownerCounts.set(entry.owner, nextCount);
      if (countEviction) this.#evictions++;
    }
    entry.alive = false;
  }

  #purgeExpired(now = this.now()) {
    for (const entry of [...this.#byKey.values()]) {
      if (!entry.leased && this.#isExpired(entry, now)) {
        this.#deleteEntry(entry, true);
      }
    }
  }

  #evictOldest(owner = null) {
    for (const entry of this.#byKey.values()) {
      if (entry.leased) continue;
      if (owner !== null && entry.owner !== owner) continue;
      this.#deleteEntry(entry, true);
      return true;
    }
    return false;
  }

  /**
   * Read-only affinity hint for admission/pool selection before acquiring a lease.
   * Returns null if no unleased, unexpired entry exists for this key.
   */
  peekAccountId(owner, partition, prefixHash) {
    if (!owner || !prefixHash) return null;
    const key = this.#hmac(owner, partition, prefixHash);
    const entry = this.#byKey.get(key);
    if (!entry || entry.leased || this.#isExpired(entry)) return null;
    return entry.accountId;
  }

  /**
   * Synchronously acquire an exclusive lease for an existing conversation head.
   * Returns a lease object on hit, or null on miss (never blocks).
   */
  acquireLease({ owner, partition, prefixHash, availableAccountIds, onMiss = null }) {
    if (!owner || !prefixHash) {
      this.#misses++;
      onMiss?.("invalid_input");
      return null;
    }
    const now = this.now();
    this.#purgeExpired(now);
    const key = this.#hmac(owner, partition, prefixHash);
    const entry = this.#byKey.get(key);
    if (!entry) {
      this.#misses++;
      onMiss?.("no_entry");
      return null;
    }
    if (entry.leased) {
      // Concurrent fork on the same prefix: miss immediately, zero lock wait.
      this.#misses++;
      onMiss?.("leased");
      return null;
    }
    if (this.#isExpired(entry, now)) {
      this.#deleteEntry(entry, true);
      this.#misses++;
      onMiss?.("expired");
      return null;
    }
    if (availableAccountIds && !availableAccountIds.has(entry.accountId)) {
      // Bound account is busy/disabled/excluded -> failover via Full Replay without blocking.
      this.#misses++;
      onMiss?.("account_unavailable");
      return null;
    }

    entry.leased = true;
    entry.generation++;
    const generation = entry.generation;
    const leaseGuard = this.captureGuard(owner, entry.accountId);
    this.#hits++;

    let finished = false;
    return {
      accountId: entry.accountId,
      convId: entry.convId,
      contBytes: Buffer.from(entry.contBytes),
      wireEscapeMask: entry.wireEscapeMask ?? 0,
      turns: entry.turns,
      epoch: leaseGuard.epoch,
      commit: ({ nextPrefixHash, nextContBytes, nextConvId, nextWireEscapeMask = undefined, savedWireBytes = 0 } = {}) => {
        if (finished) return false;
        finished = true;
        if (
          !entry.alive ||
          entry.generation !== generation ||
          !this.#guardValid(leaseGuard, owner, entry.accountId) ||
          !nextPrefixHash ||
          !validHandle(nextConvId, nextContBytes) ||
          nextConvId !== entry.convId
        ) {
          if (entry.alive && entry.generation === generation) {
            this.#deleteEntry(entry, false);
          }
          return false;
        }
        const commitNow = this.now();
        const nextTurns = entry.turns + 1;
        // Check expiry BEFORE removing old key from #byKey so #deleteEntry
        // accurately decrements #ownerCounts without leaking owner quota.
        if (commitNow - entry.createdAt > this.maxAgeMs || nextTurns >= this.maxTurnsPerConversation) {
          this.#deleteEntry(entry, true);
          if (Number.isFinite(savedWireBytes) && savedWireBytes > 0) {
            this.#savedWireBytes += Math.floor(savedWireBytes);
          }
          return false;
        }
        const nextKey = this.#hmac(owner, partition, nextPrefixHash);
        const collision = this.#byKey.get(nextKey);
        if (collision && collision !== entry) {
          this.#deleteEntry(collision, true);
        }
        this.#byKey.delete(entry.key);
        entry.key = nextKey;
        entry.contBytes = Buffer.from(nextContBytes);
        if (nextWireEscapeMask !== undefined) {
          entry.wireEscapeMask = normalizeRobinWireEscapeMask(nextWireEscapeMask);
        }
        entry.turns = nextTurns;
        entry.lastUsedAt = commitNow;
        entry.leased = false;
        this.#byKey.set(nextKey, entry);
        if (Number.isFinite(savedWireBytes) && savedWireBytes > 0) {
          this.#savedWireBytes += Math.floor(savedWireBytes);
        }
        return true;
      },
      invalidate: () => {
        if (finished) return;
        finished = true;
        if (entry.alive && entry.generation === generation) {
          this.#deleteEntry(entry, false);
        }
      },
      releaseWithoutCommit: () => {
        if (finished) return;
        finished = true;
        if (entry.alive && entry.generation === generation) {
          entry.leased = false;
        }
      },
    };
  }

  commitSeed({ owner, partition, accountId, nextPrefixHash, contBytes, convId, wireEscapeMask = 0, enabledEpoch = null, guard = null }) {
    if (guard) {
      if (!this.#guardValid(guard, owner, accountId)) return false;
    } else if (enabledEpoch !== this.#epoch) {
      return false;
    }
    if (!owner || !accountId || !nextPrefixHash || !validHandle(convId, contBytes)) return false;
    const now = this.now();
    this.#purgeExpired(now);

    const existingConv = this.#byConvId.get(convId);
    if (existingConv) {
      if (existingConv.leased) return false;
      this.#deleteEntry(existingConv, false);
    }

    const key = this.#hmac(owner, partition, nextPrefixHash);
    const existingKey = this.#byKey.get(key);
    if (existingKey) {
      if (existingKey.leased) return false;
      this.#deleteEntry(existingKey, false);
    }

    while ((this.#ownerCounts.get(owner) ?? 0) >= this.maxEntriesPerOwner) {
      if (!this.#evictOldest(owner)) return false;
    }
    while (this.#byKey.size >= this.maxEntries) {
      if (!this.#evictOldest(null)) return false;
    }

    const entry = {
      key,
      owner,
      partition: partition ?? "",
      accountId,
      convId,
      contBytes: Buffer.from(contBytes),
      wireEscapeMask: normalizeRobinWireEscapeMask(wireEscapeMask),
      createdAt: now,
      lastUsedAt: now,
      turns: 1,
      leased: false,
      generation: 0,
      alive: true,
    };
    this.#byKey.set(key, entry);
    this.#byConvId.set(convId, entry);
    this.#ownerCounts.set(owner, (this.#ownerCounts.get(owner) ?? 0) + 1);
    this.#seeds++;
    return true;
  }

  recordFallback() {
    this.#fallbacks++;
  }

  recordBypass() {
    this.#bypasses++;
  }

  recordSavedWireBytes(bytes) {
    if (Number.isFinite(bytes) && bytes > 0) this.#savedWireBytes += Math.floor(bytes);
  }

  evictByAccount(accountId) {
    if (!accountId) return 0;
    this.#accountEpochs.set(accountId, (this.#accountEpochs.get(accountId) ?? 0) + 1);
    let removed = 0;
    for (const entry of [...this.#byKey.values()]) {
      if (entry.accountId === accountId) {
        this.#deleteEntry(entry, true);
        removed++;
      }
    }
    return removed;
  }

  evictByOwner(owner) {
    if (!owner) return 0;
    this.#ownerEpochs.set(owner, (this.#ownerEpochs.get(owner) ?? 0) + 1);
    let removed = 0;
    for (const entry of [...this.#byKey.values()]) {
      if (entry.owner === owner) {
        this.#deleteEntry(entry, true);
        removed++;
      }
    }
    return removed;
  }

  reconfigure({
    maxEntries,
    maxEntriesPerOwner,
    idleTtlMs,
    maxAgeMs,
    maxTurnsPerConversation,
  } = {}) {
    if (Number.isSafeInteger(maxEntries) && maxEntries >= 1) {
      this.maxEntries = maxEntries;
    }
    if (Number.isSafeInteger(maxEntriesPerOwner) && maxEntriesPerOwner >= 1) {
      this.maxEntriesPerOwner = maxEntriesPerOwner;
    }
    if (Number.isSafeInteger(idleTtlMs) && idleTtlMs >= 1) {
      this.idleTtlMs = idleTtlMs;
    }
    if (Number.isSafeInteger(maxAgeMs) && maxAgeMs >= 1) {
      this.maxAgeMs = maxAgeMs;
    }
    if (Number.isSafeInteger(maxTurnsPerConversation) && maxTurnsPerConversation >= 1) {
      this.maxTurnsPerConversation = maxTurnsPerConversation;
    }
    this.#purgeExpired(this.now());
    for (const owner of [...this.#ownerCounts.keys()]) {
      while ((this.#ownerCounts.get(owner) ?? 0) > this.maxEntriesPerOwner) {
        if (!this.#evictOldest(owner)) break;
      }
    }
    while (this.#byKey.size > this.maxEntries) {
      if (!this.#evictOldest(null)) break;
    }
  }

  clear() {
    this.#epoch++;
    for (const entry of this.#byKey.values()) entry.alive = false;
    this.#byKey.clear();
    this.#byConvId.clear();
    this.#ownerCounts.clear();
  }

  snapshot({ enabled = false } = {}) {
    let leased = 0;
    for (const entry of this.#byKey.values()) {
      if (entry.leased) leased++;
    }
    return {
      enabled: Boolean(enabled),
      entries: this.#byKey.size,
      maxEntries: this.maxEntries,
      leased,
      hits: this.#hits,
      misses: this.#misses,
      seeds: this.#seeds,
      fallbacks: this.#fallbacks,
      bypasses: this.#bypasses,
      evictions: this.#evictions,
      savedWireBytes: this.#savedWireBytes,
    };
  }
}
