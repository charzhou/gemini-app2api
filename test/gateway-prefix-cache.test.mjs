import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { fixture } from "./gateway-fixture.mjs";
import {
  StateStore,
  defaults,
  validateSettings,
  parsePrefixCacheEnv,
  parsePrefixCacheIdleTtlMsEnv,
  parsePrefixCacheMaxAgeMsEnv,
  parsePrefixCacheMaxTurnsEnv,
  parsePrefixCacheMaxEntriesEnv,
  parsePrefixCacheMaxEntriesPerOwnerEnv,
} from "../src/gateway/state.mjs";
import { createGateway } from "../src/gateway/app.mjs";
import { ContinuationCache, buildContinuationPlan } from "../src/gateway/continuation-cache.mjs";
import { lengthDelimited as m, varintField as v } from "../native-wire/protobuf.mjs";

const contFrame = (convId, token = "tok_opaque_1") =>
  m(1014, m(1, Buffer.concat([
    m(1, Buffer.from(convId, "utf8")),
    m(2, Buffer.from(token, "utf8")),
  ])));

const responseFrame = (text, { convId = null, mode = 3, thinking = 2, attribution = "Used 4 Neon High model", completed = true } = {}) =>
  m(1003, m(1, Buffer.concat([
    m(1, Buffer.concat([
      m(1, Buffer.from("rc_resp_1")),
      m(2, m(1, Buffer.from(text, "utf8"))),
    ])),
    ...(convId ? [m(2, Buffer.concat([m(1, Buffer.from(convId, "utf8")), m(2, Buffer.from("req_1"))]))] : []),
    ...(completed ? [v(9, 1)] : []),
    ...(attribution ? [m(30, Buffer.from(attribution, "utf8"))] : []),
    v(41, mode),
    v(42, thinking),
  ])));

const sendChat = (f, body, headers = {}) =>
  f.api("/v1/chat/completions", { method: "POST", body, headers });

const sendResponses = (f, body, headers = {}) =>
  f.api("/v1/responses", { method: "POST", body, headers });

function gateControl() {
  let release;
  const promise = new Promise((resolve) => { release = resolve; });
  return { promise, release };
}

test("prefixCacheEnabled defaults OFF, respects GATEWAY_PREFIX_CACHE env precedence, and toggles live via Admin API", async (t) => {
  const dir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), "g2a-pc-state-"));
  fs.chmodSync(dir, 0o700);
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));

  assert.equal(parsePrefixCacheEnv(undefined), undefined);
  assert.equal(parsePrefixCacheEnv("1"), true);
  assert.equal(parsePrefixCacheEnv("0"), false);
  assert.throws(() => parsePrefixCacheEnv("yes"), { code: "INVALID_PREFIX_CACHE" });

  const sEnv = new StateStore({ directory: dir, prefixCacheDefault: true });
  assert.equal(sEnv.settings().prefixCacheEnabled, true);
  assert.equal(Object.hasOwn(sEnv.data.settings, "prefixCacheEnabled"), false);
  sEnv.updateSettings({ prefixCacheEnabled: false });
  assert.equal(sEnv.settings().prefixCacheEnabled, false);

  const f = await fixture({ accountCount: 1 });
  t.after(f.close);
  assert.equal(f.store.settings().prefixCacheEnabled, false);

  // Invalid type rejected cleanly.
  const bad = await f.admin("settings", { method: "PATCH", body: { prefixCacheEnabled: "true" } });
  assert.equal(bad.status, 400);
  assert.equal((await bad.json()).error.code, "INVALID_SETTINGS");

  // Default OFF: no X-Gemini-Prefix-Cache header, never passes continuation.
  const seen = [];
  f.app.provider.openTurn = (_token, opts) => {
    seen.push(opts);
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          yield { type: "frame", bytes: contFrame("c_off_1") };
          yield { type: "frame", bytes: responseFrame("Hello!", { convId: "c_off_1" }) };
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() {},
    };
  };
  const offRes = await sendChat(f, { model: "gemini-neon", messages: [{ role: "user", content: "Hi" }] });
  assert.equal(offRes.status, 200);
  assert.equal(offRes.headers.get("x-gemini-prefix-cache"), null);
  assert.equal(seen[0].continuation, undefined);
  assert.equal(f.app.overview().prefixCache.enabled, false);
  assert.equal(f.app.overview().prefixCache.entries, 0);

  // Toggle ON live via Admin API.
  const onPatch = await f.admin("settings", { method: "PATCH", body: { prefixCacheEnabled: true } });
  assert.equal(onPatch.status, 200);
  assert.equal((await onPatch.json()).prefixCacheEnabled, true);
  assert.equal(f.app.overview().prefixCache.enabled, true);

  const r1 = await sendChat(f, { model: "gemini-neon", messages: [{ role: "user", content: "Seed turn" }] });
  assert.equal(r1.status, 200);
  assert.equal(r1.headers.get("x-gemini-prefix-cache"), "seed");
  assert.equal(f.app.overview().prefixCache.entries, 1);

  // Toggle OFF live -> clears in-memory cursors immediately.
  const offPatch = await f.admin("settings", { method: "PATCH", body: { prefixCacheEnabled: false } });
  assert.equal(offPatch.status, 200);
  assert.equal(f.app.overview().prefixCache.entries, 0);
});

test("multi-turn seed -> delta hit sends only delta with temporaryChat:true, keeps full prompt_tokens + cached_tokens across Chat/Responses & stream/buffered", async (t) => {
  const f = await fixture({ accountCount: 1 });
  t.after(f.close);
  f.store.updateSettings({ prefixCacheEnabled: true });

  const calls = [];
  f.app.provider.openTurn = (_token, opts) => {
    calls.push({
      temporaryChat: opts.temporaryChat,
      hasContinuation: Buffer.isBuffer(opts.continuation),
      wireText: opts.messages[0].content,
    });
    const idx = calls.length;
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          yield { type: "frame", bytes: contFrame("c_conv_alpha", `tok_${idx}`) };
          yield { type: "frame", bytes: responseFrame(`Reply #${idx}`, { convId: "c_conv_alpha" }) };
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() {},
    };
  };

  const bigSystem = "System ledger padding: " + "A".repeat(4000);
  // Turn 1: buffered Chat seed
  const r1 = await sendChat(f, {
    model: "gemini-neon",
    messages: [
      { role: "system", content: bigSystem },
      { role: "user", content: "First question" },
    ],
  });
  assert.equal(r1.status, 200);
  assert.equal(r1.headers.get("x-gemini-prefix-cache"), "seed");
  const j1 = await r1.json();
  assert.equal(j1.choices[0].message.content, "Reply #1");
  assert.equal(j1.usage.prompt_tokens_details, undefined);
  assert.equal(calls[0].temporaryChat, true);
  assert.equal(calls[0].hasContinuation, false);
  assert.ok(calls[0].wireText.includes(bigSystem));

  // Turn 2: buffered Chat hit (delta only, full prompt_tokens + cached_tokens > 0!)
  const r2 = await sendChat(f, {
    model: "gemini-neon",
    messages: [
      { role: "system", content: bigSystem },
      { role: "user", content: "First question" },
      { role: "assistant", content: "Reply #1" },
      { role: "user", content: "Second question" },
    ],
  });
  assert.equal(r2.status, 200);
  assert.equal(r2.headers.get("x-gemini-prefix-cache"), "hit");
  const j2 = await r2.json();
  assert.equal(j2.choices[0].message.content, "Reply #2");
  assert.equal(calls[1].temporaryChat, true);
  assert.equal(calls[1].hasContinuation, true);
  assert.ok(!calls[1].wireText.includes(bigSystem), "Delta wire prompt must NOT resend full system ledger");
  assert.ok(calls[1].wireText.includes("Second question"));
  assert.ok(j2.usage.prompt_tokens > 1100, `Full prompt_tokens preserved for auto-compaction: ${j2.usage.prompt_tokens}`);
  assert.ok(j2.usage.prompt_tokens_details?.cached_tokens > 900, `Expected cached_tokens > 900, got ${j2.usage.prompt_tokens_details?.cached_tokens}`);
  assert.ok(j2.usage.prompt_tokens_details.cached_tokens <= j2.usage.prompt_tokens);

  // Turn 3: streaming Chat hit from buffered Turn 2 (stream excluded from hash!)
  const r3 = await sendChat(f, {
    model: "gemini-neon",
    stream: true,
    stream_options: { include_usage: true },
    messages: [
      { role: "system", content: bigSystem },
      { role: "user", content: "First question" },
      { role: "assistant", content: "Reply #1" },
      { role: "user", content: "Second question" },
      { role: "assistant", content: "Reply #2" },
      { role: "user", content: "Third question streaming" },
    ],
  });
  assert.equal(r3.status, 200);
  assert.equal(r3.headers.get("x-gemini-prefix-cache"), "hit");
  const sse3 = await r3.text();
  assert.match(sse3, /"cached_tokens":\s*[1-9]\d*/);
  assert.equal(calls[2].hasContinuation, true);

  // Turn 4: /v1/responses non-stream hit -> input_tokens_details.cached_tokens populated!
  const r4 = await sendResponses(f, {
    model: "gemini-neon",
    instructions: bigSystem,
    input: [
      { role: "user", content: "First question" },
      { role: "assistant", content: "Reply #1" },
      { role: "user", content: "Second question" },
      { role: "assistant", content: "Reply #2" },
      { role: "user", content: "Third question streaming" },
      { role: "assistant", content: "Reply #3" },
      { role: "user", content: "Fourth via Responses API" },
    ],
  });
  assert.equal(r4.status, 200);
  assert.equal(r4.headers.get("x-gemini-prefix-cache"), "hit");
  const j4 = await r4.json();
  assert.ok(j4.usage.input_tokens > 1100);
  assert.ok(j4.usage.input_tokens_details?.cached_tokens > 900);
  assert.equal(f.app.overview().prefixCache.hits, 3);
  assert.ok(f.app.overview().prefixCache.savedWireBytes > 10000);
});

test("parallel same-name prompt tools: content:null normalization, canonical arg key order, reversed call_index+name enrichment, and Tool Protocol Reminder", async (t) => {
  const f = await fixture({ accountCount: 1 });
  t.after(f.close);
  f.store.updateSettings({ prefixCacheEnabled: true });

  const tools = [
    {
      type: "function",
      function: {
        name: "read_file",
        description: "Read file",
        parameters: {
          type: "object",
          properties: { path: { type: "string" }, encoding: { type: "string" } },
          required: ["path"],
          additionalProperties: false,
        },
      },
    },
  ];

  const seenWire = [];
  let turnNum = 0;
  f.app.provider.openTurn = (_token, opts) => {
    turnNum++;
    seenWire.push({ hasCont: Buffer.isBuffer(opts.continuation), text: opts.messages[0].content });
    const n = turnNum;
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          yield { type: "frame", bytes: contFrame("c_tools_1", `tt_${n}`) };
          if (n === 1) {
            const fence = [
              "```tool_call",
              '{"name":"read_file","arguments":{"path":"alpha.txt","encoding":"utf8"}}',
              "```",
              "```tool_call",
              '{"name":"read_file","arguments":{"path":"beta.txt","encoding":"utf8"}}',
              "```",
            ].join("\n");
            yield { type: "frame", bytes: responseFrame(fence, { convId: "c_tools_1" }) };
          } else {
            yield { type: "frame", bytes: responseFrame("Both files verified.", { convId: "c_tools_1" }) };
          }
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() {},
    };
  };

  const r1 = await sendChat(f, {
    model: "gemini-neon",
    tools,
    messages: [{ role: "user", content: "Read alpha and beta" }],
  });
  assert.equal(r1.status, 200);
  const j1 = await r1.json();
  const [c0, c1] = j1.choices[0].message.tool_calls;
  // Parallel fences separated by "\n" produce whitespace-only content; replaying
  // content: null (as OpenAI SDKs do) must still match the seeded prefix hash!
  assert.equal((j1.choices[0].message.content ?? "").trim(), "");

  // Turn 2: Client replays content: null (vs ""), reorders JSON argument keys, and returns tool results in REVERSE order!
  const r2 = await sendChat(f, {
    model: "gemini-neon",
    tools,
    messages: [
      { role: "user", content: "Read alpha and beta" },
      {
        role: "assistant",
        content: null,
        tool_calls: [
          { id: c0.id, type: "function", function: { name: "read_file", arguments: '{"encoding":"utf8","path":"alpha.txt"}' } },
          { id: c1.id, type: "function", function: { name: "read_file", arguments: '{"encoding":"utf8","path":"beta.txt"}' } },
        ],
      },
      { role: "tool", tool_call_id: c1.id, content: "BETA_DATA" },
      { role: "tool", tool_call_id: c0.id, content: "ALPHA_DATA" },
    ],
  });
  assert.equal(r2.status, 200);
  assert.equal(r2.headers.get("x-gemini-prefix-cache"), "hit");
  assert.equal(seenWire[1].hasCont, true);
  assert.ok(seenWire[1].text.includes(`"tool_call_id":"${c1.id}","call_index":1,"name":"read_file"`));
  assert.ok(seenWire[1].text.includes(`"tool_call_id":"${c0.id}","call_index":0,"name":"read_file"`));
  assert.ok(seenWire[1].text.includes("[Tool Protocol Reminder]"));

  // Turn 3: Changing tool_choice to "none" alters policy hash -> misses cleanly (Full Replay).
  const r3 = await sendChat(f, {
    model: "gemini-neon",
    tools,
    tool_choice: "none",
    messages: [
      { role: "user", content: "Read alpha and beta" },
      { role: "assistant", content: "", tool_calls: [c0, c1] },
      { role: "tool", tool_call_id: c1.id, content: "BETA_DATA" },
      { role: "tool", tool_call_id: c0.id, content: "ALPHA_DATA" },
      { role: "assistant", content: "Both files verified." },
      { role: "user", content: "Summarize without tools" },
    ],
  });
  assert.equal(r3.status, 200);
  assert.equal(r3.headers.get("x-gemini-prefix-cache"), "miss");
  assert.equal(seenWire[2].hasCont, false);
});

test("pre-output stale handle (Frame 3 convId swap) and pre-output rejection fall back seamlessly to Full Replay without tainting account health", async (t) => {
  const f = await fixture({ accountCount: 1 });
  t.after(f.close);
  f.store.updateSettings({ prefixCacheEnabled: true });

  let step = 0;
  const openOpts = [];
  f.app.provider.openTurn = (_token, opts) => {
    step++;
    openOpts.push({ hasCont: Buffer.isBuffer(opts.continuation), len: opts.messages[0].content.length });
    const current = step;
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          if (current === 1) {
            // Seed with c_original_1
            yield { type: "frame", bytes: contFrame("c_original_1", "tok_1") };
            yield { type: "frame", bytes: responseFrame("Seeded ok", { convId: "c_original_1" }) };
            yield { type: "end", httpStatus: 200, grpcStatus: 0 };
            return;
          }
          if (current === 2) {
            // Delta attempt: Frame 3 returns SWAPPED convId (expired temp chat) BEFORE first text!
            yield { type: "frame", bytes: contFrame("c_brand_new_999", "tok_new") };
            yield { type: "frame", bytes: responseFrame("NO_MEMORY", { convId: "c_brand_new_999" }) };
            yield { type: "end", httpStatus: 200, grpcStatus: 0 };
            return;
          }
          // Step 3: In-place Full Replay fallback on same account!
          yield { type: "frame", bytes: contFrame("c_reseeded_2", "tok_2") };
          yield { type: "frame", bytes: responseFrame("Recovered via full replay!", { convId: "c_reseeded_2" }) };
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() {},
    };
  };

  const r1 = await sendChat(f, {
    model: "gemini-neon",
    messages: [{ role: "user", content: "Remember CODE-9911 " + "X".repeat(1500) }],
  });
  assert.equal(r1.status, 200);
  assert.equal(r1.headers.get("x-gemini-prefix-cache"), "seed");

  const r2 = await sendChat(f, {
    model: "gemini-neon",
    messages: [
      { role: "user", content: "Remember CODE-9911 " + "X".repeat(1500) },
      { role: "assistant", content: "Seeded ok" },
      { role: "user", content: "What was the code?" },
    ],
  });
  assert.equal(r2.status, 200);
  assert.equal(r2.headers.get("x-gemini-prefix-cache"), "fallback");
  const j2 = await r2.json();
  assert.equal(j2.choices[0].message.content, "Recovered via full replay!");
  // Fallback must reset cached_tokens (no fake cache credit on Full Replay!).
  assert.equal(j2.usage.prompt_tokens_details, undefined);
  assert.equal(openOpts.length, 3);
  assert.equal(openOpts[1].hasCont, true);
  assert.equal(openOpts[2].hasCont, false);
  assert.ok(openOpts[2].len > openOpts[1].len);
  // P0-3: Account must NOT be tainted by the stale handle fallback!
  const acc = f.app.accounts.list()[0];
  assert.equal(f.app.accounts.record(acc.id).lastError ?? null, null);
  assert.equal(f.app.overview().prefixCache.fallbacks, 1);
  // Fallback re-seeded c_reseeded_2 -> entry is ready for Turn 3!
  assert.equal(f.app.overview().prefixCache.entries, 1);
});

test("fail-closed non-commit on suppressed early-stop / convId mismatch, bypasses, mid-turn developer hoist, multi-owner isolation, concurrent fork, churn breaker, and evictions", async (t) => {
  const f = await fixture({ accountCount: 1 });
  t.after(f.close);
  f.store.updateSettings({ prefixCacheEnabled: true });

  // 1) store: false -> bypass
  f.app.provider.openTurn = () => ({
    events: {
      async *[Symbol.asyncIterator]() {
        yield { type: "frame", bytes: contFrame("c_bypass_1") };
        yield { type: "frame", bytes: responseFrame("Bypassed ok", { convId: "c_bypass_1" }) };
        yield { type: "end", httpStatus: 200, grpcStatus: 0 };
      },
    },
    cancel() {},
  });
  const bypassRes = await sendChat(f, {
    model: "gemini-neon",
    store: false,
    messages: [{ role: "user", content: "Private no-store turn" }],
  });
  assert.equal(bypassRes.status, 200);
  assert.equal(bypassRes.headers.get("x-gemini-prefix-cache"), "bypass");
  assert.equal(f.app.overview().prefixCache.entries, 0);

  // 2) convId mismatch between 1014 and 1003 -> fail-closed non-commit (P1-4)
  f.app.provider.openTurn = () => ({
    events: {
      async *[Symbol.asyncIterator]() {
        yield { type: "frame", bytes: contFrame("c_1014_id") };
        yield { type: "frame", bytes: responseFrame("Mismatch reply", { convId: "c_1003_different" }) };
        yield { type: "end", httpStatus: 200, grpcStatus: 0 };
      },
    },
    cancel() {},
  });
  const mismatchRes = await sendChat(f, {
    model: "gemini-neon",
    messages: [{ role: "user", content: "Check mismatch" }],
  });
  assert.equal(mismatchRes.status, 200);
  assert.equal(f.app.overview().prefixCache.entries, 0);

  // 3) suppressed_after_valid_call -> fail-closed non-commit (P0-2)
  f.app.provider.openTurn = () => ({
    events: {
      async *[Symbol.asyncIterator]() {
        yield { type: "frame", bytes: contFrame("c_supp_1") };
        const hallu = [
          "```tool_call",
          '{"name":"ping","arguments":{}}',
          "```",
          "[Caller tool result]",
          '{"tool_call_id":"fake","content":"bad"}',
        ].join("\n");
        yield { type: "frame", bytes: responseFrame(hallu, { convId: "c_supp_1" }) };
        yield { type: "end", httpStatus: 200, grpcStatus: 0 };
      },
    },
    cancel() {},
  });
  const suppRes = await sendChat(f, {
    model: "gemini-neon",
    tools: [{ type: "function", function: { name: "ping", parameters: { type: "object", properties: {}, additionalProperties: false } } }],
    messages: [{ role: "user", content: "Call ping" }],
  });
  assert.equal(suppRes.status, 200);
  assert.equal(f.app.overview().prefixCache.entries, 0);

  // 4) Seed valid cursor, then test:
  //    (a) Different API key (multi-owner isolation) misses
  //    (b) Mid-conversation `developer` message in delta fails closed to Full Replay
  //    (c) Concurrent fork hits once (leased) and misses immediately for second branch
  const gates = [];
  let seq = 0;
  f.app.provider.openTurn = (_token, opts) => {
    seq++;
    const mySeq = seq;
    const gate = mySeq >= 4 && mySeq <= 5 ? gateControl() : null;
    if (gate) gates.push(gate);
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          if (gate) await gate.promise;
          const cid = opts.continuation ? "c_shared_1" : `c_shared_${mySeq}`;
          yield { type: "frame", bytes: contFrame(cid, `t_${mySeq}`) };
          yield { type: "frame", bytes: responseFrame(`Answer ${mySeq}`, { convId: cid }) };
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() { gate?.release(); },
    };
  };

  // Seed with key1
  const seedR = await sendChat(f, { model: "gemini-neon", messages: [{ role: "user", content: "Base prompt" }] });
  assert.equal(seedR.status, 200);
  assert.equal(seedR.headers.get("x-gemini-prefix-cache"), "seed");

  // (a) key2 sends exact same prefix -> MUST miss (owner isolation!)
  const key2 = f.store.createKey("second-owner");
  const owner2Res = await fetch(f.base + "/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${key2.key}` },
    body: JSON.stringify({
      model: "gemini-neon",
      messages: [
        { role: "user", content: "Base prompt" },
        { role: "assistant", content: "Answer 1" },
        { role: "user", content: "Follow up from key2" },
      ],
    }),
  });
  assert.equal(owner2Res.status, 200);
  assert.equal(owner2Res.headers.get("x-gemini-prefix-cache"), "miss");

  // (b) key1 sends mid-conversation `developer` message in delta -> MUST NOT hit (Full Replay + seed!)
  const devRes = await sendChat(f, {
    model: "gemini-neon",
    messages: [
      { role: "user", content: "Base prompt" },
      { role: "assistant", content: "Answer 1" },
      { role: "developer", content: "Updated environment constraints" },
      { role: "user", content: "Continue" },
    ],
  });
  assert.equal(devRes.status, 200);
  assert.equal(devRes.headers.get("x-gemini-prefix-cache"), "seed");

  // (c) Concurrent fork on key1's original seeded prefix: 1st gets hit (leased), 2nd misses immediately (zero wait)!
  const forkA = sendChat(f, {
    model: "gemini-neon",
    messages: [
      { role: "user", content: "Base prompt" },
      { role: "assistant", content: "Answer 1" },
      { role: "user", content: "Branch A" },
    ],
  });
  while (gates.length < 1) await new Promise((r) => setTimeout(r, 5));
  const forkB = sendChat(f, {
    model: "gemini-neon",
    messages: [
      { role: "user", content: "Base prompt" },
      { role: "assistant", content: "Answer 1" },
      { role: "user", content: "Branch B" },
    ],
  });
  while (gates.length < 2) await new Promise((r) => setTimeout(r, 5));
  for (const g of gates) g.release();
  const [resA, resB] = await Promise.all([forkA, forkB]);
  assert.equal(resA.status, 200);
  assert.equal(resB.status, 200);
  assert.equal(resA.headers.get("x-gemini-prefix-cache"), "hit");
  assert.equal(resB.headers.get("x-gemini-prefix-cache"), "miss");

  // (d) Revoking key2 evicts key2's entries immediately.
  assert.ok(f.app.overview().prefixCache.entries >= 2);
  const revokeRes = await f.admin(`keys/${key2.id}`, { method: "DELETE" });
  assert.equal(revokeRes.status, 200);
  // Disabling account evicts all remaining account entries.
  const accId = f.app.accounts.list()[0].id;
  const disableAcc = await f.admin(`accounts/${accId}`, { method: "PATCH", body: { enabled: false } });
  assert.equal(disableAcc.status, 200);
  assert.equal(f.app.overview().prefixCache.entries, 0);
});

test("ContinuationCache unit: per-owner LRU bounds, 1-head-per-conversation, maxTurnsPerConversation, and churn circuit breaker", () => {
  let now = 1_000_000;
  const cache = new ContinuationCache({
    maxEntries: 4,
    maxEntriesPerOwner: 2,
    idleTtlMs: 1000,
    maxAgeMs: 5000,
    maxTurnsPerConversation: 2,
    now: () => now,
  });

  const avail = new Set(["acc-1"]);
  const e = cache.epoch;
  assert.equal(cache.commitSeed({ owner: "k1", partition: "", accountId: "acc-1", nextPrefixHash: "p1", contBytes: Buffer.from("b1"), convId: "c1", enabledEpoch: e }), true);
  assert.equal(cache.commitSeed({ owner: "k1", partition: "", accountId: "acc-1", nextPrefixHash: "p2", contBytes: Buffer.from("b2"), convId: "c2", enabledEpoch: e }), true);
  // 3rd entry for k1 evicts oldest k1 entry (p1) due to maxEntriesPerOwner=2.
  assert.equal(cache.commitSeed({ owner: "k1", partition: "", accountId: "acc-1", nextPrefixHash: "p3", contBytes: Buffer.from("b3"), convId: "c3", enabledEpoch: e }), true);
  assert.equal(cache.peekAccountId("k1", "", "p1"), null);
  assert.equal(cache.peekAccountId("k1", "", "p2"), "acc-1");
  assert.equal(cache.peekAccountId("k1", "", "p3"), "acc-1");

  // Lease p2 -> commit p2_next -> hits maxTurnsPerConversation=2 -> auto-evicts WITHOUT leaking #ownerCounts!
  const lease = cache.acquireLease({ owner: "k1", partition: "", prefixHash: "p2", availableAccountIds: avail });
  assert.ok(lease);
  assert.equal(lease.commit({ nextPrefixHash: "p2_next", nextContBytes: Buffer.from("b2n"), nextConvId: "c2", savedWireBytes: 500 }), false);
  assert.equal(cache.peekAccountId("k1", "", "p2"), null);
  assert.equal(cache.peekAccountId("k1", "", "p2_next"), null);
  // Prove owner count was decremented: k1 can still hold maxEntriesPerOwner=2 entries (p3 + p4) without evicting p3!
  assert.equal(cache.commitSeed({ owner: "k1", partition: "", accountId: "acc-1", nextPrefixHash: "p4", contBytes: Buffer.from("b4"), convId: "c4", enabledEpoch: e }), true);
  assert.equal(cache.peekAccountId("k1", "", "p3"), "acc-1");
  assert.equal(cache.peekAccountId("k1", "", "p4"), "acc-1");

  // Idle TTL expires p3/p4.
  now += 2000;
  assert.equal(cache.peekAccountId("k1", "", "p3"), null);
});

test("review regressions: missing delta convId triggers pre-output fallback, EOF flush suppression blocks commit, in-flight revoke/disable blocks late seed, recovery retry skips seed, and failover updates header", async (t) => {
  // 1) Missing 1014 and missing 1003.conversationId on delta -> pre-output fallback before any text!
  const f1 = await fixture({ accountCount: 1 });
  t.after(f1.close);
  f1.store.updateSettings({ prefixCacheEnabled: true });
  let step1 = 0;
  f1.app.provider.openTurn = () => {
    step1++;
    const n = step1;
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          if (n === 1) {
            yield { type: "frame", bytes: contFrame("c_missing_1") };
            yield { type: "frame", bytes: responseFrame("Seed ok", { convId: "c_missing_1" }) };
          } else if (n === 2) {
            // Delta returns text with NO 1014 and NO 1003.conversationId -> must abort pre-output!
            yield { type: "frame", bytes: responseFrame("UNVERIFIED_TEXT", { convId: null }) };
          } else {
            yield { type: "frame", bytes: contFrame("c_missing_reseed") };
            yield { type: "frame", bytes: responseFrame("Verified full replay", { convId: "c_missing_reseed" }) };
          }
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() {},
    };
  };
  await sendChat(f1, { model: "gemini-neon", messages: [{ role: "user", content: "Turn 1" }] });
  const rMissing = await sendChat(f1, {
    model: "gemini-neon",
    messages: [
      { role: "user", content: "Turn 1" },
      { role: "assistant", content: "Seed ok" },
      { role: "user", content: "Turn 2" },
    ],
  });
  assert.equal(rMissing.status, 200);
  assert.equal(rMissing.headers.get("x-gemini-prefix-cache"), "fallback");
  assert.equal((await rMissing.json()).choices[0].message.content, "Verified full replay");

  // 2) EOF flush-only suppression (no trailing newline on hallucinated [Caller tool result]) -> must NOT commit cursor!
  const f2 = await fixture({ accountCount: 1 });
  t.after(f2.close);
  f2.store.updateSettings({ prefixCacheEnabled: true });
  f2.app.provider.openTurn = () => ({
    events: {
      async *[Symbol.asyncIterator]() {
        yield { type: "frame", bytes: contFrame("c_eof_supp") };
        // No trailing LF after the marker line -> suppressed only inside flush()!
        const eofHallu = '```tool_call\n{"name":"ping","arguments":{}}\n```\n[Caller tool result]';
        yield { type: "frame", bytes: responseFrame(eofHallu, { convId: "c_eof_supp" }) };
        yield { type: "end", httpStatus: 200, grpcStatus: 0 };
      },
    },
    cancel() {},
  });
  const eofRes = await sendChat(f2, {
    model: "gemini-neon",
    tools: [{ type: "function", function: { name: "ping", parameters: { type: "object", properties: {}, additionalProperties: false } } }],
    messages: [{ role: "user", content: "Ping" }],
  });
  assert.equal(eofRes.status, 200);
  assert.equal(f2.app.overview().prefixCache.entries, 0);

  // 3) Revoking API key mid-flight blocks late seed write-back via per-owner epoch guard!
  const f3 = await fixture({ accountCount: 1 });
  t.after(f3.close);
  f3.store.updateSettings({ prefixCacheEnabled: true });
  const gate3 = gateControl();
  const tempKey = f3.store.createKey("ephemeral-owner");
  f3.app.provider.openTurn = () => ({
    events: {
      async *[Symbol.asyncIterator]() {
        await gate3.promise;
        yield { type: "frame", bytes: contFrame("c_revoked_inflight") };
        yield { type: "frame", bytes: responseFrame("Late finish", { convId: "c_revoked_inflight" }) };
        yield { type: "end", httpStatus: 200, grpcStatus: 0 };
      },
    },
    cancel() { gate3.release(); },
  });
  const inflightSeed = fetch(f3.base + "/v1/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${tempKey.key}` },
    body: JSON.stringify({ model: "gemini-neon", messages: [{ role: "user", content: "Mid-flight revoke" }] }),
  });
  await new Promise((r) => setTimeout(r, 30));
  const delKey = await f3.admin(`keys/${tempKey.id}`, { method: "DELETE" });
  assert.equal(delKey.status, 200);
  gate3.release();
  assert.equal((await inflightSeed).status, 200);
  assert.equal(f3.app.overview().prefixCache.entries, 0);

  // 4) Tool recovery retry (allowAutomaticRecovery: true) succeeds WITHOUT seeding polluted prompt!
  const f4 = await fixture({ accountCount: 1, allowAutomaticRecovery: true });
  t.after(f4.close);
  f4.store.updateSettings({ prefixCacheEnabled: true });
  let recCalls = 0;
  f4.app.provider.openTurn = () => {
    recCalls++;
    const n = recCalls;
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          yield { type: "frame", bytes: contFrame(`c_rec_${n}`) };
          if (n === 1) {
            yield { type: "frame", bytes: responseFrame('```tool_call\n{"name":"ping","arguments":{bad}}\n```', { convId: `c_rec_${n}` }) };
          } else {
            yield { type: "frame", bytes: responseFrame('```tool_call\n{"name":"ping","arguments":{}}\n```', { convId: `c_rec_${n}` }) };
          }
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() {},
    };
  };
  const recRes = await sendChat(f4, {
    model: "gemini-neon",
    tools: [{ type: "function", function: { name: "ping", parameters: { type: "object", properties: {}, additionalProperties: false } } }],
    messages: [{ role: "user", content: "Run ping" }],
  });
  assert.equal(recRes.status, 200);
  assert.equal(recCalls, 2);
  assert.equal(f4.app.overview().prefixCache.entries, 0);

  // 5) Pool failover after delta 429 updates X-Gemini-Prefix-Cache from "hit" to "miss"!
  const f5 = await fixture({ accountCount: 2, allowQuotaFailover: true });
  t.after(f5.close);
  f5.store.updateSettings({ prefixCacheEnabled: true });
  let step5 = 0;
  f5.app.provider.openTurn = (_token, opts) => {
    step5++;
    const n = step5;
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          if (n === 1) {
            yield { type: "frame", bytes: contFrame("c_fo_1") };
            yield { type: "frame", bytes: responseFrame("Seeded on acc0", { convId: "c_fo_1" }) };
            yield { type: "end", httpStatus: 200, grpcStatus: 0 };
            return;
          }
          if (n === 2) {
            assert.equal(Buffer.isBuffer(opts.continuation), true);
            yield { type: "end", httpStatus: 429, grpcStatus: 8 };
            return;
          }
          assert.equal(opts.continuation, undefined);
          yield { type: "frame", bytes: contFrame("c_fo_2") };
          yield { type: "frame", bytes: responseFrame("Succeeded on acc1", { convId: "c_fo_2" }) };
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() {},
    };
  };
  await sendChat(f5, { model: "gemini-neon", messages: [{ role: "user", content: "Failover seed" }] });
  const foRes = await sendChat(f5, {
    model: "gemini-neon",
    messages: [
      { role: "user", content: "Failover seed" },
      { role: "assistant", content: "Seeded on acc0" },
      { role: "user", content: "Trigger 429 failover" },
    ],
  });
  assert.equal(foRes.status, 200);
  assert.equal(foRes.headers.get("x-gemini-prefix-cache"), "miss");
  assert.equal((await foRes.json()).usage.prompt_tokens_details, undefined);
});

test("prefix cache hits across tool-call replay when client strips underscores from call_<hex> IDs (OpenClaw strict mode)", async (t) => {
  const f = await fixture({ accountCount: 1 });
  t.after(f.close);
  f.store.updateSettings({ prefixCacheEnabled: true });

  const tools = [
    {
      type: "function",
      function: {
        name: "read_file",
        parameters: {
          type: "object",
          properties: { path: { type: "string" } },
          required: ["path"],
          additionalProperties: false,
        },
      },
    },
  ];
  let turn = 0;
  const seenTurns = [];
  f.app.provider.openTurn = (_token, opts) => {
    turn++;
    const n = turn;
    seenTurns.push({
      continued: Boolean(opts.continuation),
      text: opts.messages.map((m) => m.content).join("\n"),
    });
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          yield { type: "frame", bytes: contFrame("c_strict_id", `t_${n}`) };
          if (n === 1) {
            const callBlock = '```tool_call\n{"name":"read_file","arguments":{"path":"README.md"}}\n```';
            yield { type: "frame", bytes: responseFrame(callBlock, { convId: "c_strict_id" }) };
          } else if (n === 2) {
            yield { type: "frame", bytes: responseFrame("Read README cleanly.", { convId: "c_strict_id" }) };
          } else {
            yield { type: "frame", bytes: responseFrame("Follow-up after strict replay.", { convId: "c_strict_id" }) };
          }
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() {},
    };
  };

  // Turn 1: model emits call_<24hex>
  const r1 = await sendChat(f, {
    model: "gemini-neon",
    tools,
    messages: [{ role: "user", content: "Inspect README.md" }],
  });
  assert.equal(r1.status, 200);
  assert.equal(r1.headers.get("x-gemini-prefix-cache"), "seed");
  const j1 = await r1.json();
  const emittedCall = j1.choices[0].message.tool_calls[0];
  assert.match(emittedCall.id, /^call_[0-9a-f]{24}$/);

  // Turn 2: client replays with OpenClaw strict mode (underscore stripped: call<24hex>) -> MUST HIT & link call_index/name!
  const strippedId = emittedCall.id.replace("_", "");
  assert.notEqual(strippedId, emittedCall.id);
  const r2 = await sendChat(f, {
    model: "gemini-neon",
    tools,
    messages: [
      { role: "user", content: "Inspect README.md" },
      {
        role: "assistant",
        content: null,
        tool_calls: [{ ...emittedCall, id: strippedId }],
      },
      { role: "tool", tool_call_id: strippedId, content: "# README contents" },
    ],
  });
  assert.equal(r2.status, 200);
  assert.equal(r2.headers.get("x-gemini-prefix-cache"), "hit");
  assert.ok(seenTurns[1].text.includes(`"tool_call_id":"${strippedId}","call_index":0,"name":"read_file"`));

  // Turn 3: switching both historical call + tool result back to original `call_<24hex>` spelling -> MUST STILL HIT!
  const r3 = await sendChat(f, {
    model: "gemini-neon",
    tools,
    messages: [
      { role: "user", content: "Inspect README.md" },
      {
        role: "assistant",
        content: null,
        tool_calls: [emittedCall],
      },
      { role: "tool", tool_call_id: emittedCall.id, content: "# README contents" },
      { role: "assistant", content: "Read README cleanly." },
      { role: "user", content: "Summarize it." },
    ],
  });
  assert.equal(r3.status, 200);
  assert.equal(r3.headers.get("x-gemini-prefix-cache"), "hit");
  assert.deepEqual(seenTurns.map((t) => t.continued), [false, true, true]);
  assert.equal(f.app.overview().prefixCache.hits, 2);
  assert.equal(f.app.overview().prefixCache.misses, 0);

  // Arbitrary distinct caller IDs (`a-b` vs `ab`) with swapped tool results MUST NOT collide!
  const planA = buildContinuationPlan({
    model: "gemini-neon",
    tools,
    messages: [
      { role: "user", content: "Compare two files" },
      {
        role: "assistant",
        content: null,
        tool_calls: [
          { id: "a-b", type: "function", function: { name: "read_file", arguments: '{"path":"A"}' } },
          { id: "ab", type: "function", function: { name: "read_file", arguments: '{"path":"B"}' } },
        ],
      },
      { role: "tool", tool_call_id: "a-b", content: "DATA_X" },
      { role: "tool", tool_call_id: "ab", content: "DATA_Y" },
      { role: "assistant", content: "Compared." },
      { role: "user", content: "Next" },
    ],
  });
  const planB = buildContinuationPlan({
    model: "gemini-neon",
    tools,
    messages: [
      { role: "user", content: "Compare two files" },
      {
        role: "assistant",
        content: null,
        tool_calls: [
          { id: "a-b", type: "function", function: { name: "read_file", arguments: '{"path":"A"}' } },
          { id: "ab", type: "function", function: { name: "read_file", arguments: '{"path":"B"}' } },
        ],
      },
      { role: "tool", tool_call_id: "ab", content: "DATA_X" },
      { role: "tool", tool_call_id: "a-b", content: "DATA_Y" },
      { role: "assistant", content: "Compared." },
      { role: "user", content: "Next" },
    ],
  });
  assert.equal(planA.canHit, true);
  assert.equal(planB.canHit, true);
  assert.notEqual(planA.prefixHash, planB.prefixHash);

  // Same-history alias collision (`call_<same24hex>` AND `call<same24hex>` both present) fails closed to ineligible.
  const sameHex = "0123456789abcdef01234567";
  const aliasCollisionPlan = buildContinuationPlan({
    model: "gemini-neon",
    tools,
    messages: [
      { role: "user", content: "Alias collision check" },
      {
        role: "assistant",
        content: null,
        tool_calls: [
          { id: `call_${sameHex}`, type: "function", function: { name: "read_file", arguments: '{"path":"A"}' } },
          { id: `call${sameHex}`, type: "function", function: { name: "read_file", arguments: '{"path":"B"}' } },
        ],
      },
      { role: "tool", tool_call_id: `call_${sameHex}`, content: "X" },
      { role: "tool", tool_call_id: `call${sameHex}`, content: "Y" },
    ],
  });
  assert.equal(aliasCollisionPlan.eligible, false);
});

test("allowPrefixCacheNoStore enables in-memory prefix cache for store:false Responses turns (Codex CLI)", async (t) => {
  const f = await fixture({ accountCount: 1, allowPrefixCacheNoStore: true });
  t.after(f.close);
  f.store.updateSettings({ prefixCacheEnabled: true });

  let turn = 0;
  const seenTurns = [];
  f.app.provider.openTurn = (_token, opts) => {
    turn++;
    const n = turn;
    seenTurns.push({
      continued: Boolean(opts.continuation),
      text: opts.messages.map((m) => m.content).join("\n"),
    });
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          yield { type: "frame", bytes: contFrame("c_codex_nostore", `t_${n}`) };
          yield { type: "frame", bytes: responseFrame(n === 1 ? "FIRST_ANSWER" : "SECOND_ANSWER", { convId: "c_codex_nostore" }) };
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() {},
    };
  };

  const postResponses = (payload) =>
    fetch(f.base + "/v1/responses", {
      method: "POST",
      headers: { Authorization: "Bearer " + f.key.key, "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

  const longPrefix = "Shared context " + "x".repeat(400);
  const r1 = await postResponses({
    model: "gemini-neon",
    store: false,
    prompt_cache_key: "codex-thread-1",
    input: [{ type: "message", role: "user", content: longPrefix }],
  });
  assert.equal(r1.status, 200);
  assert.equal(r1.headers.get("x-gemini-prefix-cache"), "seed");
  await r1.json();

  const r2 = await postResponses({
    model: "gemini-neon",
    store: false,
    prompt_cache_key: "codex-thread-1",
    input: [
      { type: "message", role: "user", content: longPrefix },
      { type: "message", role: "assistant", content: "FIRST_ANSWER" },
      { type: "message", role: "user", content: "Follow up question" },
    ],
  });
  assert.equal(r2.status, 200);
  assert.equal(r2.headers.get("x-gemini-prefix-cache"), "hit");
  const j2 = await r2.json();
  assert.equal(j2.output[0].content[0].text, "SECOND_ANSWER");
  assert.ok((j2.usage?.input_tokens_details?.cached_tokens ?? 0) > 0);
  assert.deepEqual(seenTurns.map((x) => x.continued), [false, true]);
  assert.equal(seenTurns[1].text.includes("xxxx"), false);
  assert.ok(seenTurns[1].text.includes("Follow up question"));
});

test("prefix cache supports inline images/PDFs with content-hashed keys, delta-only uploads, and safe fallback", async (t) => {
  const f = await fixture({ accountCount: 1, allowPrefixCacheNoStore: true });
  t.after(f.close);
  f.store.updateSettings({ prefixCacheEnabled: true });

  // Valid minimal 1x1 PNGs with distinct pixel bytes (red vs blue)
  const pngRed = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
  const pngBlue = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC";
  const pdfDoc = "data:application/pdf;base64," + Buffer.from("%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n").toString("base64");

  let turn = 0;
  const seenTurns = [];
  f.app.provider.openTurn = (_token, opts) => {
    turn++;
    const n = turn;
    seenTurns.push({
      continued: Boolean(opts.continuation),
      text: opts.messages.map((m) => m.content).join("\n"),
      imageCount: (opts.images ?? []).length,
      mimes: (opts.images ?? []).map((img) => img.mimeType),
    });
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          if (n === 4) {
            // Simulate stale continuation handle on Turn 4 -> must fall back to Full Replay with ALL 2 attachments
            const stale = Object.assign(new Error("stale"), { code: "NATIVE_HTTP_REJECTED", status: 502 });
            throw stale;
          }
          const convId = n >= 5 ? "c_mm_reseeded" : "c_mm_1";
          yield { type: "frame", bytes: contFrame(convId, `t_${n}`) };
          yield { type: "frame", bytes: responseFrame(`MM_REPLY_${n}`, { convId }) };
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() {},
    };
  };

  // Turn 1: inline PNG -> seed with 1 image
  const r1 = await sendChat(f, {
    model: "gemini-neon",
    messages: [{ role: "user", content: [{ type: "text", text: "Describe image" }, { type: "image_url", image_url: { url: pngRed } }] }],
  });
  assert.equal(r1.status, 200);
  assert.equal(r1.headers.get("x-gemini-prefix-cache"), "seed");
  await r1.json();
  assert.equal(seenTurns[0].continued, false);
  assert.equal(seenTurns[0].imageCount, 1);

  // Turn 2: text-only follow-up referencing same red PNG (and trimmed leading/trailing newlines
  // on assistant text, matching Robin attachment replies) -> hit with 0 wire attachments!
  const r2 = await sendChat(f, {
    model: "gemini-neon",
    messages: [
      { role: "user", content: [{ type: "text", text: "Describe image" }, { type: "image_url", image_url: { url: pngRed } }] },
      { role: "assistant", content: "  MM_REPLY_1\n" },
      { role: "user", content: "What color was it?" },
    ],
  });
  assert.equal(r2.status, 200);
  assert.equal(r2.headers.get("x-gemini-prefix-cache"), "hit");
  const j2 = await r2.json();
  assert.ok((j2.usage?.prompt_tokens_details?.cached_tokens ?? 0) >= 258);
  assert.equal(seenTurns[1].continued, true);
  assert.equal(seenTurns[1].imageCount, 0);

  // Turn 3: append a NEW PDF attachment -> hit sending ONLY the new PDF (1 wire attachment, numbered document-1.pdf)
  const r3 = await sendChat(f, {
    model: "gemini-neon",
    messages: [
      { role: "user", content: [{ type: "text", text: "Describe image" }, { type: "image_url", image_url: { url: pngRed } }] },
      { role: "assistant", content: "MM_REPLY_1" },
      { role: "user", content: "What color was it?" },
      { role: "assistant", content: "MM_REPLY_2" },
      { role: "user", content: [{ type: "text", text: "Also read PDF" }, { type: "file", file: { filename: "spec.pdf", file_data: pdfDoc } }] },
    ],
  });
  assert.equal(r3.status, 200);
  assert.equal(r3.headers.get("x-gemini-prefix-cache"), "hit");
  await r3.json();
  assert.equal(seenTurns[2].continued, true);
  assert.equal(seenTurns[2].imageCount, 1);
  assert.deepEqual(seenTurns[2].mimes, ["application/pdf"]);
  assert.ok(seenTurns[2].text.includes("[Attached user document 1: document-1.pdf]"));

  // Turn 4: stale handle -> fallback must replay FULL history with BOTH attachments (PNG + PDF)
  const r4 = await sendChat(f, {
    model: "gemini-neon",
    messages: [
      { role: "user", content: [{ type: "text", text: "Describe image" }, { type: "image_url", image_url: { url: pngRed } }] },
      { role: "assistant", content: "MM_REPLY_1" },
      { role: "user", content: "What color was it?" },
      { role: "assistant", content: "MM_REPLY_2" },
      { role: "user", content: [{ type: "text", text: "Also read PDF" }, { type: "file", file: { filename: "spec.pdf", file_data: pdfDoc } }] },
      { role: "assistant", content: "MM_REPLY_3" },
      { role: "user", content: "Final summary" },
    ],
  });
  assert.equal(r4.status, 200);
  assert.equal(r4.headers.get("x-gemini-prefix-cache"), "fallback");
  const j4 = await r4.json();
  assert.equal(j4.usage.prompt_tokens_details, undefined);
  assert.equal(seenTurns[3].continued, true);
  assert.equal(seenTurns[3].imageCount, 0);
  assert.equal(seenTurns[4].continued, false);
  assert.equal(seenTurns[4].imageCount, 2);
  assert.deepEqual(seenTurns[4].mimes, ["image/png", "application/pdf"]);

  // Swapping red PNG for blue PNG with identical text MUST MISS (zero cross-image collision)!
  const rSwap = await sendChat(f, {
    model: "gemini-neon",
    messages: [
      { role: "user", content: [{ type: "text", text: "Describe image" }, { type: "image_url", image_url: { url: pngBlue } }] },
      { role: "assistant", content: "MM_REPLY_1" },
      { role: "user", content: "What color was it?" },
    ],
  });
  assert.equal(rSwap.status, 200);
  assert.equal(rSwap.headers.get("x-gemini-prefix-cache"), "miss");
  await rSwap.json();
  assert.equal(seenTurns[5].continued, false);
  assert.equal(seenTurns[5].imageCount, 1);

  // Remote HTTP(S) image URL must remain fail-closed bypass
  const remotePlan = buildContinuationPlan({
    model: "gemini-neon",
    messages: [{ role: "user", content: [{ type: "image_url", image_url: { url: "https://example.com/pic.png" } }] }],
  });
  assert.equal(remotePlan.eligible, false);
});

test("prefix cache hits across client-rewritten tool_call IDs, trimmed tool-turn prose, permuted tool schema keys, and records per-request telemetry", async (t) => {
  const f = await fixture({ accountCount: 1 });
  t.after(f.close);
  f.store.updateSettings({ prefixCacheEnabled: true });

  const toolsOrderA = [
    {
      type: "function",
      function: {
        name: "read_file",
        parameters: {
          type: "object",
          properties: {
            path: { type: "string" },
            encoding: { type: "string" },
          },
          required: ["path"],
          additionalProperties: false,
        },
      },
    },
  ];
  const toolsOrderB = [
    {
      type: "function",
      function: {
        name: "read_file",
        parameters: {
          type: "object",
          properties: {
            encoding: { type: "string" },
            path: { type: "string" },
          },
          required: ["path"],
          additionalProperties: false,
        },
      },
    },
  ];

  let turn = 0;
  f.app.provider.openTurn = (_token, opts) => {
    turn++;
    const n = turn;
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          yield { type: "frame", bytes: contFrame("c_pos_id", `t_${n}`) };
          if (n === 1) {
            const reply = [
              "Checking both files.",
              "",
              "```tool_call",
              '{"name":"read_file","arguments":{"path":"a.txt","encoding":"utf8"}}',
              "```",
              "```tool_call",
              '{"name":"read_file","arguments":{"path":"b.txt","encoding":"utf8"}}',
              "```",
              "",
            ].join("\n");
            yield { type: "frame", bytes: responseFrame(reply, { convId: "c_pos_id" }) };
          } else {
            yield { type: "frame", bytes: responseFrame(opts.continuation ? "CACHED_DONE" : "REPLAY_DONE", { convId: "c_pos_id" }) };
          }
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() {},
    };
  };

  // Turn 1: seed
  const r1 = await sendChat(f, {
    model: "gemini-neon",
    tools: toolsOrderA,
    messages: [{ role: "user", content: "Inspect a.txt and b.txt" }],
  });
  assert.equal(r1.status, 200);
  assert.equal(r1.headers.get("x-gemini-prefix-cache"), "seed");
  assert.equal(f.app.overview().requests[0].prefixCache, "seed");
  await r1.json();

  // Turn 2: client rewrites call IDs to arbitrary client-internal IDs, trims trailing "\n"
  // from assistant prose, and permutes tool schema property keys -> MUST HIT!
  const r2 = await sendChat(f, {
    model: "gemini-neon",
    tools: toolsOrderB,
    messages: [
      { role: "user", content: "Inspect a.txt and b.txt" },
      {
        role: "assistant",
        content: "Checking both files.",
        tool_calls: [
          { id: "toolu_client_alpha", type: "function", function: { name: "read_file", arguments: '{"encoding":"utf8","path":"a.txt"}' } },
          { id: "toolu_client_beta", type: "function", function: { name: "read_file", arguments: '{"path":"b.txt","encoding":"utf8"}' } },
        ],
      },
      { role: "tool", tool_call_id: "toolu_client_beta", content: "B_CONTENT" },
      { role: "tool", tool_call_id: "toolu_client_alpha", content: "A_CONTENT" },
    ],
  });
  assert.equal(r2.status, 200);
  assert.equal(r2.headers.get("x-gemini-prefix-cache"), "hit");
  assert.equal((await r2.json()).choices[0].message.content, "CACHED_DONE");
  assert.equal(f.app.overview().requests[0].prefixCache, "hit");
  assert.equal(f.app.overview().requests[0].prefixCacheMissReason, undefined);

  // Turn 3: altered history misses and records prefixCacheMissReason = "no_entry"
  const r3 = await sendChat(f, {
    model: "gemini-neon",
    tools: toolsOrderA,
    messages: [
      { role: "user", content: "Different prompt" },
      { role: "assistant", content: "Unseeded reply" },
      { role: "user", content: "Follow up" },
    ],
  });
  assert.equal(r3.status, 200);
  assert.equal(r3.headers.get("x-gemini-prefix-cache"), "miss");
  assert.equal(f.app.overview().requests[0].prefixCache, "miss");
  assert.equal(f.app.overview().requests[0].prefixCacheMissReason, "no_entry");

  // Duplicate raw call.id across assistant turns in same history must fail closed.
  const dupIdPlan = buildContinuationPlan({
    model: "gemini-neon",
    tools: toolsOrderA,
    messages: [
      { role: "user", content: "Dup id check" },
      { role: "assistant", content: null, tool_calls: [{ id: "dup_1", type: "function", function: { name: "read_file", arguments: '{"path":"a"}' } }] },
      { role: "tool", tool_call_id: "dup_1", content: "A" },
      { role: "assistant", content: null, tool_calls: [{ id: "dup_1", type: "function", function: { name: "read_file", arguments: '{"path":"b"}' } }] },
      { role: "tool", tool_call_id: "dup_1", content: "B" },
    ],
  });
  assert.equal(dupIdPlan.eligible, false);
});

test("Robin wire trigger escaping + continuation wireEscapeMask keeps Gemini GenAI Antigravity featured_plugins cacheable and output ZWS-free", async (t) => {
  const f = await fixture({ accountCount: 1 });
  t.after(f.close);
  f.store.updateSettings({ prefixCacheEnabled: true });

  const wireLog = [];
  let turnNum = 0;
  f.app.provider.openTurn = (_token, opts) => {
    turnNum++;
    const n = turnNum;
    wireLog.push({
      hasCont: Buffer.isBuffer(opts.continuation),
      text: opts.messages[0].content,
    });
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          yield { type: "headers", httpStatus: 200 };
          yield { type: "frame", bytes: contFrame("c_gdocs_cache", `tok_${n}`) };
          if (n === 1) {
            // Stream echoed ZWS split across frames inside prose AND tool_call arguments,
            // ending with a separate completion-only frame (text: null, completed: true).
            yield { type: "frame", bytes: responseFrame("Inspecting Google Do\u200b", { convId: "c_gdocs_cache", completed: false }) };
            yield { type: "frame", bytes: responseFrame("Inspecting Google Do\u200bc", { convId: "c_gdocs_cache", completed: false }) };
            yield {
              type: "frame",
              bytes: responseFrame(
                'Inspecting Google Do\u200bcs via plugin/gdo\u200bcs and <Sh\u200beet>\n```tool_call\n{"name":"read_file","arguments":{"path":"plugin/gdo\u200bcs","url":"https://do\u200bcs.google.com/d/1","yt":"https://you\u200btu.be/abc"}}\n```',
                { convId: "c_gdocs_cache", completed: false },
              ),
            };
            yield {
              type: "frame",
              bytes: m(1003, m(1, Buffer.concat([
                m(2, Buffer.concat([m(1, Buffer.from("c_gdocs_cache")), m(2, Buffer.from("req_1"))])),
                v(9, 1),
                m(30, Buffer.from("Used 4 Neon High model")),
                v(41, 3),
                v(42, 2),
              ]))),
            };
          } else if (n === 2) {
            // Turn 2 delta has NO triggers, yet Robin echoes ZWS from Turn 1's cached memory.
            yield {
              type: "frame",
              bytes: responseFrame("Confirmed plugin/gdo\u200bcs, Google Sh\u200beets, <Sh\u200beet>, and you\u200btube.com are ready.", { convId: "c_gdocs_cache", completed: true }),
            };
          } else {
            // Turn 3: caller literally sent gdo\u200bcs, so echoed gdo\u200bcs must be preserved verbatim.
            yield {
              type: "frame",
              bytes: responseFrame("Literal gdo\u200bcs kept, Google Sh\u200beet restored.", { convId: "c_gdocs_cache", completed: true }),
            };
          }
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() {},
    };
  };

  const parseGeminiSse = (body) => {
    let text = "";
    const calls = [];
    for (const line of body.split("\n")) {
      if (!line.startsWith("data: ")) continue;
      const obj = JSON.parse(line.slice(6));
      for (const p of obj?.candidates?.[0]?.content?.parts || []) {
        if (typeof p.text === "string") text += p.text;
        if (p.functionCall) calls.push(p.functionCall);
      }
    }
    return { text, calls };
  };

  const sysInstruction = {
    role: "user",
    parts: [{
      text: [
        "<featured_plugins>",
        "- Google Docs (antigravity-plugins-official/plugin/gdocs): Read docs.",
        "- Google Sheets (antigravity-plugins-official/plugin/gsheets): Read sheets.",
        "- UI component: <Sheet> and bottom sheet",
        "- Docs URL: https://docs.google.com/document/d/1",
        "- Video URL: https://www.youtube.com/watch?v=1 and https://youtu.be/abc",
        "</featured_plugins>",
      ].join("\n"),
    }],
  };
  const geminiTools = [{
    functionDeclarations: [{
      name: "read_file",
      description: "Read a file",
      parameters: {
        type: "OBJECT",
        properties: { path: { type: "STRING" }, url: { type: "STRING" }, yt: { type: "STRING" } },
        required: ["path"],
      },
    }],
  }];

  // Turn 1: seed
  const r1 = await f.api("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    method: "POST",
    body: {
      systemInstruction: sysInstruction,
      tools: geminiTools,
      contents: [{ role: "user", parts: [{ text: "Check plugin/gdocs" }] }],
    },
  });
  assert.equal(r1.status, 200);
  assert.equal(r1.headers.get("x-gemini-prefix-cache"), "seed");
  const p1 = parseGeminiSse(await r1.text());
  assert.equal(p1.text.trim(), "Inspecting Google Docs via plugin/gdocs and <Sheet>");
  assert.equal(p1.text.includes("\u200b"), false);
  assert.equal(p1.calls.length, 1);
  assert.deepEqual(p1.calls[0].args, { path: "plugin/gdocs", url: "https://docs.google.com/d/1", yt: "https://youtu.be/abc" });
  assert.equal(wireLog[0].hasCont, false);
  assert.doesNotMatch(wireLog[0].text, /(?<![A-Za-z0-9_])sheet(?![A-Za-z0-9_])/i);
  assert.doesNotMatch(wireLog[0].text, /(?<![A-Za-z0-9])g(?:docs?|sheets?)(?![A-Za-z0-9])/i);
  assert.doesNotMatch(wireLog[0].text, /(?<![A-Za-z0-9])google[ \t\r\n]{0,8}(?:docs?|sheets?)(?![A-Za-z0-9])/i);
  assert.doesNotMatch(wireLog[0].text, /(?<![A-Za-z0-9])docs?\.google(?![A-Za-z0-9])/i);
  assert.doesNotMatch(wireLog[0].text, /(?<![A-Za-z0-9])(?:youtube(?:-nocookie)?\.com|youtu\.be)(?![A-Za-z0-9])/i);

  // Turn 2: clean replay (ID stripped) + clean delta (no triggers in delta) -> HIT + unescapes Turn 1 memory echo!
  const r2 = await f.api("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    method: "POST",
    body: {
      systemInstruction: sysInstruction,
      tools: geminiTools,
      contents: [
        { role: "user", parts: [{ text: "Check plugin/gdocs" }] },
        {
          role: "model",
          parts: [
            { text: "Inspecting Google Docs via plugin/gdocs and <Sheet>" },
            { functionCall: { name: "read_file", args: { yt: "https://youtu.be/abc", url: "https://docs.google.com/d/1", path: "plugin/gdocs" } } },
          ],
        },
        { role: "user", parts: [{ functionResponse: { name: "read_file", response: { ok: true } } }] },
      ],
    },
  });
  assert.equal(r2.status, 200);
  assert.equal(r2.headers.get("x-gemini-prefix-cache"), "hit");
  const p2 = parseGeminiSse(await r2.text());
  assert.equal(wireLog[1].hasCont, true);
  assert.equal(p2.text, "Confirmed plugin/gdocs, Google Sheets, <Sheet>, and youtube.com are ready.");
  assert.equal(p2.text.includes("\u200b"), false);

  // Turn 3: caller explicitly sends literal gdo\u200bcs -> HIT, gdo\u200bcs preserved while Google Sh\u200beet still restored!
  const r3 = await f.api("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    method: "POST",
    body: {
      systemInstruction: sysInstruction,
      tools: geminiTools,
      contents: [
        { role: "user", parts: [{ text: "Check plugin/gdocs" }] },
        {
          role: "model",
          parts: [
            { text: "Inspecting Google Docs via plugin/gdocs and <Sheet>" },
            { functionCall: { name: "read_file", args: { path: "plugin/gdocs", url: "https://docs.google.com/d/1", yt: "https://youtu.be/abc" } } },
          ],
        },
        { role: "user", parts: [{ functionResponse: { name: "read_file", response: { ok: true } } }] },
        { role: "model", parts: [{ text: "Confirmed plugin/gdocs, Google Sheets, <Sheet>, and youtube.com are ready." }] },
        { role: "user", parts: [{ text: "Why does literal gdo\u200bcs contain a zero-width space?" }] },
      ],
    },
  });
  assert.equal(r3.status, 200);
  assert.equal(r3.headers.get("x-gemini-prefix-cache"), "hit");
  const p3 = parseGeminiSse(await r3.text());
  assert.equal(wireLog[2].hasCont, true);
  assert.equal(p3.text, "Literal gdo\u200bcs kept, Google Sheet restored.");
});

test("cs=1 postToolIdleStall seeds continuation handle on streaming Gemini GenAI so Turn 2 hits delta cache with wireEscapeMask", async (t) => {
  const f = await fixture({ accountCount: 1 });
  t.after(f.close);
  f.store.updateSettings({ prefixCacheEnabled: true });
  f.app.provider.postToolIdleMs = 40;
  f.app.provider.postOutputIdleMs = 50;
  f.app.provider.postOutputToolIdleMs = 50;

  const wireLog = [];
  let turnNum = 0;
  f.app.provider.openTurn = (_token, opts) => {
    turnNum++;
    const n = turnNum;
    wireLog.push({ hasCont: Buffer.isBuffer(opts.continuation), text: opts.messages[0].content });
    let releaseStall = null;
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          yield { type: "headers", httpStatus: 200 };
          yield { type: "frame", bytes: contFrame("c_cs1_tool", `tok_${n}`) };
          if (n === 1) {
            yield {
              type: "frame",
              bytes: responseFrame(
                'Checking Google Sh\u200beet.\n```tool_call\n{"name":"read_file","arguments":{"path":"spec.txt"}}\n```',
                { convId: "c_cs1_tool", completed: false },
              ),
            };
            // Stall indefinitely at cs=1 (never emit completed:true or end) until postToolIdleMs cancels.
            await new Promise((resolve) => { releaseStall = resolve; });
            return;
          }
          yield {
            type: "frame",
            bytes: responseFrame("Delta reply after cs=1 tool seed: Google Sh\u200beet ok.", { convId: "c_cs1_tool", completed: true }),
          };
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() { releaseStall?.(); },
    };
  };

  const parseGeminiSse = (body) => {
    let text = "";
    const calls = [];
    for (const line of body.split("\n")) {
      if (!line.startsWith("data: ")) continue;
      const obj = JSON.parse(line.slice(6));
      for (const p of obj?.candidates?.[0]?.content?.parts || []) {
        if (typeof p.text === "string") text += p.text;
        if (p.functionCall) calls.push(p.functionCall);
      }
    }
    return { text, calls };
  };

  const geminiTools = [{
    functionDeclarations: [{
      name: "read_file",
      description: "Read file",
      parameters: { type: "OBJECT", properties: { path: { type: "STRING" } }, required: ["path"] },
    }],
  }];

  // Turn 1: stalls at cs=1 after tool_call -> delivered via interrupt() AND seeds 1014!
  const r1 = await f.api("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    method: "POST",
    body: {
      tools: geminiTools,
      contents: [{ role: "user", parts: [{ text: "Inspect Google Sheet and read spec.txt" }] }],
    },
  });
  assert.equal(r1.status, 200);
  assert.equal(r1.headers.get("x-gemini-prefix-cache"), "seed");
  const p1 = parseGeminiSse(await r1.text());
  assert.equal(p1.text.trim(), "Checking Google Sheet.");
  assert.equal(p1.calls.length, 1);
  assert.deepEqual(p1.calls[0].args, { path: "spec.txt" });
  assert.equal(f.app.overview().prefixCache.entries, 1);

  // Turn 2: replays tool call + functionResponse -> MUST HIT delta cache & inherit wireEscapeMask!
  const r2 = await f.api("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    method: "POST",
    body: {
      tools: geminiTools,
      contents: [
        { role: "user", parts: [{ text: "Inspect Google Sheet and read spec.txt" }] },
        {
          role: "model",
          parts: [
            { text: "Checking Google Sheet." },
            { functionCall: { name: "read_file", args: { path: "spec.txt" } } },
          ],
        },
        { role: "user", parts: [{ functionResponse: { name: "read_file", response: { content: "SPEC_BODY" } } }] },
      ],
    },
  });
  assert.equal(r2.status, 200);
  assert.equal(r2.headers.get("x-gemini-prefix-cache"), "hit");
  const p2 = parseGeminiSse(await r2.text());
  assert.equal(p2.text, "Delta reply after cs=1 tool seed: Google Sheet ok.");
  assert.equal(p2.text.includes("\u200b"), false);
  assert.deepEqual(wireLog.map((x) => x.hasCont), [false, true]);
  assert.equal(wireLog[1].text.includes("Inspect Google"), false);
  assert.equal(f.app.overview().requests[0].continued, true);
});

test("cs=1 postOutputIdleStall seeds and commits continuation handle across both seed AND delta turns", async (t) => {
  const f = await fixture({ accountCount: 1 });
  t.after(f.close);
  f.store.updateSettings({ prefixCacheEnabled: true });
  f.app.provider.postToolIdleMs = 40;
  f.app.provider.postOutputIdleMs = 50;
  f.app.provider.postOutputToolIdleMs = 50;

  const wireLog = [];
  let turnNum = 0;
  f.app.provider.openTurn = (_token, opts) => {
    turnNum++;
    const n = turnNum;
    wireLog.push({ hasCont: Buffer.isBuffer(opts.continuation), text: opts.messages[0].content });
    let releaseStall = null;
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          yield { type: "headers", httpStatus: 200 };
          yield { type: "frame", bytes: contFrame("c_cs1_text", `tok_${n}`) };
          if (n === 1) {
            yield { type: "frame", bytes: responseFrame("Turn 1 complete text stalled at cs=1.", { convId: "c_cs1_text", completed: false }) };
            await new Promise((resolve) => { releaseStall = resolve; });
            return;
          }
          if (n === 2) {
            yield { type: "frame", bytes: responseFrame("Turn 2 delta text also stalled at cs=1.", { convId: "c_cs1_text", completed: false }) };
            await new Promise((resolve) => { releaseStall = resolve; });
            return;
          }
          yield { type: "frame", bytes: responseFrame("Turn 3 clean cs=2 hit.", { convId: "c_cs1_text", completed: true }) };
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() { releaseStall?.(); },
    };
  };

  // Turn 1: cs=1 postOutputIdleStall -> seeds 1014
  const r1 = await f.api("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    method: "POST",
    body: { contents: [{ role: "user", parts: [{ text: "Initial long prompt " + "X".repeat(300) }] }] },
  });
  assert.equal(r1.status, 200);
  assert.equal(r1.headers.get("x-gemini-prefix-cache"), "seed");
  await r1.text();
  assert.equal(f.app.overview().prefixCache.entries, 1);

  // Turn 2: delta HIT that ALSO stalls at cs=1 postOutputIdleStall -> commits lease & records continued:true!
  const r2 = await f.api("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    method: "POST",
    body: {
      contents: [
        { role: "user", parts: [{ text: "Initial long prompt " + "X".repeat(300) }] },
        { role: "model", parts: [{ text: "Turn 1 complete text stalled at cs=1." }] },
        { role: "user", parts: [{ text: "Second question" }] },
      ],
    },
  });
  assert.equal(r2.status, 200);
  assert.equal(r2.headers.get("x-gemini-prefix-cache"), "hit");
  await r2.text();
  assert.equal(f.app.overview().requests[0].continued, true);
  assert.equal(f.app.overview().requests[0].prefixCache, "hit");
  assert.equal(f.app.overview().prefixCache.hits, 1);

  // Turn 3: delta HIT cleanly off the Turn 2 committed cursor!
  const r3 = await f.api("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    method: "POST",
    body: {
      contents: [
        { role: "user", parts: [{ text: "Initial long prompt " + "X".repeat(300) }] },
        { role: "model", parts: [{ text: "Turn 1 complete text stalled at cs=1." }] },
        { role: "user", parts: [{ text: "Second question" }] },
        { role: "model", parts: [{ text: "Turn 2 delta text also stalled at cs=1." }] },
        { role: "user", parts: [{ text: "Third question" }] },
      ],
    },
  });
  assert.equal(r3.status, 200);
  assert.equal(r3.headers.get("x-gemini-prefix-cache"), "hit");
  const body3 = await r3.text();
  assert.ok(body3.includes("Turn 3 clean cs=2 hit."));
  assert.deepEqual(wireLog.map((x) => x.hasCont), [false, true, true]);
  assert.equal(f.app.overview().prefixCache.hits, 2);
});

test("cs=1 postOutputIdleStall and postToolIdleStall seed continuation handles on unary :generateContent, buffered Chat, and non-incremental provider turns", async (t) => {
  const f = await fixture({ accountCount: 1 });
  t.after(f.close);
  f.store.updateSettings({ prefixCacheEnabled: true });
  f.app.provider.postToolIdleMs = 40;
  f.app.provider.postOutputIdleMs = 50;
  f.app.provider.postOutputToolIdleMs = 50;

  let turnNum = 0;
  const seenCont = [];
  f.app.provider.openTurn = (_token, opts) => {
    turnNum++;
    const n = turnNum;
    seenCont.push(Buffer.isBuffer(opts.continuation));
    let releaseStall = null;
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          const convId = n <= 2 ? "c_unary_gemini" : n <= 4 ? "c_buffered_chat" : "c_noninc_direct";
          yield { type: "frame", bytes: contFrame(convId, `tok_${n}`) };
          if (n === 1) {
            yield { type: "frame", bytes: responseFrame("Unary Gemini cs=1 reply.", { convId, completed: false }) };
            await new Promise((resolve) => { releaseStall = resolve; });
            return;
          }
          if (n === 2) {
            yield { type: "frame", bytes: responseFrame("Unary Gemini Turn 2 hit.", { convId, completed: true }) };
            yield { type: "end", httpStatus: 200, grpcStatus: 0 };
            return;
          }
          if (n === 3) {
            yield {
              type: "frame",
              bytes: responseFrame('```tool_call\n{"name":"read_file","arguments":{"path":"notes.txt"}}\n```', { convId, completed: false }),
            };
            await new Promise((resolve) => { releaseStall = resolve; });
            return;
          }
          if (n === 4) {
            yield { type: "frame", bytes: responseFrame("Buffered Chat Turn 2 hit.", { convId, completed: true }) };
            yield { type: "end", httpStatus: 200, grpcStatus: 0 };
            return;
          }
          // n === 5: direct non-incremental runTurn (incrementalOutput: false) with wire escape trigger
          yield { type: "frame", bytes: responseFrame("Non-incremental Google Sh\u200beet cs=1 answer.", { convId, completed: false }) };
          await new Promise((resolve) => { releaseStall = resolve; });
        },
      },
      cancel() { releaseStall?.(); },
    };
  };

  // 1) Unary :generateContent cs=1 postOutputIdleStall seed -> Turn 2 hit
  const u1 = await f.api("/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    body: { contents: [{ role: "user", parts: [{ text: "Unary prompt A" }] }] },
  });
  assert.equal(u1.status, 200);
  assert.equal(u1.headers.get("x-gemini-prefix-cache"), "seed");
  assert.equal((await u1.json()).candidates[0].content.parts[0].text, "Unary Gemini cs=1 reply.");

  const u2 = await f.api("/v1beta/models/gemini-neon:generateContent", {
    method: "POST",
    body: {
      contents: [
        { role: "user", parts: [{ text: "Unary prompt A" }] },
        { role: "model", parts: [{ text: "Unary Gemini cs=1 reply." }] },
        { role: "user", parts: [{ text: "Unary follow-up" }] },
      ],
    },
  });
  assert.equal(u2.status, 200);
  assert.equal(u2.headers.get("x-gemini-prefix-cache"), "hit");
  assert.equal((await u2.json()).candidates[0].content.parts[0].text, "Unary Gemini Turn 2 hit.");

  // 2) Buffered Chat (stream: false) cs=1 postToolIdleStall seed -> Turn 2 hit
  const chatTools = [{
    type: "function",
    function: {
      name: "read_file",
      parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
    },
  }];
  const c1 = await sendChat(f, {
    model: "gemini-neon",
    stream: false,
    tools: chatTools,
    messages: [{ role: "user", content: "Read notes.txt" }],
  });
  assert.equal(c1.status, 200);
  assert.equal(c1.headers.get("x-gemini-prefix-cache"), "seed");
  const cj1 = await c1.json();
  const call1 = cj1.choices[0].message.tool_calls[0];
  assert.equal(call1.function.name, "read_file");

  const c2 = await sendChat(f, {
    model: "gemini-neon",
    stream: false,
    tools: chatTools,
    messages: [
      { role: "user", content: "Read notes.txt" },
      { role: "assistant", content: null, tool_calls: [call1] },
      { role: "tool", tool_call_id: call1.id, content: "NOTES_BODY" },
    ],
  });
  assert.equal(c2.status, 200);
  assert.equal(c2.headers.get("x-gemini-prefix-cache"), "hit");
  assert.equal((await c2.json()).choices[0].message.content, "Buffered Chat Turn 2 hit.");
  assert.deepEqual(seenCont, [false, true, false, true]);

  // 3) Direct non-incremental provider.runTurn (incrementalOutput: false) attaches continuationHandle on cs=1
  const delivered = [];
  let directErr = null;
  try {
    await f.app.provider.runTurn(
      "acc-0",
      { model: "gemini-neon", messages: [{ role: "user", content: "Check Google Sheet" }] },
      (ev) => { delivered.push(ev); },
      { incrementalOutput: false, captureContinuation: true },
    );
  } catch (err) {
    directErr = err;
  }
  assert.equal(directErr?.code, "NATIVE_TURN_TIMEOUT");
  assert.equal(directErr?.postOutputIdleStall, true);
  assert.equal(directErr?.partialResult?.content, "Non-incremental Google Sheet cs=1 answer.");
  assert.equal(directErr?.partialResult?.continuationHandle?.conversationId, "c_noninc_direct");
  assert.ok(Buffer.isBuffer(directErr?.partialResult?.continuationHandle?.bytes));
  assert.ok((directErr?.partialResult?.continuationHandle?.wireEscapeMask ?? 0) > 0);
  assert.ok(delivered.some((ev) => ev.content === "Non-incremental Google Sheet cs=1 answer."));
});

test("non-cs=1 failures (NATIVE_STREAM_RESET, convIdConflict, parallel_tool_calls violation) never seed or commit continuation handles", async (t) => {
  const f = await fixture({ accountCount: 1 });
  t.after(f.close);
  f.store.updateSettings({ prefixCacheEnabled: true });
  f.app.provider.postToolIdleMs = 40;
  f.app.provider.postOutputIdleMs = 50;
  f.app.provider.postOutputToolIdleMs = 50;

  let scenario = "stream_reset_seed";
  f.app.provider.openTurn = (_token, _opts) => {
    const mode = scenario;
    let releaseStall = null;
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          yield { type: "headers", httpStatus: 200 };
          if (mode === "stream_reset_seed") {
            yield { type: "frame", bytes: contFrame("c_reset_seed", "tok_1") };
            yield { type: "frame", bytes: responseFrame("P".repeat(2500), { convId: "c_reset_seed", completed: false }) };
            throw Object.assign(new Error("reset"), { code: "NATIVE_STREAM_RESET", status: 502 });
          }
          if (mode === "conv_conflict") {
            yield { type: "frame", bytes: contFrame("c_conflict_a", "tok_1") };
            yield { type: "frame", bytes: responseFrame("Conflicting conv id text.", { convId: "c_conflict_b", completed: false }) };
            await new Promise((resolve) => { releaseStall = resolve; });
            return;
          }
          if (mode === "parallel_violation") {
            yield { type: "frame", bytes: contFrame("c_par", "tok_1") };
            yield {
              type: "frame",
              bytes: responseFrame(
                '```tool_call\n{"name":"read_file","arguments":{"path":"a"}}\n```\n```tool_call\n{"name":"read_file","arguments":{"path":"b"}}\n```',
                { convId: "c_par", completed: false },
              ),
            };
            await new Promise((resolve) => { releaseStall = resolve; });
            return;
          }
          if (mode === "clean_seed") {
            yield { type: "frame", bytes: contFrame("c_delta_reset", "tok_1") };
            yield { type: "frame", bytes: responseFrame("Clean seed answer.", { convId: "c_delta_reset", completed: true }) };
            yield { type: "end", httpStatus: 200, grpcStatus: 0 };
            return;
          }
          if (mode === "stream_reset_delta") {
            yield { type: "frame", bytes: contFrame("c_delta_reset", "tok_2") };
            yield { type: "frame", bytes: responseFrame("D".repeat(2500), { convId: "c_delta_reset", completed: false }) };
            throw Object.assign(new Error("reset"), { code: "NATIVE_STREAM_RESET", status: 502 });
          }
          yield { type: "frame", bytes: contFrame("c_after_miss", "tok_3") };
          yield { type: "frame", bytes: responseFrame("After invalidation.", { convId: "c_after_miss", completed: true }) };
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() { releaseStall?.(); },
    };
  };

  // 1) Transport drop (NATIVE_STREAM_RESET) after 2.5KB partial output -> delivered as incomplete 200, MUST NOT seed!
  const rReset = await f.api("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    method: "POST",
    body: { contents: [{ role: "user", parts: [{ text: "Reset test" }] }] },
  });
  assert.equal(rReset.status, 200);
  await rReset.text();
  assert.equal(f.app.overview().prefixCache.entries, 0);

  // 2) convId mismatch between 1014 and 1003 on cs=1 stall -> MUST NOT seed!
  scenario = "conv_conflict";
  const rConflict = await f.api("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    method: "POST",
    body: { contents: [{ role: "user", parts: [{ text: "Conflict test" }] }] },
  });
  assert.equal(rConflict.status, 200);
  await rConflict.text();
  assert.equal(f.app.overview().prefixCache.entries, 0);

  // 3) parallel_tool_calls: false with 2 emitted tool calls on cs=1 stall -> only 1 call delivered, MUST NOT seed!
  scenario = "parallel_violation";
  const rPar = await sendChat(f, {
    model: "gemini-neon",
    stream: true,
    parallel_tool_calls: false,
    tools: [{
      type: "function",
      function: {
        name: "read_file",
        parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
      },
    }],
    messages: [{ role: "user", content: "Read both files" }],
  });
  assert.equal(rPar.status, 200);
  await rPar.text();
  assert.equal(f.app.overview().prefixCache.entries, 0);

  // 4) Seed cleanly -> delta hits mid-stream NATIVE_STREAM_RESET -> lease MUST be invalidated (Turn 3 misses)!
  scenario = "clean_seed";
  const s1 = await f.api("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    method: "POST",
    body: { contents: [{ role: "user", parts: [{ text: "Delta reset seed" }] }] },
  });
  assert.equal(s1.status, 200);
  await s1.text();
  assert.equal(f.app.overview().prefixCache.entries, 1);

  scenario = "stream_reset_delta";
  const s2 = await f.api("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    method: "POST",
    body: {
      contents: [
        { role: "user", parts: [{ text: "Delta reset seed" }] },
        { role: "model", parts: [{ text: "Clean seed answer." }] },
        { role: "user", parts: [{ text: "Trigger reset on delta" }] },
      ],
    },
  });
  assert.equal(s2.status, 200);
  await s2.text();
  assert.equal(f.app.overview().prefixCache.entries, 0);

  scenario = "after_invalidation";
  const s3 = await f.api("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    method: "POST",
    body: {
      contents: [
        { role: "user", parts: [{ text: "Delta reset seed" }] },
        { role: "model", parts: [{ text: "Clean seed answer." }] },
        { role: "user", parts: [{ text: "Trigger reset on delta" }] },
        { role: "model", parts: [{ text: "D".repeat(2500) }] },
        { role: "user", parts: [{ text: "Follow up after reset" }] },
      ],
    },
  });
  assert.equal(s3.status, 200);
  assert.equal(s3.headers.get("x-gemini-prefix-cache"), "miss");
  await s3.text();
});

test("postCompleteGraceMs (readExit=complete_grace) seeds and commits continuation handle and records safe readExit/prefixCacheWriteStatus telemetry", async (t) => {
  const f = await fixture({ accountCount: 1 });
  t.after(f.close);
  f.store.updateSettings({ prefixCacheEnabled: true });
  f.app.provider.postCompleteGraceMs = 40;

  let turnNum = 0;
  const seenCont = [];
  f.app.provider.openTurn = (_token, opts) => {
    turnNum++;
    const n = turnNum;
    seenCont.push(Buffer.isBuffer(opts.continuation));
    let releaseStall = null;
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          yield { type: "headers", httpStatus: 200 };
          yield { type: "frame", bytes: contFrame("c_grace_1", `tok_${n}`) };
          if (n === 1) {
            // completed: true (cs=2) without END_STREAM -> completes cleanly via postCompleteGraceMs
            yield { type: "frame", bytes: responseFrame("Complete grace seed reply.", { convId: "c_grace_1", completed: true }) };
            await new Promise((resolve) => { releaseStall = resolve; });
            return;
          }
          if (n === 2) {
            // Delta turn ALSO completes via postCompleteGraceMs -> commits lease!
            yield { type: "frame", bytes: responseFrame("Complete grace delta reply.", { convId: "c_grace_1", completed: true }) };
            await new Promise((resolve) => { releaseStall = resolve; });
            return;
          }
          yield { type: "frame", bytes: responseFrame("Turn 3 wire_end hit.", { convId: "c_grace_1", completed: true }) };
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() { releaseStall?.(); },
    };
  };

  // Turn 1: complete_grace -> seeds!
  const r1 = await f.api("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    method: "POST",
    body: { contents: [{ role: "user", parts: [{ text: "Large grace prompt" }] }] },
  });
  assert.equal(r1.status, 200);
  assert.equal(r1.headers.get("x-gemini-prefix-cache"), "seed");
  await r1.text();
  assert.equal(f.app.overview().prefixCache.entries, 1);
  assert.equal(f.app.overview().requests[0].nativeEvidence.readExit, "complete_grace");
  assert.equal(f.app.overview().requests[0].prefixCacheWriteStatus, "seeded");

  // Turn 2: delta HIT + complete_grace -> commits!
  const r2 = await f.api("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    method: "POST",
    body: {
      contents: [
        { role: "user", parts: [{ text: "Large grace prompt" }] },
        { role: "model", parts: [{ text: "Complete grace seed reply." }] },
        { role: "user", parts: [{ text: "Turn 2 follow-up" }] },
      ],
    },
  });
  assert.equal(r2.status, 200);
  assert.equal(r2.headers.get("x-gemini-prefix-cache"), "hit");
  await r2.text();
  assert.equal(f.app.overview().requests[0].nativeEvidence.readExit, "complete_grace");
  assert.equal(f.app.overview().requests[0].prefixCacheWriteStatus, "committed");

  // Turn 3: delta HIT + wire_end!
  const r3 = await f.api("/v1beta/models/gemini-neon:streamGenerateContent?alt=sse", {
    method: "POST",
    body: {
      contents: [
        { role: "user", parts: [{ text: "Large grace prompt" }] },
        { role: "model", parts: [{ text: "Complete grace seed reply." }] },
        { role: "user", parts: [{ text: "Turn 2 follow-up" }] },
        { role: "model", parts: [{ text: "Complete grace delta reply." }] },
        { role: "user", parts: [{ text: "Turn 3 follow-up" }] },
      ],
    },
  });
  assert.equal(r3.status, 200);
  assert.equal(r3.headers.get("x-gemini-prefix-cache"), "hit");
  await r3.text();
  assert.equal(f.app.overview().requests[0].nativeEvidence.readExit, undefined);
  assert.equal(f.app.overview().requests[0].prefixCacheWriteStatus, "committed");
  assert.deepEqual(seenCont, [false, true, true]);
});

test("prefix-cache limit env parsers enforce exact inclusive ranges and fault codes", () => {
  const cases = [
    [parsePrefixCacheIdleTtlMsEnv, 60000, 604800000, 14400000, "INVALID_PREFIX_CACHE_IDLE_TTL_MS"],
    [parsePrefixCacheMaxAgeMsEnv, 60000, 2592000000, 43200000, "INVALID_PREFIX_CACHE_MAX_AGE_MS"],
    [parsePrefixCacheMaxTurnsEnv, 1, 4096, 512, "INVALID_PREFIX_CACHE_MAX_TURNS"],
    [parsePrefixCacheMaxEntriesEnv, 1, 4096, 128, "INVALID_PREFIX_CACHE_MAX_ENTRIES"],
    [parsePrefixCacheMaxEntriesPerOwnerEnv, 1, 1024, 32, "INVALID_PREFIX_CACHE_MAX_ENTRIES_PER_OWNER"],
  ];
  for (const [parser, min, max, mid, code] of cases) {
    assert.equal(parser(undefined), undefined);
    assert.equal(parser(""), undefined);
    assert.equal(parser(String(min)), min);
    assert.equal(parser(String(max)), max);
    assert.equal(parser(String(mid)), mid);
    for (const bad of [
      String(min - 1),
      String(max + 1),
      "-1",
      "1.5",
      "1e5",
      ` ${min} `,
      "abc",
      "99999999999999999999999",
    ]) {
      assert.throws(() => parser(bad), { code }, `${code} should reject ${JSON.stringify(bad)}`);
    }
  }
});

test("StateStore & gateway-server enforce prefix-cache env/state precedence, legacy state compatibility, and cross-field startup validation", async (t) => {
  const mkDir = () => {
    const dir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), "g2a-pc-cfg-"));
    fs.chmodSync(dir, 0o700);
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    return dir;
  };

  // 1) Defaults and omitted keys in fresh state.json
  const dir1 = mkDir();
  const sDefault = new StateStore({ directory: dir1 });
  assert.equal(sDefault.settings().prefixCacheIdleTtlMs, 14400000);
  assert.equal(sDefault.settings().prefixCacheMaxAgeMs, 43200000);
  assert.equal(sDefault.settings().prefixCacheMaxTurns, 512);
  assert.equal(sDefault.settings().prefixCacheMaxEntries, 128);
  assert.equal(sDefault.settings().prefixCacheMaxEntriesPerOwner, 32);
  for (const key of [
    "prefixCacheIdleTtlMs",
    "prefixCacheMaxAgeMs",
    "prefixCacheMaxTurns",
    "prefixCacheMaxEntries",
    "prefixCacheMaxEntriesPerOwner",
  ]) {
    assert.equal(Object.hasOwn(sDefault.data.settings, key), false, `fresh state must omit ${key}`);
  }

  // 2) Live env defaults take precedence over built-in defaults without mutating disk,
  //    and saved state.json overrides take precedence over env defaults.
  const sEnv1 = new StateStore({
    directory: dir1,
    prefixCacheIdleTtlMsDefault: 600000,
    prefixCacheMaxAgeMsDefault: 3600000,
    prefixCacheMaxTurnsDefault: 64,
    prefixCacheMaxEntriesDefault: 48,
    prefixCacheMaxEntriesPerOwnerDefault: 12,
  });
  assert.equal(sEnv1.settings().prefixCacheIdleTtlMs, 600000);
  assert.equal(sEnv1.settings().prefixCacheMaxAgeMs, 3600000);
  assert.equal(sEnv1.settings().prefixCacheMaxTurns, 64);
  assert.equal(sEnv1.settings().prefixCacheMaxEntries, 48);
  assert.equal(sEnv1.settings().prefixCacheMaxEntriesPerOwner, 12);
  const rawDisk = JSON.parse(fs.readFileSync(path.join(dir1, "state.json"), "utf8"));
  assert.equal(Object.hasOwn(rawDisk.settings, "prefixCacheIdleTtlMs"), false);
  assert.equal(Object.hasOwn(rawDisk.settings, "prefixCacheMaxEntries"), false);

  // Changing env defaults before any persisted override immediately updates effective settings.
  const sEnv2 = new StateStore({
    directory: dir1,
    prefixCacheIdleTtlMsDefault: 900000,
    prefixCacheMaxAgeMsDefault: 7200000,
    prefixCacheMaxTurnsDefault: 96,
    prefixCacheMaxEntriesDefault: 64,
    prefixCacheMaxEntriesPerOwnerDefault: 16,
  });
  assert.equal(sEnv2.settings().prefixCacheIdleTtlMs, 900000);
  assert.equal(sEnv2.settings().prefixCacheMaxEntries, 64);

  // Persisted updateSettings override wins over env defaults on subsequent reload.
  sEnv2.updateSettings({
    prefixCacheIdleTtlMs: 300000,
    prefixCacheMaxEntries: 40,
    prefixCacheMaxEntriesPerOwner: 10,
  });
  const sReloaded = new StateStore({
    directory: dir1,
    prefixCacheIdleTtlMsDefault: 900000,
    prefixCacheMaxAgeMsDefault: 7200000,
    prefixCacheMaxTurnsDefault: 96,
    prefixCacheMaxEntriesDefault: 64,
    prefixCacheMaxEntriesPerOwnerDefault: 16,
  });
  assert.equal(sReloaded.settings().prefixCacheIdleTtlMs, 300000);
  assert.equal(sReloaded.settings().prefixCacheMaxAgeMs, 7200000);
  assert.equal(sReloaded.settings().prefixCacheMaxTurns, 96);
  assert.equal(sReloaded.settings().prefixCacheMaxEntries, 40);
  assert.equal(sReloaded.settings().prefixCacheMaxEntriesPerOwner, 10);

  // 3) Legacy state.json without the 5 prefixCache* keys loads cleanly and inherits env -> default.
  const dirLegacy = mkDir();
  fs.writeFileSync(
    path.join(dirLegacy, "state.json"),
    JSON.stringify({
      version: 1,
      admin: null,
      settings: { host: "127.0.0.1", port: 18989, timeoutMs: 180000 },
      accounts: [],
      keys: [],
      profile: null,
    }),
    { mode: 0o600 },
  );
  const sLegacy = new StateStore({
    directory: dirLegacy,
    prefixCacheIdleTtlMsDefault: 120000,
    prefixCacheMaxTurnsDefault: 42,
  });
  assert.equal(sLegacy.settings().prefixCacheIdleTtlMs, 120000);
  assert.equal(sLegacy.settings().prefixCacheMaxAgeMs, 43200000);
  assert.equal(sLegacy.settings().prefixCacheMaxTurns, 42);
  assert.equal(sLegacy.settings().prefixCacheMaxEntries, 128);
  assert.equal(sLegacy.settings().prefixCacheMaxEntriesPerOwner, 32);

  // 4) Single-side updateSettings() paired with env defaults persists self-consistent state.json
  //    across all 4 directions so CLI/no-env reloads (createIfMissing: false) succeed, while
  //    non-conflicting single-side updates keep omitting the untouched key.
  for (const [envOpts, patch, expectedPair] of [
    [
      { prefixCacheIdleTtlMsDefault: 1800000 },
      { prefixCacheMaxAgeMs: 3600000 },
      { prefixCacheIdleTtlMs: 1800000, prefixCacheMaxAgeMs: 3600000 },
    ],
    [
      { prefixCacheMaxAgeMsDefault: 172800000 },
      { prefixCacheIdleTtlMs: 86400000 },
      { prefixCacheIdleTtlMs: 86400000, prefixCacheMaxAgeMs: 172800000 },
    ],
    [
      { prefixCacheMaxEntriesPerOwnerDefault: 8 },
      { prefixCacheMaxEntries: 16 },
      { prefixCacheMaxEntriesPerOwner: 8, prefixCacheMaxEntries: 16 },
    ],
    [
      { prefixCacheMaxEntriesDefault: 256 },
      { prefixCacheMaxEntriesPerOwner: 160 },
      { prefixCacheMaxEntriesPerOwner: 160, prefixCacheMaxEntries: 256 },
    ],
  ]) {
    const d = mkDir();
    const s = new StateStore({ directory: d, ...envOpts });
    s.updateSettings(patch);
    const sWithEnv = new StateStore({ directory: d, ...envOpts });
    const sNoEnvCli = new StateStore({ directory: d, createIfMissing: false });
    for (const [k, v] of Object.entries(expectedPair)) {
      assert.equal(sWithEnv.settings()[k], v);
      assert.equal(sNoEnvCli.settings()[k], v);
      assert.equal(Object.hasOwn(sNoEnvCli.data.settings, k), true);
    }
  }
  // Non-conflicting single-side updates must still omit the untouched key so live env defaults apply.
  {
    const d = mkDir();
    const s = new StateStore({
      directory: d,
      prefixCacheIdleTtlMsDefault: 1800000,
      prefixCacheMaxEntriesDefault: 256,
    });
    s.updateSettings({ prefixCacheMaxAgeMs: 86400000, prefixCacheMaxEntriesPerOwner: 64 });
    assert.equal(Object.hasOwn(s.data.settings, "prefixCacheIdleTtlMs"), false);
    assert.equal(Object.hasOwn(s.data.settings, "prefixCacheMaxEntries"), false);
    const sNoEnv = new StateStore({ directory: d, createIfMissing: false });
    assert.equal(sNoEnv.settings().prefixCacheIdleTtlMs, 14400000);
    assert.equal(sNoEnv.settings().prefixCacheMaxAgeMs, 86400000);
    assert.equal(sNoEnv.settings().prefixCacheMaxEntries, 128);
    assert.equal(sNoEnv.settings().prefixCacheMaxEntriesPerOwner, 64);
  }

  // 4b) Fresh empty directory rejects single-side env default conflicting with built-in defaults
  //     in StateStore constructor without writing state.json.
  for (const invalidSingleEnv of [
    { prefixCacheIdleTtlMsDefault: 86400000 },
    { prefixCacheMaxAgeMsDefault: 3600000 },
    { prefixCacheMaxEntriesDefault: 16 },
    { prefixCacheMaxEntriesPerOwnerDefault: 200 },
  ]) {
    const emptyDir = mkDir();
    assert.throws(() => new StateStore({ directory: emptyDir, ...invalidSingleEnv }), {
      code: "INVALID_SETTINGS",
    });
    assert.equal(fs.existsSync(path.join(emptyDir, "state.json")), false);
  }

  // 4c) Existing state.json with raised prefixCacheMaxAgeMs allows higher GATEWAY_PREFIX_CACHE_IDLE_TTL_MS
  //     even when GATEWAY_PREFIX_CACHE_MAX_AGE_MS is unset.
  const dirHighMaxAge = mkDir();
  const sSeedMaxAge = new StateStore({ directory: dirHighMaxAge });
  sSeedMaxAge.updateSettings({ prefixCacheMaxAgeMs: 172800000 });
  const sHighIdle = new StateStore({
    directory: dirHighMaxAge,
    prefixCacheIdleTtlMsDefault: 86400000,
  });
  assert.equal(sHighIdle.settings().prefixCacheIdleTtlMs, 86400000);
  assert.equal(sHighIdle.settings().prefixCacheMaxAgeMs, 172800000);

  // 5) StateStore constructor validation: out-of-range + conflicting env pairs + equality boundary.
  assert.throws(() => new StateStore({ directory: mkDir(), prefixCacheIdleTtlMsDefault: 59999 }), {
    code: "INVALID_PREFIX_CACHE_IDLE_TTL_MS",
  });
  assert.throws(() => new StateStore({ directory: mkDir(), prefixCacheMaxAgeMsDefault: 2592000001 }), {
    code: "INVALID_PREFIX_CACHE_MAX_AGE_MS",
  });
  assert.throws(() => new StateStore({ directory: mkDir(), prefixCacheMaxTurnsDefault: 0 }), {
    code: "INVALID_PREFIX_CACHE_MAX_TURNS",
  });
  assert.throws(() => new StateStore({ directory: mkDir(), prefixCacheMaxEntriesDefault: 4097 }), {
    code: "INVALID_PREFIX_CACHE_MAX_ENTRIES",
  });
  assert.throws(() => new StateStore({ directory: mkDir(), prefixCacheMaxEntriesPerOwnerDefault: 1025 }), {
    code: "INVALID_PREFIX_CACHE_MAX_ENTRIES_PER_OWNER",
  });
  assert.throws(
    () =>
      new StateStore({
        directory: mkDir(),
        prefixCacheIdleTtlMsDefault: 7200000,
        prefixCacheMaxAgeMsDefault: 3600000,
      }),
    { code: "INVALID_PREFIX_CACHE_IDLE_TTL_MS" },
  );
  assert.throws(
    () =>
      new StateStore({
        directory: mkDir(),
        prefixCacheMaxEntriesPerOwnerDefault: 64,
        prefixCacheMaxEntriesDefault: 32,
      }),
    { code: "INVALID_PREFIX_CACHE_MAX_ENTRIES_PER_OWNER" },
  );
  const sEqual = new StateStore({
    directory: mkDir(),
    prefixCacheIdleTtlMsDefault: 60000,
    prefixCacheMaxAgeMsDefault: 60000,
    prefixCacheMaxEntriesDefault: 1,
    prefixCacheMaxEntriesPerOwnerDefault: 1,
  });
  assert.equal(sEqual.settings().prefixCacheIdleTtlMs, 60000);
  assert.equal(sEqual.settings().prefixCacheMaxEntries, 1);

  // 6) validateSettings cross-field checks (!partial vs partial)
  assert.throws(() => validateSettings({ ...defaults, prefixCacheIdleTtlMs: 86400000 }), {
    code: "INVALID_SETTINGS",
  });
  assert.throws(() => validateSettings({ ...defaults, prefixCacheMaxEntries: 16 }), {
    code: "INVALID_SETTINGS",
  });
  assert.throws(
    () => validateSettings({ prefixCacheIdleTtlMs: 7200000, prefixCacheMaxAgeMs: 3600000 }, { partial: true }),
    { code: "INVALID_SETTINGS" },
  );
  assert.throws(
    () => validateSettings({ prefixCacheMaxEntriesPerOwner: 64, prefixCacheMaxEntries: 32 }, { partial: true }),
    { code: "INVALID_SETTINGS" },
  );
  assert.doesNotThrow(() => validateSettings({ prefixCacheIdleTtlMs: 86400000 }, { partial: true }));
  assert.doesNotThrow(() => validateSettings({ prefixCacheMaxEntries: 16 }, { partial: true }));

  // 7) createGateway initializes ContinuationCache with store.settings() env defaults.
  const appFromEnv = createGateway({ store: sEnv1 });
  t.after(() => appFromEnv.close());
  assert.equal(appFromEnv.overview().prefixCache.maxEntries, 48);

  // 8) Real src/gateway-server.mjs startup env var wiring & cross-field rejection.
  const launchGateway = async (dir, overrides = {}) => {
    const env = { ...process.env };
    for (const name of Object.keys(env)) {
      if (name.startsWith("GATEWAY_") || name === "PORT") delete env[name];
    }
    const envDir = mkDir();
    const envFile = path.join(envDir, ".env");
    fs.writeFileSync(envFile, "# synthetic\n", { mode: 0o600 });
    const child = spawn(process.execPath, ["src/gateway-server.mjs"], {
      env: {
        ...env,
        GATEWAY_DATA_DIR: dir,
        GATEWAY_ENV_FILE: envFile,
        GATEWAY_ADMIN_PASSWORD: "synthetic-prefix-cache-pw",
        PORT: "0",
        ...overrides,
      },
      stdio: ["ignore", "pipe", "pipe"],
    });
    let output = "";
    let errors = "";
    child.stdout.on("data", (c) => { output += c; });
    child.stderr.on("data", (c) => { errors += c; });
    const exited = once(child, "exit");
    t.after(async () => {
      if (child.exitCode === null && child.signalCode === null) {
        child.kill("SIGTERM");
        await exited;
      }
    });
    const until = Date.now() + 10000;
    while (!output.includes("\n") && child.exitCode === null && Date.now() < until) {
      await new Promise((r) => setTimeout(r, 20));
    }
    return {
      child,
      exited,
      errors,
      event: output ? JSON.parse(output.split("\n")[0]) : null,
    };
  };

  for (const [overrides, expectedCode] of [
    [{ GATEWAY_PREFIX_CACHE_IDLE_TTL_MS: "1000" }, "INVALID_PREFIX_CACHE_IDLE_TTL_MS"],
    [{ GATEWAY_PREFIX_CACHE_MAX_AGE_MS: "bad" }, "INVALID_PREFIX_CACHE_MAX_AGE_MS"],
    [{ GATEWAY_PREFIX_CACHE_MAX_TURNS: "5000" }, "INVALID_PREFIX_CACHE_MAX_TURNS"],
    [{ GATEWAY_PREFIX_CACHE_MAX_ENTRIES: "0" }, "INVALID_PREFIX_CACHE_MAX_ENTRIES"],
    [{ GATEWAY_PREFIX_CACHE_MAX_ENTRIES_PER_OWNER: "2000" }, "INVALID_PREFIX_CACHE_MAX_ENTRIES_PER_OWNER"],
    [
      { GATEWAY_PREFIX_CACHE_IDLE_TTL_MS: "7200000", GATEWAY_PREFIX_CACHE_MAX_AGE_MS: "3600000" },
      "INVALID_PREFIX_CACHE_IDLE_TTL_MS",
    ],
    [
      { GATEWAY_PREFIX_CACHE_MAX_ENTRIES_PER_OWNER: "64", GATEWAY_PREFIX_CACHE_MAX_ENTRIES: "32" },
      "INVALID_PREFIX_CACHE_MAX_ENTRIES_PER_OWNER",
    ],
    // Single env default conflicting with built-in default pair caught by startup validateSettings(settings).
    [{ GATEWAY_PREFIX_CACHE_IDLE_TTL_MS: "86400000" }, "INVALID_SETTINGS"],
    [{ GATEWAY_PREFIX_CACHE_MAX_ENTRIES: "16" }, "INVALID_SETTINGS"],
  ]) {
    const d = mkDir();
    const failed = await launchGateway(d, overrides);
    assert.equal((await failed.exited)[0], 1);
    assert.equal(JSON.parse(failed.errors.trim()).code, expectedCode);
    assert.equal(fs.existsSync(path.join(d, "runtime.lock")), false);
  }

  // Valid startup env vars wire all 5 limits into runtime without persisting them to state.json.
  const okDir = mkDir();
  const running = await launchGateway(okDir, {
    GATEWAY_PREFIX_CACHE: "1",
    GATEWAY_PREFIX_CACHE_IDLE_TTL_MS: "600000",
    GATEWAY_PREFIX_CACHE_MAX_AGE_MS: "1800000",
    GATEWAY_PREFIX_CACHE_MAX_TURNS: "64",
    GATEWAY_PREFIX_CACHE_MAX_ENTRIES: "24",
    GATEWAY_PREFIX_CACHE_MAX_ENTRIES_PER_OWNER: "8",
  });
  assert.equal(running.event?.event, "gateway.started");
  const loginRes = await fetch(running.event.origin + "/admin/api/login", {
    method: "POST",
    headers: { Origin: running.event.origin, "Content-Type": "application/json" },
    body: JSON.stringify({ password: "synthetic-prefix-cache-pw" }),
  });
  const cookie = loginRes.headers.get("set-cookie")?.split(";")[0];
  const overviewRes = await fetch(running.event.origin + "/admin/api/overview", {
    headers: { Cookie: cookie, Origin: running.event.origin },
  });
  assert.equal(overviewRes.status, 200);
  const ov = await overviewRes.json();
  assert.equal(ov.prefixCache.enabled, true);
  assert.equal(ov.prefixCache.maxEntries, 24);
  assert.equal(ov.settings.prefixCacheIdleTtlMs, 600000);
  assert.equal(ov.settings.prefixCacheMaxAgeMs, 1800000);
  assert.equal(ov.settings.prefixCacheMaxTurns, 64);
  assert.equal(ov.settings.prefixCacheMaxEntries, 24);
  assert.equal(ov.settings.prefixCacheMaxEntriesPerOwner, 8);
  const persisted = JSON.parse(fs.readFileSync(path.join(okDir, "state.json"), "utf8"));
  assert.equal(Object.hasOwn(persisted.settings, "prefixCacheMaxEntries"), false);
  running.child.kill("SIGTERM");
  assert.deepEqual(await running.exited, [0, null]);

  // Existing state.json { prefixCacheMaxAgeMs: 172800000 } + env GATEWAY_PREFIX_CACHE_IDLE_TTL_MS=86400000
  // (with GATEWAY_PREFIX_CACHE_MAX_AGE_MS unset) starts cleanly in real gateway-server.mjs!
  const runningPaired = await launchGateway(dirHighMaxAge, {
    GATEWAY_PREFIX_CACHE_IDLE_TTL_MS: "86400000",
  });
  assert.equal(runningPaired.event?.event, "gateway.started");
  const pairedLogin = await fetch(runningPaired.event.origin + "/admin/api/login", {
    method: "POST",
    headers: { Origin: runningPaired.event.origin, "Content-Type": "application/json" },
    body: JSON.stringify({ password: "synthetic-prefix-cache-pw" }),
  });
  const pairedCookie = pairedLogin.headers.get("set-cookie")?.split(";")[0];
  const pairedSettings = await (
    await fetch(runningPaired.event.origin + "/admin/api/settings", {
      headers: { Cookie: pairedCookie, Origin: runningPaired.event.origin },
    })
  ).json();
  assert.equal(pairedSettings.prefixCacheIdleTtlMs, 86400000);
  assert.equal(pairedSettings.prefixCacheMaxAgeMs, 172800000);
  runningPaired.child.kill("SIGTERM");
  assert.deepEqual(await runningPaired.exited, [0, null]);
});

test("ContinuationCache.reconfigure() hot-shrinks non-destructively without bumping epoch, preserves valid + leased entries, and evicts expired/excess idle entries", () => {
  let now = 1_000_000;
  const cache = new ContinuationCache({
    maxEntries: 10,
    maxEntriesPerOwner: 5,
    idleTtlMs: 100_000,
    maxAgeMs: 500_000,
    maxTurnsPerConversation: 10,
    now: () => now,
  });

  const avail = new Set(["acc-1"]);
  const e0 = cache.epoch;
  const seed = (owner, hash, convId) =>
    assert.equal(
      cache.commitSeed({
        owner,
        partition: "",
        accountId: "acc-1",
        nextPrefixHash: hash,
        contBytes: Buffer.from(`tok_${hash}`),
        convId,
        enabledEpoch: e0,
      }),
      true,
    );

  // t=1_000_000: seed k1_old (will expire via idleTtlMs) and k1_aged_turns (will advance to 2 turns)
  seed("k1", "k1_old", "c_k1_old");
  seed("k1", "k1_turns", "c_k1_turns");
  const tLease = cache.acquireLease({ owner: "k1", partition: "", prefixHash: "k1_turns", availableAccountIds: avail });
  assert.ok(tLease);
  assert.equal(
    tLease.commit({ nextPrefixHash: "k1_turns_2", nextContBytes: Buffer.from("tok_t2"), nextConvId: "c_k1_turns" }),
    true,
  );

  // Advance clock 50_000ms: k1_old is now 50_000ms idle; seed fresh entries for k1 and k2.
  now += 50_000;
  seed("k1", "k1_a", "c_k1_a");
  seed("k1", "k1_b", "c_k1_b");
  seed("k1", "k1_c", "c_k1_c");
  seed("k2", "k2_leased", "c_k2_leased");
  seed("k2", "k2_idle_old", "c_k2_idle_old");
  seed("k2", "k2_idle_new", "c_k2_idle_new");

  // Acquire an in-flight lease on k2_leased before reconfigure.
  const inFlightLease = cache.acquireLease({
    owner: "k2",
    partition: "",
    prefixHash: "k2_leased",
    availableAccountIds: avail,
  });
  assert.ok(inFlightLease);
  assert.equal(cache.snapshot({ enabled: true }).entries, 8);
  assert.equal(cache.snapshot({ enabled: true }).leased, 1);

  // Reconfigure:
  // - idleTtlMs=10_000 -> purges k1_old (idle 50_000 > 10_000)
  // - maxTurnsPerConversation=2 -> purges k1_turns_2 (turns=2 >= 2)
  // - maxEntriesPerOwner=2 -> trims k1 (k1_a evicted; k1_b, k1_c remain) and k2 (k2_leased is leased, k2_idle_old evicted; k2_leased + k2_idle_new remain)
  // - maxEntries=3 -> globally trims oldest unleased (k1_b evicted; k1_c, k2_leased, k2_idle_new remain)
  cache.reconfigure({
    idleTtlMs: 10_000,
    maxAgeMs: 100_000,
    maxTurnsPerConversation: 2,
    maxEntriesPerOwner: 2,
    maxEntries: 3,
  });

  // Epoch MUST NOT bump!
  assert.equal(cache.epoch, e0);
  const snap = cache.snapshot({ enabled: true });
  assert.equal(snap.maxEntries, 3);
  assert.equal(snap.entries, 3);
  assert.equal(snap.leased, 1);
  assert.equal(snap.evictions, 5);

  // Evicted entries are gone; surviving valid unleased entries still peek cleanly.
  assert.equal(cache.peekAccountId("k1", "", "k1_old"), null);
  assert.equal(cache.peekAccountId("k1", "", "k1_turns_2"), null);
  assert.equal(cache.peekAccountId("k1", "", "k1_a"), null);
  assert.equal(cache.peekAccountId("k1", "", "k1_b"), null);
  assert.equal(cache.peekAccountId("k2", "", "k2_idle_old"), null);
  assert.equal(cache.peekAccountId("k1", "", "k1_c"), "acc-1");
  assert.equal(cache.peekAccountId("k2", "", "k2_idle_new"), "acc-1");

  // Raise maxTurnsPerConversation back to 5 so k2_leased can commit its next turn cleanly!
  cache.reconfigure({ maxTurnsPerConversation: 5 });
  assert.equal(
    inFlightLease.commit({
      nextPrefixHash: "k2_leased_next",
      nextContBytes: Buffer.from("tok_k2_next"),
      nextConvId: "c_k2_leased",
      savedWireBytes: 256,
    }),
    true,
  );
  assert.equal(cache.peekAccountId("k2", "", "k2_leased_next"), "acc-1");

  // Surviving valid unleased entry (k1_c) can still acquire & commit after reconfigure.
  const k1cLease = cache.acquireLease({ owner: "k1", partition: "", prefixHash: "k1_c", availableAccountIds: avail });
  assert.ok(k1cLease);
  assert.equal(
    k1cLease.commit({
      nextPrefixHash: "k1_c_next",
      nextContBytes: Buffer.from("tok_k1c_next"),
      nextConvId: "c_k1_c",
    }),
    true,
  );
  assert.equal(cache.peekAccountId("k1", "", "k1_c_next"), "acc-1");

  // Edge case: shrinking maxEntries & maxEntriesPerOwner below leased count terminates cleanly without touching leased entries.
  const leaseA = cache.acquireLease({ owner: "k2", partition: "", prefixHash: "k2_leased_next", availableAccountIds: avail });
  const leaseB = cache.acquireLease({ owner: "k2", partition: "", prefixHash: "k2_idle_new", availableAccountIds: avail });
  assert.ok(leaseA && leaseB);
  cache.reconfigure({ maxEntries: 1, maxEntriesPerOwner: 1 });
  const snapLeased = cache.snapshot({ enabled: true });
  assert.equal(snapLeased.maxEntries, 1);
  assert.equal(snapLeased.entries, 2); // k1_c_next (unleased) was evicted; both leased k2 entries preserved!
  assert.equal(snapLeased.leased, 2);
  assert.equal(cache.peekAccountId("k1", "", "k1_c_next"), null);
  leaseA.releaseWithoutCommit();
  leaseB.releaseWithoutCommit();
});

test("Admin API PATCH /admin/api/settings enforces cross-field validation without mutation, accepts simultaneous valid PATCH, and hot-reconfigures live ContinuationCache", async (t) => {
  const f = await fixture({ accountCount: 1 });
  t.after(f.close);

  // Defaults exposed via GET /admin/api/settings and overview().prefixCache.maxEntries.
  const initGet = await (await f.admin("settings")).json();
  assert.equal(initGet.prefixCacheIdleTtlMs, 14400000);
  assert.equal(initGet.prefixCacheMaxAgeMs, 43200000);
  assert.equal(initGet.prefixCacheMaxTurns, 512);
  assert.equal(initGet.prefixCacheMaxEntries, 128);
  assert.equal(initGet.prefixCacheMaxEntriesPerOwner, 32);
  assert.equal(f.app.overview().prefixCache.maxEntries, 128);

  // Partial PATCH violating cross-field or single-field bounds must fail 400 INVALID_SETTINGS without mutating memory or disk.
  const beforeSettings = f.store.settings();
  const beforeDisk = fs.readFileSync(f.store.file);
  for (const invalidBody of [
    { prefixCacheIdleTtlMs: 86400000 }, // > default maxAgeMs (43200000)
    { prefixCacheMaxAgeMs: 3600000 }, // < default idleTtlMs (14400000)
    { prefixCacheMaxEntries: 16 }, // < default maxEntriesPerOwner (32)
    { prefixCacheMaxEntriesPerOwner: 200 }, // > default maxEntries (128)
    { prefixCacheIdleTtlMs: 7200000, prefixCacheMaxAgeMs: 3600000 }, // simultaneous conflicting pair
    { prefixCacheMaxEntriesPerOwner: 64, prefixCacheMaxEntries: 32 }, // simultaneous conflicting pair
    { prefixCacheIdleTtlMs: 59999 },
    { prefixCacheMaxAgeMs: 2592000001 },
    { prefixCacheMaxTurns: 0 },
    { prefixCacheMaxTurns: 4097 },
    { prefixCacheMaxEntries: 4097 },
    { prefixCacheMaxEntriesPerOwner: 1025 },
    { prefixCacheMaxEntries: 12.5 },
    { prefixCacheMaxTurns: "64" },
  ]) {
    const res = await f.admin("settings", { method: "PATCH", body: invalidBody });
    assert.equal(res.status, 400, `expected 400 for ${JSON.stringify(invalidBody)}`);
    assert.equal((await res.json()).error.code, "INVALID_SETTINGS");
    assert.deepEqual(f.store.settings(), beforeSettings);
    assert.deepEqual(fs.readFileSync(f.store.file), beforeDisk);
  }

  // Simultaneous valid PATCH enables prefix cache and sets custom limits (3 global, 3 per-owner).
  const enablePatch = await f.admin("settings", {
    method: "PATCH",
    body: {
      prefixCacheEnabled: true,
      prefixCacheIdleTtlMs: 120000,
      prefixCacheMaxAgeMs: 300000,
      prefixCacheMaxTurns: 16,
      prefixCacheMaxEntries: 3,
      prefixCacheMaxEntriesPerOwner: 3,
    },
  });
  assert.equal(enablePatch.status, 200);
  const enableJson = await enablePatch.json();
  assert.equal(enableJson.prefixCacheEnabled, true);
  assert.equal(enableJson.prefixCacheIdleTtlMs, 120000);
  assert.equal(enableJson.prefixCacheMaxAgeMs, 300000);
  assert.equal(enableJson.prefixCacheMaxTurns, 16);
  assert.equal(enableJson.prefixCacheMaxEntries, 3);
  assert.equal(enableJson.prefixCacheMaxEntriesPerOwner, 3);
  assert.equal(f.app.overview().prefixCache.maxEntries, 3);

  // Set up deterministic upstream that gates the 4th call (delta hit on conv3).
  let callNo = 0;
  let conv3Gate = null;
  f.app.provider.openTurn = (_token, opts) => {
    callNo++;
    const n = callNo;
    const text = opts.messages[0].content;
    const cid = opts.continuation
      ? (text.includes("conv3") ? "c_hot_3" : text.includes("conv2") ? "c_hot_2" : "c_hot_1")
      : `c_hot_${n}`;
    const gate = n === 4 ? gateControl() : null;
    if (gate) conv3Gate = gate;
    return {
      events: {
        async *[Symbol.asyncIterator]() {
          if (gate) await gate.promise;
          yield { type: "frame", bytes: contFrame(cid, `tok_${n}`) };
          yield { type: "frame", bytes: responseFrame(`Hot reply ${n}`, { convId: cid }) };
          yield { type: "end", httpStatus: 200, grpcStatus: 0 };
        },
      },
      cancel() { gate?.release(); },
    };
  };

  // Seed 3 distinct conversations: conv1 (oldest idle), conv2 (valid idle), conv3 (will be leased in-flight).
  for (const label of ["conv1", "conv2", "conv3"]) {
    const r = await sendChat(f, { model: "gemini-neon", messages: [{ role: "user", content: `Seed ${label}` }] });
    assert.equal(r.status, 200);
    assert.equal(r.headers.get("x-gemini-prefix-cache"), "seed");
  }
  assert.equal(f.app.overview().prefixCache.entries, 3);

  // Start an in-flight delta hit on conv3 and hold it while leased.
  const inflightConv3 = sendChat(f, {
    model: "gemini-neon",
    messages: [
      { role: "user", content: "Seed conv3" },
      { role: "assistant", content: "Hot reply 3" },
      { role: "user", content: "Follow up conv3" },
    ],
  });
  while (!conv3Gate) await new Promise((r) => setTimeout(r, 5));
  assert.equal(f.app.overview().prefixCache.leased, 1);

  // Hot-shrink maxEntries & maxEntriesPerOwner from 3 -> 2 while conv3 is leased!
  const shrinkPatch = await f.admin("settings", {
    method: "PATCH",
    body: { prefixCacheMaxEntries: 2, prefixCacheMaxEntriesPerOwner: 2 },
  });
  assert.equal(shrinkPatch.status, 200);
  const afterShrink = f.app.overview().prefixCache;
  assert.equal(afterShrink.maxEntries, 2);
  assert.equal(afterShrink.entries, 2);
  assert.equal(afterShrink.leased, 1);
  assert.equal(afterShrink.evictions, 1);

  // Release conv3 -> completes as HIT and commits cleanly despite hot shrink!
  conv3Gate.release();
  const conv3Res = await inflightConv3;
  assert.equal(conv3Res.status, 200);
  assert.equal(conv3Res.headers.get("x-gemini-prefix-cache"), "hit");

  // conv2 (valid unleased cursor) STILL hits after hot shrink!
  const conv2Hit = await sendChat(f, {
    model: "gemini-neon",
    messages: [
      { role: "user", content: "Seed conv2" },
      { role: "assistant", content: "Hot reply 2" },
      { role: "user", content: "Follow up conv2" },
    ],
  });
  assert.equal(conv2Hit.status, 200);
  assert.equal(conv2Hit.headers.get("x-gemini-prefix-cache"), "hit");

  // conv3 turn 3 ALSO hits off its committed cursor!
  const conv3Turn3 = await sendChat(f, {
    model: "gemini-neon",
    messages: [
      { role: "user", content: "Seed conv3" },
      { role: "assistant", content: "Hot reply 3" },
      { role: "user", content: "Follow up conv3" },
      { role: "assistant", content: "Hot reply 4" },
      { role: "user", content: "Third turn conv3" },
    ],
  });
  assert.equal(conv3Turn3.status, 200);
  assert.equal(conv3Turn3.headers.get("x-gemini-prefix-cache"), "hit");

  // conv1 (oldest idle entry) was evicted by the hot shrink -> misses cleanly!
  const conv1Miss = await sendChat(f, {
    model: "gemini-neon",
    messages: [
      { role: "user", content: "Seed conv1" },
      { role: "assistant", content: "Hot reply 1" },
      { role: "user", content: "Follow up conv1" },
    ],
  });
  assert.equal(conv1Miss.status, 200);
  assert.equal(conv1Miss.headers.get("x-gemini-prefix-cache"), "miss");

  // Disabling prefixCacheEnabled still clears all cached entries while updating limits.
  const disablePatch = await f.admin("settings", {
    method: "PATCH",
    body: { prefixCacheEnabled: false, prefixCacheMaxEntries: 64, prefixCacheMaxEntriesPerOwner: 16 },
  });
  assert.equal(disablePatch.status, 200);
  assert.equal(f.app.overview().prefixCache.enabled, false);
  assert.equal(f.app.overview().prefixCache.entries, 0);
  assert.equal(f.app.overview().prefixCache.maxEntries, 64);
});
