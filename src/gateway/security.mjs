import crypto from "node:crypto";
import { fault } from "./state.mjs";
const equal = (a, b) => {
  if (typeof a !== "string" || typeof b !== "string") return false;
  const left = Buffer.from(a),
    right = Buffer.from(b);
  return left.length === right.length && crypto.timingSafeEqual(left, right);
};
export class Security {
  constructor(store, { now = Date.now, secureCookies = false } = {}) {
    this.store = store;
    this.now = now;
    this.secureCookies = secureCookies;
    this.adminAuthRequired = store.runtimeAdminRequired;
    this.sessions = new Map();
    this.attempts = new Map();
  }
  issueSession(address) {
    const now = this.now();
    const token = crypto.randomBytes(32).toString("base64url"),
      csrf = crypto.randomBytes(24).toString("base64url");
    this.sweep();
    if (this.sessions.size >= 256)
      this.sessions.delete(this.sessions.keys().next().value);
    this.sessions.set(token, { csrf, expiresAt: now + 8 * 3600000 });
    return { token, csrf };
  }
  login(password, address) {
    const now = this.now();
    for (const [k, v] of this.attempts)
      if (v.until <= now) this.attempts.delete(k);
    const prior = this.attempts.get(address);
    if (prior && prior.count >= 8) throw fault("LOGIN_RATE_LIMITED", 429);
    if (!prior && this.attempts.size >= 1024)
      throw fault("LOGIN_RATE_LIMITED", 429);
    if (!this.store.verifyRuntimePassword(password)) {
      const next = prior ?? { count: 0, until: now + 60000 };
      next.count++;
      this.attempts.set(address, next);
      throw fault("INVALID_ADMIN_LOGIN", 401);
    }
    this.attempts.delete(address);
    return this.issueSession(address);
  }
  sweep() {
    for (const [key, v] of this.sessions)
      if (v.expiresAt <= this.now()) this.sessions.delete(key);
  }
  session(req) {
    this.sweep();
    const raw = req.headers.cookie ?? "";
    if (typeof raw !== "string" || raw.length > 4096) return null;
    for (const part of raw.split(";")) {
      const trimmed = part.trim();
      if (!trimmed.startsWith("gateway_admin=")) continue;
      const token = trimmed.slice(14);
      const session = this.sessions.get(token);
      if (session) return { ...session, token };
    }
    return null;
  }
  requireAdmin(req) {
    const session = this.session(req);
    if (!session) throw fault("ADMIN_LOGIN_REQUIRED", 401);
    return session;
  }
  requireMutation(req, origin) {
    this.checkOrigin(req, origin);
    const s = this.requireAdmin(req);
    if (!equal(req.headers["x-csrf-token"], s.csrf))
      throw fault("CSRF_REJECTED", 403);
    return s;
  }
  checkOrigin(req, origin) {
    const allowed = origin instanceof Set ? origin : new Set([origin]);
    if (
      typeof req.headers.origin !== "string" ||
      !allowed.has(req.headers.origin)
    )
      throw fault("ORIGIN_REJECTED", 403);
    const site = req.headers["sec-fetch-site"];
    if (site && !["same-origin", "none"].includes(site))
      throw fault("ORIGIN_REJECTED", 403);
  }
  cookie(token, { clear = false } = {}) {
    return `gateway_admin=${clear ? "" : token}; HttpOnly; SameSite=Strict; Path=/admin; Max-Age=${clear ? 0 : 8 * 3600}${this.secureCookies ? "; Secure" : ""}`;
  }
  logout(session) {
    this.sessions.delete(session.token);
  }
  apiOwner(req) {
    const auth = req.headers.authorization;
    if (typeof auth !== "string" || !auth.startsWith("Bearer "))
      throw fault("INVALID_API_KEY", 401);
    const owner = this.store.authenticate(auth.slice(7));
    if (!owner) throw fault("INVALID_API_KEY", 401);
    return owner.id;
  }
  geminiApiOwner(req, url) {
    const headers = req?.headers ?? {};
    const rawHeaders = Array.isArray(req?.rawHeaders) ? req.rawHeaders : null;
    const rawHeaderValues = (name) => {
      if (!rawHeaders) return null;
      const values = [];
      for (let i = 0; i < rawHeaders.length; i += 2) {
        if (typeof rawHeaders[i] === "string" && rawHeaders[i].toLowerCase() === name) {
          values.push(rawHeaders[i + 1]);
        }
      }
      return values.length ? values : null;
    };
    const candidates = [];

    const rawGoog = rawHeaderValues("x-goog-api-key");
    const googValues = rawGoog ?? (
      headers["x-goog-api-key"] !== undefined
        ? (Array.isArray(headers["x-goog-api-key"]) ? headers["x-goog-api-key"] : [headers["x-goog-api-key"]])
        : null
    );
    if (googValues !== null) {
      if (googValues.length === 0) throw fault("INVALID_API_KEY", 401);
      for (const value of googValues) {
        if (typeof value !== "string") throw fault("INVALID_API_KEY", 401);
        const trimmed = value.trim();
        if (!trimmed) throw fault("INVALID_API_KEY", 401);
        candidates.push(trimmed);
      }
    }

    const rawAuth = rawHeaderValues("authorization");
    const authValues = rawAuth ?? (
      headers.authorization !== undefined
        ? (Array.isArray(headers.authorization) ? headers.authorization : [headers.authorization])
        : null
    );
    if (authValues !== null) {
      if (authValues.length === 0) throw fault("INVALID_API_KEY", 401);
      for (const value of authValues) {
        if (typeof value !== "string" || !value.startsWith("Bearer ")) {
          throw fault("INVALID_API_KEY", 401);
        }
        const token = value.slice(7);
        if (!token.trim()) throw fault("INVALID_API_KEY", 401);
        candidates.push(token);
      }
    }

    const queryKeys = url?.searchParams?.getAll ? url.searchParams.getAll("key") : [];
    if (queryKeys.length > 1) throw fault("DUPLICATE_API_KEY", 400);
    if (queryKeys.length === 1) {
      const trimmed = queryKeys[0].trim();
      if (!trimmed) throw fault("INVALID_API_KEY", 401);
      candidates.push(trimmed);
    }

    if (candidates.length === 0) throw fault("INVALID_API_KEY", 401);
    const key = candidates[0];
    for (let i = 1; i < candidates.length; i++) {
      if (!equal(key, candidates[i])) throw fault("CONFLICTING_API_KEY", 401);
    }
    const owner = this.store.authenticate(key);
    if (!owner) throw fault("INVALID_API_KEY", 401);
    return owner.id;
  }
}
