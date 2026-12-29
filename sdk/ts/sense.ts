/**
 * SENSE v1.0.0 Zero-Dependency TypeScript / Node / Bun SDK (`sense.ts`).
 *
 * Uses standard Web `fetch` API only (zero npm dependencies, works in Node 18+, Bun, Deno,
 * and edge runtimes against `sense daemon --http-addr 127.0.0.1:8787`.
 */

export interface SenseClientOptions {
  baseUrl: string;
  apiKey?: string;
  timeoutMs?: number;
}

export interface HealthResponse {
  ok: boolean;
  version: string;
  runtime: string;
  encoder_mode: string;
  pid: number;
  rss_mb: number;
  torch_loaded: boolean;
  simd_backend: string;
  budget_bytes: number;
  hot_namespaces: number;
  total_namespaces: number;
  max_hot_namespaces: number;
  cold_reloads: number;
  cold_evictions: number;
  wal_live_entries: number;
  wal_file_bytes: number;
}

export interface WriteRequest {
  namespace?: string;
  fact_id?: string;
  text: string;
  recoverability?: "irreversible" | "cheap" | "tool";
  lam?: number | "inf";
  source_ref?: string;
  tags?: string[];
  auto_supersede?: boolean;
  supersedes_fact_id?: string;
  key_vec?: number[];
  ctrl_features?: number[];
}

export interface WriteResponse {
  namespace: string;
  fact_id: string;
  decision: "LOCK" | "POINTERIZE" | "EVICT";
  controller_score: number;
  used_bytes: number;
  budget_bytes: number;
  lock_count: number;
  ptr_count: number;
  superseded_fact_ids: string[];
  contradiction_fact_ids: string[];
  evicted_fact_ids?: string[];
  downgraded_fact_ids?: string[];
  tags: string[];
  step: number;
  write_us: number;
  encode_ms: number;
}

export interface DeleteResponse {
  namespace: string;
  fact_id: string;
  deleted: boolean;
  used_bytes: number;
  budget_bytes: number;
  lock_count: number;
  ptr_count: number;
}

export interface QueryRequest {
  namespace?: string;
  query: string;
  query_vec?: number[];
  include_global?: boolean;
  hybrid?: boolean;
  enable_graph_hop?: boolean;
  as_of?: number;
  include_history?: boolean;
  top_k?: number;
  min_score?: number;
}

export interface QueryHit {
  namespace: string;
  fact_id: string;
  mode: "LOCK" | "PTR";
  text: string | null;
  score: number;
  dense_score: number;
  lexical_score: number;
  via_2hop?: boolean;
  refetched: boolean;
  refetch_cost: number;
  source_ref: string;
  valid_from: number;
  valid_to: number;
  superseded_by: string | null;
  tags: string[];
}

export interface QueryResponse {
  status: "LOCK_HIT" | "PTR_HIT" | "ABSTAIN";
  namespace: string;
  include_global: boolean;
  best_hit: QueryHit | null;
  hits: QueryHit[];
  memory_query_us: number;
  encode_ms: number;
}

export interface CompactTurn {
  turn_id: string;
  role: "system" | "user" | "assistant" | "tool";
  kind: "constraint" | "decision" | "error" | "file_read" | "diff" | "search" | "log" | "chat";
  text: string;
  token_count?: number;
  source_ref?: string;
  lam?: number | "inf";
}

export interface CompactRequest {
  turns: CompactTurn[];
  target_token_budget?: number;
  keep_recent_turns?: number;
  enable_change_guard?: boolean;
  enable_pointerize?: boolean;
}

export interface CompactedTurn {
  turn_id: string;
  role: string;
  kind: string;
  action: "KEEP_VERBATIM" | "POINTERIZE" | "DROP";
  text: string;
  orig_tokens: number;
  out_tokens: number;
  source_ref: string;
  superseded_by: string | null;
  truncated?: boolean;
}

export interface CompactResponse {
  turns: CompactedTurn[];
  orig_total_tokens: number;
  out_total_tokens: number;
  target_token_budget: number;
  kept_verbatim_count: number;
  pointerized_count: number;
  dropped_count: number;
  superseded_count: number;
  elapsed_us: number;
}

export class SenseAPIError extends Error {
  readonly status: number;
  readonly body: string;

  constructor(status: number, body: string) {
    super(`SENSE HTTP ${status}: ${body}`);
    this.name = "SenseAPIError";
    this.status = status;
    this.body = body;
  }
}

export class SenseClient {
  private readonly baseUrl: string;
  private readonly apiKey?: string;
  private readonly timeoutMs: number;

  constructor(opts: SenseClientOptions) {
    this.baseUrl = opts.baseUrl.replace(/\/+$/, "");
    this.apiKey = opts.apiKey;
    this.timeoutMs = opts.timeoutMs ?? 15_000;
  }

  private async request<T>(method: string, path: string, body?: unknown): Promise<T> {
    const headers: Record<string, string> = {};
    if (body !== undefined) {
      headers["Content-Type"] = "application/json";
    }
    if (this.apiKey) {
      headers["Authorization"] = `Bearer ${this.apiKey}`;
    }
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), this.timeoutMs);
    try {
      const resp = await fetch(`${this.baseUrl}${path}`, {
        method,
        headers,
        body: body !== undefined ? JSON.stringify(body) : undefined,
        signal: ctrl.signal,
      });
      const text = await resp.text();
      if (!resp.ok) {
        throw new SenseAPIError(resp.status, text);
      }
      return JSON.parse(text) as T;
    } finally {
      clearTimeout(timer);
    }
  }

  health(): Promise<HealthResponse> {
    return this.request<HealthResponse>("GET", "/health");
  }

  write(req: WriteRequest): Promise<WriteResponse> {
    return this.request<WriteResponse>("POST", "/v1/write", req);
  }

  delete(namespace: string, factId: string): Promise<DeleteResponse> {
    const qs = `namespace=${encodeURIComponent(namespace)}&fact_id=${encodeURIComponent(factId)}`;
    return this.request<DeleteResponse>("DELETE", `/v1/fact?${qs}`);
  }

  query(req: QueryRequest): Promise<QueryResponse> {
    return this.request<QueryResponse>("POST", "/v1/query", req);
  }

  compact(req: CompactRequest): Promise<CompactResponse> {
    return this.request<CompactResponse>("POST", "/v1/compact", req);
  }

  stats(namespace?: string): Promise<Record<string, unknown>> {
    const qs = namespace ? `?namespace=${encodeURIComponent(namespace)}` : "";
    return this.request<Record<string, unknown>>("GET", `/v1/stats${qs}`);
  }

  namespaces(): Promise<{ namespaces: Array<Record<string, unknown>>; count: number }> {
    return this.request("GET", "/v1/namespaces");
  }

  snapshot(namespace?: string): Promise<Record<string, unknown>> {
    return this.request<Record<string, unknown>>(
      "POST",
      "/v1/snapshot",
      namespace ? { namespace } : {},
    );
  }
}
