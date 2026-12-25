import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { SenseAPIError, SenseClient } from "./sense";

const SENSE_BIN = resolve(import.meta.dir, "../../target/release/sense");
const PORT = 18794;
const API_KEY = "ts_sdk_secret_v100";

function unitVec(dK: number, seed: number): number[] {
  const v: number[] = [];
  let sumSq = 0;
  for (let i = 0; i < dK; i++) {
    const val = Math.sin((i + 1) * 0.17 + seed * 0.73);
    v.push(val);
    sumSq += val * val;
  }
  const inv = 1.0 / (Math.sqrt(sumSq) + 1e-8);
  return v.map((x) => x * inv);
}

describe("SENSE v1.0.0 TypeScript SDK against live Pure-Rust daemon", () => {
  let stateDir = "";
  let proc: ReturnType<typeof Bun.spawn> | null = null;
  const client = new SenseClient({ baseUrl: `http://127.0.0.1:${PORT}`, apiKey: API_KEY });

  beforeAll(async () => {
    stateDir = mkdtempSync(join(tmpdir(), "sense_ts_sdk_"));
    proc = Bun.spawn(
      [
        SENSE_BIN,
        "daemon",
        "--state-dir",
        stateDir,
        "--http-addr",
        `127.0.0.1:${PORT}`,
        "--api-key",
        API_KEY,
        "--budget-bytes",
        "16384",
        "--encoder-mode",
        "byo",
      ],
      { stdout: "pipe", stderr: "pipe" },
    );

    const deadline = Date.now() + 5000;
    while (Date.now() < deadline) {
      try {
        const h = await client.health();
        if (h.ok) return;
      } catch {
        await Bun.sleep(20);
      }
    }
    throw new Error("sense daemon failed to start for TS SDK tests");
  });

  afterAll(async () => {
    if (proc) {
      proc.kill("SIGTERM");
      await proc.exited;
    }
    if (stateDir) {
      rmSync(stateDir, { recursive: true, force: true });
    }
  });

  test("health & Bearer auth enforcement (401)", async () => {
    const h = await client.health();
    expect(h.ok).toBe(true);
    expect(h.version).toBe("1.1.0");
    expect(h.runtime).toBe("pure_rust");
    expect(h.torch_loaded).toBe(false);

    const unauth = new SenseClient({ baseUrl: `http://127.0.0.1:${PORT}` });
    let got401 = false;
    try {
      await unauth.stats();
    } catch (e) {
      if (e instanceof SenseAPIError && e.status === 401) {
        got401 = true;
      }
    }
    expect(got401).toBe(true);
  });

  test("write, 2-hop query, bi-temporal supersede, compact, snapshot & concurrent calls", async () => {
    const v1 = unitVec(128, 3);
    const v2 = unitVec(128, 4);

    const w1 = await client.write({
      namespace: "ts_ns",
      fact_id: "hop_a",
      text: "Mandatory invariant: service `feed-svc` depends on table `tbl_feed_posts_v4`.",
      recoverability: "irreversible",
      key_vec: v1,
    });
    expect(w1.decision).toBe("LOCK");

    await client.write({
      namespace: "ts_ns",
      fact_id: "hop_b",
      text: "Mandatory invariant: table `tbl_feed_posts_v4` enforces soft delete via `purged_at`.",
      recoverability: "irreversible",
      key_vec: v2,
    });

    const q = await client.query({
      namespace: "ts_ns",
      query: "What deletion rule applies to feed-svc?",
      query_vec: v1,
      include_global: false,
      top_k: 5,
    });
    const ids = q.hits.map((h) => h.fact_id);
    expect(ids).toContain("hop_a");
    expect(ids).toContain("hop_b");

    // 1ms Zero-LLM Compactor via HTTP
    const cres = await client.compact({
      turns: [
        {
          turn_id: "u1",
          role: "user",
          kind: "constraint",
          text: "PgBouncer max_client_conn is 200.",
          token_count: 14,
          lam: "inf",
        },
        {
          turn_id: "u2",
          role: "user",
          kind: "constraint",
          text: "PgBouncer max_client_conn updated to 1200 instead of 200.",
          token_count: 16,
          lam: "inf",
        },
      ],
      target_token_budget: 120,
      keep_recent_turns: 1,
    });
    expect(cres.superseded_count).toBe(1);
    expect(cres.out_total_tokens).toBeLessThanOrEqual(120);

    // Parallel Promise.all writes & queries across 10 namespaces
    await Promise.all(
      Array.from({ length: 10 }, (_, idx) =>
        client.write({
          namespace: `ts_par_${idx}`,
          fact_id: `pf_${idx}`,
          text: `Recoverable config file BE-${800 + idx} for ts_par_${idx}`,
          recoverability: "cheap",
          key_vec: unitVec(128, 30 + idx),
        }),
      ),
    );

    const snap = await client.snapshot();
    expect((snap.saved_count as number) >= 11).toBe(true);
    const nss = await client.namespaces();
    expect(nss.count).toBeGreaterThanOrEqual(11);

    // Tags + Delete lifecycle
    const wt = await client.write({
      namespace: "ts_del_ns",
      fact_id: "ts_tag_1",
      text: "Zero-LLM rule for TS SDK testing.",
      recoverability: "irreversible",
      tags: ["ts_marker_88"],
      key_vec: unitVec(128, 70),
    });
    expect(wt.tags).toContain("ts_marker_88");
    const qt = await client.query({
      namespace: "ts_del_ns",
      query: "ts_marker_88",
      query_vec: unitVec(128, 71),
      include_global: false,
      top_k: 3,
    });
    expect(qt.hits.length).toBeGreaterThan(0);
    expect(qt.hits[0].fact_id).toBe("ts_tag_1");
    expect(qt.hits[0].tags).toContain("ts_marker_88");

    const del = await client.delete("ts_del_ns", "ts_tag_1");
    expect(del.deleted).toBe(true);
    expect(del.used_bytes).toBeLessThan(wt.used_bytes);
    const qt2 = await client.query({
      namespace: "ts_del_ns",
      query: "ts_marker_88",
      query_vec: unitVec(128, 70),
      include_global: false,
      top_k: 3,
    });
    expect(qt2.hits.length).toBe(0);
  });
});
