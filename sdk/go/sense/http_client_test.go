package sense

import (
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"syscall"
	"testing"
	"time"
)

func pickFreePort(t *testing.T) int {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("pickFreePort failed: %v", err)
	}
	defer ln.Close()
	return ln.Addr().(*net.TCPAddr).Port
}

func TestHTTPClientFullLifecycleAuthAndConcurrency(t *testing.T) {
	binPath := filepath.Join("..", "..", "..", "target", "release", "sense")
	if _, err := os.Stat(binPath); err != nil {
		t.Fatalf("missing release binary %s: %v", binPath, err)
	}

	tmpDir := t.TempDir()
	port := pickFreePort(t)
	addr := fmt.Sprintf("127.0.0.1:%d", port)
	apiKey := "go_sdk_test_token_v100"

	cmd := exec.Command(
		binPath, "daemon",
		"--state-dir", tmpDir,
		"--http-addr", addr,
		"--api-key", apiKey,
		"--budget-bytes", "16384",
		"--encoder-mode", "byo",
	)
	if err := cmd.Start(); err != nil {
		t.Fatalf("failed to start sense daemon: %v", err)
	}
	defer func() {
		_ = cmd.Process.Signal(syscall.SIGTERM)
		_, _ = cmd.Process.Wait()
	}()

	ctx := context.Background()
	cli := NewHTTPClient("http://"+addr, apiKey)

	// Wait for daemon health
	deadline := time.Now().Add(5 * time.Second)
	var health *HealthResponse
	var err error
	for time.Now().Before(deadline) {
		health, err = cli.Health(ctx)
		if err == nil && health.OK {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	if err != nil || health == nil || !health.OK {
		t.Fatalf("daemon health failed: %v", err)
	}
	if health.Version != "1.1.0" || health.Runtime != "pure_rust" || health.TorchLoaded {
		t.Fatalf("unexpected health payload: %+v", health)
	}

	// Verify 401 when Bearer token is missing
	unauth := NewHTTPClient("http://"+addr, "")
	_, err = unauth.Stats(ctx, "")
	var apiErr *APIError
	if !errors.As(err, &apiErr) || apiErr.StatusCode != 401 {
		t.Fatalf("expected 401 unauthorized, got %v", err)
	}

	// Write 2-hop chain + PTR record + bi-temporal supersede
	w1, err := cli.Write(ctx, WriteRequest{
		Namespace:      "go_http_ns",
		FactID:         "hop_a",
		Text:           "Mandatory invariant: service `billing-svc` writes via component `tbl_ledger_entries_v3`.",
		Recoverability: "irreversible",
		KeyVec:         unitVec(128, 10),
	})
	if err != nil || w1.Decision != "LOCK" {
		t.Fatalf("write hop_a failed: res=%+v err=%v", w1, err)
	}
	_, err = cli.Write(ctx, WriteRequest{
		Namespace:      "go_http_ns",
		FactID:         "hop_b",
		Text:           "Mandatory invariant: component `tbl_ledger_entries_v3` forbids hard DELETE and requires `purged_at`.",
		Recoverability: "irreversible",
		KeyVec:         unitVec(128, 20),
	})
	if err != nil {
		t.Fatalf("write hop_b failed: %v", err)
	}

	// Query 2-hop via HTTP
	incGlob := false
	qres, err := cli.Query(ctx, QueryRequest{
		Namespace:     "go_http_ns",
		Query:         "What deletion rule applies to billing-svc?",
		QueryVec:      unitVec(128, 10),
		IncludeGlobal: &incGlob,
		TopK:          5,
	})
	if err != nil || len(qres.Hits) < 2 {
		t.Fatalf("2-hop HTTP query failed: res=%+v err=%v", qres, err)
	}
	foundB := false
	for _, h := range qres.Hits {
		if h.FactID == "hop_b" {
			foundB = true
		}
	}
	if !foundB {
		t.Fatalf("expected 2-hop bridge hop_b in HTTP query hits: %+v", qres.Hits)
	}

	// Compact via HTTP
	cres, err := cli.Compact(ctx, HTTPCompactRequest{
		Turns: []HTTPCompactTurn{
			{TurnID: "u1", Role: "user", Kind: "constraint", Text: "PgBouncer max_client_conn is configured to 200.", TokenCount: 15, Lam: "inf"},
			{TurnID: "u2", Role: "user", Kind: "constraint", Text: "PgBouncer max_client_conn updated to 1200 instead of 200.", TokenCount: 16, Lam: "inf"},
		},
		TargetTokenBudget: 120,
		KeepRecentTurns:   1,
	})
	if err != nil || cres.SupersededCount != 1 || cres.OutTotalTokens > 120 {
		t.Fatalf("HTTP compact failed: res=%+v err=%v", cres, err)
	}

	// Concurrent 8-goroutine HTTP stress under `-race`
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(gid int) {
			defer wg.Done()
			ns := fmt.Sprintf("go_conc_%d", gid)
			v := unitVec(128, gid+50)
			for i := 0; i < 15; i++ {
				if _, err := cli.Write(ctx, WriteRequest{
					Namespace:      ns,
					FactID:         fmt.Sprintf("f_%d", i),
					Text:           fmt.Sprintf("Invariant BE-%d for %s step %d", 700+i, ns, i),
					Recoverability: "cheap",
					KeyVec:         v,
				}); err != nil {
					t.Errorf("concurrent HTTP write failed: %v", err)
					return
				}
				if _, err := cli.Query(ctx, QueryRequest{
					Namespace:     ns,
					Query:         fmt.Sprintf("BE-%d", 700+i),
					QueryVec:      v,
					IncludeGlobal: &incGlob,
					TopK:          3,
				}); err != nil {
					t.Errorf("concurrent HTTP query failed: %v", err)
					return
				}
			}
		}(g)
	}
	wg.Wait()

	if _, err := cli.Snapshot(ctx, ""); err != nil {
		t.Fatalf("HTTP snapshot failed: %v", err)
	}
	// Verify tags + Delete via HTTPClient
	wt, err := cli.Write(ctx, WriteRequest{
		Namespace:      "go_del_ns",
		FactID:         "del_me",
		Text:           "Temporary rule about database pooling.",
		Recoverability: "irreversible",
		Tags:           []string{"go_tag_77", "ephemeral"},
		KeyVec:         unitVec(128, 91),
	})
	if err != nil || wt.Decision != "LOCK" {
		t.Fatalf("write tagged fact failed: res=%+v err=%v", wt, err)
	}
	qt, err := cli.Query(ctx, QueryRequest{
		Namespace:     "go_del_ns",
		Query:         "go_tag_77",
		QueryVec:      unitVec(128, 92),
		IncludeGlobal: &incGlob,
		TopK:          3,
	})
	if err != nil || len(qt.Hits) == 0 || qt.Hits[0].FactID != "del_me" {
		t.Fatalf("tag query failed: res=%+v err=%v", qt, err)
	}
	delRes, err := cli.Delete(ctx, "go_del_ns", "del_me")
	if err != nil || !delRes.Deleted || delRes.UsedBytes >= wt.UsedBytes {
		t.Fatalf("HTTP delete failed: res=%+v err=%v", delRes, err)
	}
	qtAfter, err := cli.Query(ctx, QueryRequest{
		Namespace:     "go_del_ns",
		Query:         "go_tag_77",
		QueryVec:      unitVec(128, 91),
		IncludeGlobal: &incGlob,
		TopK:          3,
	})
	if err != nil || len(qtAfter.Hits) != 0 {
		t.Fatalf("expected 0 hits after delete, got res=%+v err=%v", qtAfter, err)
	}

	nss, err := cli.Namespaces(ctx)
	if err != nil || nss["count"] == nil {
		t.Fatalf("HTTP namespaces failed: res=%+v err=%v", nss, err)
	}
}
