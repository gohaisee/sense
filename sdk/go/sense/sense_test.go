package sense

import (
	"fmt"
	"math"
	"strings"
	"sync"
	"testing"
)

func unitVec(dK int, seed int) []float32 {
	v := make([]float32, dK)
	var sumSq float64
	for i := 0; i < dK; i++ {
		val := math.Sin(float64(i+1)*0.17 + float64(seed)*0.73)
		v[i] = float32(val)
		sumSq += val * val
	}
	inv := float32(1.0 / (math.Sqrt(sumSq) + 1e-8))
	for i := range v {
		v[i] *= inv
	}
	return v
}

func TestEngineHybridBiTemporalSnapshotAndDoubleClose(t *testing.T) {
	eng, err := NewEngine(16384, 128, CodecTernary158Bit)
	if err != nil {
		t.Fatalf("NewEngine failed: %v", err)
	}
	defer func() {
		if err := eng.Close(); err != nil {
			t.Errorf("first Close failed: %v", err)
		}
		// Double-close must be a safe no-op!
		if err := eng.Close(); err != nil {
			t.Errorf("second Close failed: %v", err)
		}
	}()

	v1 := unitVec(128, 1)
	dec, _, err := eng.Write(
		"pg_v1", 10, SourceIrreversible, float32(math.Inf(1)), v1, nil,
		"PgBouncer max_client_conn for korpu-ledger is configured to 200 connections.",
		"doc://pg_v1", true,
	)
	if err != nil || dec != DecisionLock {
		t.Fatalf("expected LOCK, got dec=%v err=%v", dec, err)
	}

	// Update with DIFFERENT fact_id + autoSupersede=true -> archives pg_v1!
	dec2, _, err := eng.Write(
		"pg_v2", 20, SourceIrreversible, float32(math.Inf(1)), v1, nil,
		"PgBouncer max_client_conn for korpu-ledger updated to 1200 connections instead of 200.",
		"doc://pg_v2", true,
	)
	if err != nil || dec2 != DecisionLock {
		t.Fatalf("expected LOCK for pg_v2, got dec=%v err=%v", dec2, err)
	}

	// Active query must return pg_v2!
	hit, ok, err := eng.QueryTop1(v1, "PgBouncer max_client_conn korpu-ledger", 25, 0, true)
	if err != nil || !ok || hit.FactID != "pg_v2" {
		t.Fatalf("expected active pg_v2, got hit=%+v ok=%v err=%v", hit, ok, err)
	}

	// Historical asOf=15 must recover pg_v1!
	hist, ok, err := eng.QueryTop1(v1, "PgBouncer", 26, 15, false)
	if err != nil || !ok || hist.FactID != "pg_v1" {
		t.Fatalf("expected historical pg_v1 at asOf=15, got hit=%+v ok=%v err=%v", hist, ok, err)
	}

	// SSNP v3 snapshot roundtrip + corruption check
	snap, err := eng.SaveSnapshot()
	if err != nil || len(snap) < 52 || snap[4] != 3 {
		t.Fatalf("expected SSNP v3 snapshot, len=%d err=%v", len(snap), err)
	}

	eng2, err := NewEngine(16384, 128, CodecTernary158Bit)
	if err != nil {
		t.Fatalf("NewEngine 2 failed: %v", err)
	}
	defer eng2.Close()

	if err := eng2.LoadSnapshot(snap); err != nil {
		t.Fatalf("LoadSnapshot failed: %v", err)
	}
	if eng2.UsedBytes() != eng.UsedBytes() {
		t.Fatalf("restored UsedBytes mismatch: %d != %d", eng2.UsedBytes(), eng.UsedBytes())
	}

	// Bit-flipped snapshot MUST fail cleanly!
	bad := append([]byte(nil), snap...)
	bad[len(bad)-1] ^= 0xFF
	if err := eng2.LoadSnapshot(bad); err == nil {
		t.Fatalf("expected corrupted snapshot to fail checksum")
	}
}

func TestCompactZeroLLMAndStrictBudget(t *testing.T) {
	turns := []CompactTurn{
		{
			TurnID: "r1", Role: 1, Kind: 0,
			Text:       "PgBouncer max_client_conn for korpu-ledger is configured to 200 connections.",
			TokenCount: 16, Lam: float32(math.Inf(1)),
		},
		{
			TurnID: "f1", Role: 3, Kind: 3,
			Text:       "func HandleERR_4012() error {\n" + strings.Repeat("  step := run()\n", 80) + "}",
			TokenCount: 650, SourceRef: "internal/gw.go:L10-L90", Lam: 0.08,
		},
		{
			TurnID: "r2", Role: 1, Kind: 0,
			Text:       "PgBouncer max_client_conn for korpu-ledger updated to 1200 connections instead of 200.",
			TokenCount: 18, Lam: float32(math.Inf(1)),
		},
	}
	for i := 0; i < 30; i++ {
		turns = append(turns, CompactTurn{
			TurnID: fmt.Sprintf("log_%d", i), Role: 3, Kind: 6,
			Text: fmt.Sprintf("CI buildx step %d CACHED ok", i), TokenCount: 220, Lam: 0.02,
		})
	}

	out, st, err := Compact(turns, 250, 2, true, true)
	if err != nil {
		t.Fatalf("Compact failed: %v", err)
	}
	if st.OutTotalTokens > 250 {
		t.Fatalf("budget violated: %d > 250", st.OutTotalTokens)
	}
	if st.SupersededCount != 1 {
		t.Fatalf("expected 1 superseded turn, got %d", st.SupersededCount)
	}
	foundPtr := false
	for _, ct := range out {
		if ct.TurnID == "r1" {
			t.Fatalf("stale turn r1 leaked into compacted output")
		}
		if ct.TurnID == "f1" && ct.Action == 1 && strings.Contains(ct.Text, "internal/gw.go:L10-L90") {
			foundPtr = true
		}
	}
	if !foundPtr {
		t.Fatalf("expected f1 to be pointerized with source_ref")
	}
}

func TestConcurrent8GoroutinesRaceDetector(t *testing.T) {
	eng, err := NewEngine(16384, 128, CodecTernary158Bit)
	if err != nil {
		t.Fatalf("NewEngine failed: %v", err)
	}
	defer eng.Close()

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(gid int) {
			defer wg.Done()
			vec := unitVec(128, gid+10)
			for i := 0; i < 60; i++ {
				step := uint64(gid*1000 + i + 1)
				if i%3 != 0 {
					_, _, err := eng.Write(
						fmt.Sprintf("g%d_f%d", gid, i%15), step, SourceIrreversible,
						float32(math.Inf(1)), vec, nil,
						fmt.Sprintf("Invariant BE-%d from goroutine %d", 500+i%10, gid),
						"go://test", false,
					)
					if err != nil {
						t.Errorf("concurrent write err: %v", err)
						return
					}
				} else {
					_, _, err := eng.QueryTop1(vec, fmt.Sprintf("BE-%d", 500+i%10), step, 0, true)
					if err != nil {
						t.Errorf("concurrent query err: %v", err)
						return
					}
				}
				if eng.UsedBytes() > 16384 {
					t.Errorf("budget exceeded under concurrency: %d > 16384", eng.UsedBytes())
					return
				}
			}
		}(g)
	}
	wg.Wait()
}
