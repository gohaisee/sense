// Package sense provides a native, thread-safe Go SDK over the Rust `sense-capi` SIMD engine.
package sense

/*
#cgo CFLAGS: -I${SRCDIR}
#cgo LDFLAGS: -L${SRCDIR}/../../../target/release -lsense_capi -lm -lpthread -ldl
#cgo linux LDFLAGS: -Wl,-rpath,${SRCDIR}/../../../target/release
#include <stdlib.h>
#include "sense.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"sync"
	"unsafe"
)

// Codec identifies the L2 BitPointer key encoding.
type Codec uint8

const (
	CodecSimHash1Bit   Codec = 0
	CodecTernary158Bit Codec = 1
	CodecAsym2Bit      Codec = 2
)

// SourceType describes recoverability cost tier.
type SourceType uint8

const (
	SourceCheap        SourceType = 0
	SourceTool         SourceType = 1
	SourceIrreversible SourceType = 2
)

// WriteDecision represents the 3-mode admission outcome.
type WriteDecision uint8

const (
	DecisionLock       WriteDecision = 0
	DecisionPointerize WriteDecision = 1
	DecisionEvict      WriteDecision = 2
)

// SlotMode represents where a hit resides.
type SlotMode uint8

const (
	ModeLock SlotMode = 0
	ModePtr  SlotMode = 1
)

// QueryHit holds the top-1 retrieval result from `QueryTop1`.
type QueryHit struct {
	FactID string
	Mode   SlotMode
	Score  float32
}

// Engine is a thread-safe Go handle wrapping a Rust `SenseCoreEngine`.
// Safe for concurrent use across goroutines; Close() is idempotent (protected against double-free).
type Engine struct {
	mu     sync.RWMutex
	handle *C.SenseEngineHandle
	dK     int
	closed bool
}

// NewEngine creates a new native Rust/SIMD SENSE memory engine.
func NewEngine(budgetBytes int, dK int, codec Codec) (*Engine, error) {
	if budgetBytes < 0 {
		return nil, errors.New("sense: budgetBytes must be non-negative")
	}
	if dK <= 0 || dK > 512 || dK%8 != 0 {
		return nil, fmt.Errorf("sense: dK must be in 8..=512 and multiple of 8, got %d", dK)
	}
	h := C.sense_engine_new(C.size_t(budgetBytes), C.size_t(dK), C.uint8_t(codec))
	if h == nil {
		return nil, errors.New("sense: failed to allocate native engine handle")
	}
	return &Engine{handle: h, dK: dK}, nil
}

// Close releases the underlying native Rust engine. Calling Close more than once is safe (no-op).
func (e *Engine) Close() error {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.handle == nil {
		return nil
	}
	C.sense_engine_free(e.handle)
	e.handle = nil
	e.closed = true
	return nil
}

// LoadSBit loads 5-trit packed `.sbit` controller weights into the engine.
func (e *Engine) LoadSBit(data []byte) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.handle == nil {
		return errors.New("sense: engine is closed")
	}
	if len(data) == 0 {
		return errors.New("sense: empty sbit payload")
	}
	rc := C.sense_engine_load_sbit(e.handle, (*C.uint8_t)(unsafe.Pointer(&data[0])), C.size_t(len(data)))
	if rc != 0 {
		return errors.New("sense: invalid or corrupted sbit controller bytes")
	}
	return nil
}

// UsedBytes returns the exact persistent byte count currently occupied by LOCK/PTR slots + overhead.
func (e *Engine) UsedBytes() int {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return 0
	}
	return int(C.sense_engine_used_bytes(e.handle))
}

// Write inserts or updates a fact with optional zero-LLM bi-temporal autoSupersede.
func (e *Engine) Write(
	factID string,
	step uint64,
	sourceType SourceType,
	lam float32,
	keyVec []float32,
	featVec []float32,
	payload string,
	sourceRef string,
	autoSupersede bool,
) (WriteDecision, float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.handle == nil {
		return DecisionEvict, 0, errors.New("sense: engine is closed")
	}
	if len(keyVec) != e.dK {
		return DecisionEvict, 0, fmt.Errorf("sense: keyVec len %d != dK %d", len(keyVec), e.dK)
	}

	cFID := C.CString(factID)
	defer C.free(unsafe.Pointer(cFID))
	cPayload := C.CString(payload)
	defer C.free(unsafe.Pointer(cPayload))
	cRef := C.CString(sourceRef)
	defer C.free(unsafe.Pointer(cRef))

	var featPtr *C.float
	if len(featVec) > 0 {
		featPtr = (*C.float)(unsafe.Pointer(&featVec[0]))
	}
	var autoSup C.uint8_t
	if autoSupersede {
		autoSup = 1
	}
	var outScore C.float
	rc := C.sense_engine_write_bitemporal(
		e.handle,
		cFID,
		C.uint64_t(step),
		C.uint8_t(sourceType),
		C.float(lam),
		(*C.float)(unsafe.Pointer(&keyVec[0])),
		C.size_t(len(keyVec)),
		featPtr,
		C.size_t(len(featVec)),
		cPayload,
		cRef,
		autoSup,
		&outScore,
	)
	if rc < 0 {
		return DecisionEvict, 0, errors.New("sense: native write failed")
	}
	return WriteDecision(rc), float32(outScore), nil
}

// QueryTop1 runs Hybrid BM25+RRF + optional 2-Hop CSR Graph + optional bi-temporal `asOf` (`0` = active only).
func (e *Engine) QueryTop1(
	queryVec []float32,
	queryText string,
	step uint64,
	asOf uint64,
	enableGraphHop bool,
) (QueryHit, bool, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.handle == nil {
		return QueryHit{}, false, errors.New("sense: engine is closed")
	}
	if len(queryVec) != e.dK {
		return QueryHit{}, false, fmt.Errorf("sense: queryVec len %d != dK %d", len(queryVec), e.dK)
	}

	cQ := C.CString(queryText)
	defer C.free(unsafe.Pointer(cQ))
	var gFlag C.uint8_t
	if enableGraphHop {
		gFlag = 1
	}
	var outScore C.float
	fidBuf := make([]byte, 256)
	rc := C.sense_engine_query_bitemporal_top1(
		e.handle,
		(*C.float)(unsafe.Pointer(&queryVec[0])),
		C.size_t(len(queryVec)),
		cQ,
		C.uint64_t(step),
		C.uint64_t(asOf),
		gFlag,
		&outScore,
		(*C.char)(unsafe.Pointer(&fidBuf[0])),
		C.size_t(len(fidBuf)),
	)
	if rc < 0 {
		return QueryHit{}, false, nil
	}
	return QueryHit{
		FactID: C.GoString((*C.char)(unsafe.Pointer(&fidBuf[0]))),
		Mode:   SlotMode(rc),
		Score:  float32(outScore),
	}, true, nil
}

// SaveSnapshot returns a portable SSNP v3 checksummed binary snapshot.
func (e *Engine) SaveSnapshot() ([]byte, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.handle == nil {
		return nil, errors.New("sense: engine is closed")
	}
	buf := C.sense_engine_save_snapshot(e.handle)
	defer C.sense_bytes_free(buf)
	if buf.ptr == nil || buf.len == 0 {
		return nil, errors.New("sense: snapshot serialization failed")
	}
	out := C.GoBytes(unsafe.Pointer(buf.ptr), C.int(buf.len))
	return out, nil
}

// LoadSnapshot atomically validates and restores an SSNP v1/v2/v3 snapshot.
func (e *Engine) LoadSnapshot(data []byte) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed || e.handle == nil {
		return errors.New("sense: engine is closed")
	}
	if len(data) == 0 {
		return errors.New("sense: empty snapshot data")
	}
	rc := C.sense_engine_load_snapshot(e.handle, (*C.uint8_t)(unsafe.Pointer(&data[0])), C.size_t(len(data)))
	if rc != 0 {
		return errors.New("sense: invalid or corrupted snapshot")
	}
	return nil
}

// CompactTurn describes a single dialogue/tool turn for 1ms zero-LLM context compaction.
type CompactTurn struct {
	TurnID     string
	Role       uint8 // 0=system, 1=user, 2=assistant, 3=tool
	Kind       uint8 // 0=constraint, 1=decision, 2=error, 3=file_read, 4=diff, 5=search, 6=log, 7=chat
	Text       string
	TokenCount int
	SourceRef  string
	Lam        float32 // use float32(math.Inf(1)) for irreversible
}

// CompactedTurn holds a compacted output turn (Action: 0=KEEP_VERBATIM, 1=POINTERIZE).
type CompactedTurn struct {
	TurnID     string
	Action     uint8
	Text       string
	OrigTokens int
	OutTokens  int
}

// CompactStats reports compression totals.
type CompactStats struct {
	OrigTotalTokens   int
	OutTotalTokens    int
	KeptVerbatimCount int
	PointerizedCount  int
	DroppedCount      int
	SupersededCount   int
}

// Compact executes the 1ms Rust Zero-LLM Context Compactor (`sense_compact()`).
func Compact(turns []CompactTurn, targetTokenBudget, keepRecent int, enableChangeGuard, enablePointerize bool) ([]CompactedTurn, CompactStats, error) {
	if targetTokenBudget < 0 {
		return nil, CompactStats{}, errors.New("sense: negative targetTokenBudget")
	}
	if len(turns) == 0 {
		return nil, CompactStats{}, nil
	}

	cTurns := make([]C.SenseCompactTurnIn, len(turns))
	cAllocs := make([]unsafe.Pointer, 0, len(turns)*3)
	defer func() {
		for _, p := range cAllocs {
			C.free(p)
		}
	}()

	for i, t := range turns {
		cTID := C.CString(t.TurnID)
		cTxt := C.CString(t.Text)
		cRef := C.CString(t.SourceRef)
		cAllocs = append(cAllocs, unsafe.Pointer(cTID), unsafe.Pointer(cTxt), unsafe.Pointer(cRef))
		lam := t.Lam
		if math.IsNaN(float64(lam)) {
			lam = float32(math.Inf(1))
		}
		cTurns[i] = C.SenseCompactTurnIn{
			turn_id:     cTID,
			role:        C.uint8_t(t.Role),
			kind:        C.uint8_t(t.Kind),
			text:        cTxt,
			token_count: C.size_t(max(0, t.TokenCount)),
			source_ref:  cRef,
			lam:         C.float(lam),
		}
	}

	var cg, ptr C.uint8_t
	if enableChangeGuard {
		cg = 1
	}
	if enablePointerize {
		ptr = 1
	}
	res := C.sense_compact_turns_c(
		&cTurns[0],
		C.size_t(len(cTurns)),
		C.size_t(targetTokenBudget),
		C.size_t(max(0, keepRecent)),
		cg,
		ptr,
	)
	defer C.sense_compact_result_free(res)

	out := make([]CompactedTurn, int(res.len))
	if res.len > 0 && res.turns != nil {
		slice := unsafe.Slice(res.turns, int(res.len))
		for i, ct := range slice {
			out[i] = CompactedTurn{
				TurnID:     C.GoString(ct.turn_id),
				Action:     uint8(ct.action),
				Text:       C.GoString(ct.text),
				OrigTokens: int(ct.orig_tokens),
				OutTokens:  int(ct.out_tokens),
			}
		}
	}
	stats := CompactStats{
		OrigTotalTokens:   int(res.orig_total_tokens),
		OutTotalTokens:    int(res.out_total_tokens),
		KeptVerbatimCount: int(res.kept_verbatim_count),
		PointerizedCount:  int(res.pointerized_count),
		DroppedCount:      int(res.dropped_count),
		SupersededCount:   int(res.superseded_count),
	}
	return out, stats, nil
}
