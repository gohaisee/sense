package sense

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// HTTPClient is a zero-dependency Go client for the Pure-Rust `sense daemon --http-addr` REST API.
type HTTPClient struct {
	baseURL string
	apiKey  string
	client  *http.Client
}

// NewHTTPClient creates a thread-safe HTTP/1.1 client with keep-alive pooling.
func NewHTTPClient(baseURL, apiKey string) *HTTPClient {
	return &HTTPClient{
		baseURL: strings.TrimRight(baseURL, "/"),
		apiKey:  apiKey,
		client: &http.Client{
			Timeout: 15 * time.Second,
			Transport: &http.Transport{
				MaxIdleConns:        64,
				MaxIdleConnsPerHost: 32,
				IdleConnTimeout:     60 * time.Second,
			},
		},
	}
}

// HealthResponse mirrors `GET /health`.
type HealthResponse struct {
	OK               bool    `json:"ok"`
	Version          string  `json:"version"`
	Runtime          string  `json:"runtime"`
	EncoderMode      string  `json:"encoder_mode"`
	PID              int     `json:"pid"`
	RSSMB            float64 `json:"rss_mb"`
	TorchLoaded      bool    `json:"torch_loaded"`
	SIMDBackend      string  `json:"simd_backend"`
	BudgetBytes      int     `json:"budget_bytes"`
	HotNamespaces    int     `json:"hot_namespaces"`
	TotalNamespaces  int     `json:"total_namespaces"`
	ColdReloads      int64   `json:"cold_reloads"`
	ColdEvictions    int64   `json:"cold_evictions"`
	WALLiveEntries   int64   `json:"wal_live_entries"`
}

// WriteRequest mirrors `POST /v1/write`.
type WriteRequest struct {
	Namespace        string    `json:"namespace,omitempty"`
	FactID           string    `json:"fact_id,omitempty"`
	Text             string    `json:"text"`
	Recoverability   string    `json:"recoverability,omitempty"`
	Lam              any       `json:"lam,omitempty"`
	SourceRef        string    `json:"source_ref,omitempty"`
	Tags             []string  `json:"tags,omitempty"`
	AutoSupersede    bool      `json:"auto_supersede,omitempty"`
	SupersedesFactID string    `json:"supersedes_fact_id,omitempty"`
	KeyVec           []float32 `json:"key_vec,omitempty"`
	CtrlFeatures     []float32 `json:"ctrl_features,omitempty"`
}

// WriteResponse mirrors the JSON returned by `POST /v1/write`.
type WriteResponse struct {
	Namespace            string   `json:"namespace"`
	FactID               string   `json:"fact_id"`
	Decision             string   `json:"decision"`
	ControllerScore      float64  `json:"controller_score"`
	UsedBytes            int      `json:"used_bytes"`
	BudgetBytes          int      `json:"budget_bytes"`
	LockCount            int      `json:"lock_count"`
	PtrCount             int      `json:"ptr_count"`
	SupersededFactIDs    []string `json:"superseded_fact_ids"`
	ContradictionFactIDs []string `json:"contradiction_fact_ids"`
	EvictedFactIDs       []string `json:"evicted_fact_ids,omitempty"`
	DowngradedFactIDs    []string `json:"downgraded_fact_ids,omitempty"`
	Tags                 []string `json:"tags"`
	Step                 uint64   `json:"step"`
	WriteUs              float64  `json:"write_us"`
	EncodeMs             float64  `json:"encode_ms"`
}

// DeleteResponse mirrors `DELETE /v1/fact` and `POST /v1/delete`.
type DeleteResponse struct {
	Namespace   string `json:"namespace"`
	FactID      string `json:"fact_id"`
	Deleted     bool   `json:"deleted"`
	UsedBytes   int    `json:"used_bytes"`
	BudgetBytes int    `json:"budget_bytes"`
	LockCount   int    `json:"lock_count"`
	PtrCount    int    `json:"ptr_count"`
}

// QueryRequest mirrors `POST /v1/query`.
type QueryRequest struct {
	Namespace      string    `json:"namespace,omitempty"`
	Query          string    `json:"query"`
	QueryVec       []float32 `json:"query_vec,omitempty"`
	IncludeGlobal  *bool     `json:"include_global,omitempty"`
	Hybrid         *bool     `json:"hybrid,omitempty"`
	EnableGraphHop *bool     `json:"enable_graph_hop,omitempty"`
	AsOf           *uint64   `json:"as_of,omitempty"`
	IncludeHistory bool      `json:"include_history,omitempty"`
	TopK           int       `json:"top_k,omitempty"`
	MinScore       *float64  `json:"min_score,omitempty"`
}

// HTTPQueryHit represents a resolved LOCK or PTR hit from `/v1/query`.
type HTTPQueryHit struct {
	Namespace    string   `json:"namespace"`
	FactID       string   `json:"fact_id"`
	Mode         string   `json:"mode"`
	Text         *string  `json:"text"`
	Score        float64  `json:"score"`
	DenseScore   float64  `json:"dense_score"`
	LexicalScore float64  `json:"lexical_score"`
	Via2Hop      bool     `json:"via_2hop,omitempty"`
	Refetched    bool     `json:"refetched"`
	RefetchCost  float64  `json:"refetch_cost"`
	SourceRef    string   `json:"source_ref"`
	ValidFrom    uint64   `json:"valid_from"`
	ValidTo      uint64   `json:"valid_to"`
	SupersededBy *string  `json:"superseded_by"`
	Tags         []string `json:"tags"`
}

// QueryResponse mirrors the JSON returned by `POST /v1/query`.
type QueryResponse struct {
	Status        string         `json:"status"`
	Namespace     string         `json:"namespace"`
	IncludeGlobal bool           `json:"include_global"`
	BestHit       *HTTPQueryHit  `json:"best_hit"`
	Hits          []HTTPQueryHit `json:"hits"`
	MemoryQueryUs float64        `json:"memory_query_us"`
	EncodeMs      float64        `json:"encode_ms"`
}

// HTTPCompactTurn describes one turn for `POST /v1/compact`.
type HTTPCompactTurn struct {
	TurnID     string  `json:"turn_id"`
	Role       string  `json:"role"`
	Kind       string  `json:"kind"`
	Text       string  `json:"text"`
	TokenCount int     `json:"token_count,omitempty"`
	SourceRef  string  `json:"source_ref,omitempty"`
	Lam        any     `json:"lam,omitempty"`
}

// HTTPCompactRequest mirrors `POST /v1/compact`.
type HTTPCompactRequest struct {
	Turns             []HTTPCompactTurn `json:"turns"`
	TargetTokenBudget int               `json:"target_token_budget,omitempty"`
	KeepRecentTurns   int               `json:"keep_recent_turns,omitempty"`
	EnableChangeGuard *bool             `json:"enable_change_guard,omitempty"`
	EnablePointerize  *bool             `json:"enable_pointerize,omitempty"`
}

// HTTPCompactedTurn mirrors one turn in the `/v1/compact` response.
type HTTPCompactedTurn struct {
	TurnID       string  `json:"turn_id"`
	Role         string  `json:"role"`
	Kind         string  `json:"kind"`
	Action       string  `json:"action"`
	Text         string  `json:"text"`
	OrigTokens   int     `json:"orig_tokens"`
	OutTokens    int     `json:"out_tokens"`
	SourceRef    string  `json:"source_ref"`
	SupersededBy *string `json:"superseded_by"`
	Truncated    bool    `json:"truncated,omitempty"`
}

// HTTPCompactResponse mirrors `POST /v1/compact`.
type HTTPCompactResponse struct {
	Turns             []HTTPCompactedTurn `json:"turns"`
	OrigTotalTokens   int                 `json:"orig_total_tokens"`
	OutTotalTokens    int                 `json:"out_total_tokens"`
	TargetTokenBudget int                 `json:"target_token_budget"`
	KeptVerbatimCount int                 `json:"kept_verbatim_count"`
	PointerizedCount  int                 `json:"pointerized_count"`
	DroppedCount      int                 `json:"dropped_count"`
	SupersededCount   int                 `json:"superseded_count"`
	ElapsedUs         float64             `json:"elapsed_us"`
}

// APIError is returned when the daemon responds with a non-2xx HTTP status.
type APIError struct {
	StatusCode int
	Body       string
}

func (e *APIError) Error() string {
	return fmt.Sprintf("sense http %d: %s", e.StatusCode, e.Body)
}

func (c *HTTPClient) doJSON(ctx context.Context, method, path string, reqBody any, out any) error {
	var bodyReader io.Reader
	if reqBody != nil {
		raw, err := json.Marshal(reqBody)
		if err != nil {
			return fmt.Errorf("sense: marshal request: %w", err)
		}
		bodyReader = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.baseURL+path, bodyReader)
	if err != nil {
		return fmt.Errorf("sense: build request: %w", err)
	}
	if reqBody != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}

	resp, err := c.client.Do(req)
	if err != nil {
		return fmt.Errorf("sense: http call failed: %w", err)
	}
	defer resp.Body.Close()

	respBytes, err := io.ReadAll(io.LimitReader(resp.Body, 4*1024*1024))
	if err != nil {
		return fmt.Errorf("sense: read response: %w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return &APIError{StatusCode: resp.StatusCode, Body: string(respBytes)}
	}
	if out != nil {
		if err := json.Unmarshal(respBytes, out); err != nil {
			return fmt.Errorf("sense: decode response: %w", err)
		}
	}
	return nil
}

// Health checks daemon liveness and runtime metadata.
func (c *HTTPClient) Health(ctx context.Context) (*HealthResponse, error) {
	var out HealthResponse
	if err := c.doJSON(ctx, http.MethodGet, "/health", nil, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// Write stores a fact into SENSE 3-mode bi-temporal memory.
func (c *HTTPClient) Write(ctx context.Context, req WriteRequest) (*WriteResponse, error) {
	var out WriteResponse
	if err := c.doJSON(ctx, http.MethodPost, "/v1/write", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// Delete removes a fact from a namespace and appends a WAL tombstone.
func (c *HTTPClient) Delete(ctx context.Context, namespace, factID string) (*DeleteResponse, error) {
	q := url.Values{}
	if namespace != "" {
		q.Set("namespace", namespace)
	}
	q.Set("fact_id", factID)
	var out DeleteResponse
	if err := c.doJSON(ctx, http.MethodDelete, "/v1/fact?"+q.Encode(), nil, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// Query retrieves relevant facts via Hybrid BM25+RRF + 2-Hop CSR Graph + SIMD.
func (c *HTTPClient) Query(ctx context.Context, req QueryRequest) (*QueryResponse, error) {
	var out QueryResponse
	if err := c.doJSON(ctx, http.MethodPost, "/v1/query", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// Compact runs the 1ms zero-LLM turn-level context compactor.
func (c *HTTPClient) Compact(ctx context.Context, req HTTPCompactRequest) (*HTTPCompactResponse, error) {
	var out HTTPCompactResponse
	if err := c.doJSON(ctx, http.MethodPost, "/v1/compact", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// Stats returns per-namespace or daemon-wide statistics.
func (c *HTTPClient) Stats(ctx context.Context, namespace string) (map[string]any, error) {
	path := "/v1/stats"
	if namespace != "" {
		path += "?namespace=" + url.QueryEscape(namespace)
	}
	var out map[string]any
	if err := c.doJSON(ctx, http.MethodGet, path, nil, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// Namespaces lists all known hot & cold namespaces.
func (c *HTTPClient) Namespaces(ctx context.Context) (map[string]any, error) {
	var out map[string]any
	if err := c.doJSON(ctx, http.MethodGet, "/v1/namespaces", nil, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// Snapshot atomically flushes SSNP v3 snapshot(s) + SWAL v1 to disk.
func (c *HTTPClient) Snapshot(ctx context.Context, namespace string) (map[string]any, error) {
	body := map[string]any{}
	if namespace != "" {
		body["namespace"] = namespace
	}
	var out map[string]any
	if err := c.doJSON(ctx, http.MethodPost, "/v1/snapshot", body, &out); err != nil {
		return nil, err
	}
	return out, nil
}
