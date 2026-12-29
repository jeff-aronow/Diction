package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestUsageReporter_DisabledWithoutEnv(t *testing.T) {
	t.Setenv("LANGFUSE_HOST", "")
	t.Setenv("LANGFUSE_PUBLIC_KEY", "")
	t.Setenv("LANGFUSE_SECRET_KEY", "")
	if newUsageReporter() != nil {
		t.Fatal("expected nil reporter when the Langfuse env is incomplete")
	}
	// A nil reporter must be a safe no-op.
	var r *usageReporter
	r.report("cleanup", "m", time.Now(), time.Now(), llmUsage{Input: 1, Output: 1})
}

func TestBuildUsagePayload(t *testing.T) {
	start := time.Date(2026, 12, 29, 23, 0, 0, 0, time.UTC)
	end := start.Add(1500 * time.Millisecond)
	body := buildUsagePayload("cleanup", "deepseek-v4.1-flash", start, end, llmUsage{Input: 558, Output: 32})

	var doc map[string]any
	if err := json.Unmarshal(body, &doc); err != nil {
		t.Fatalf("payload not JSON: %v", err)
	}
	rs := doc["resourceSpans"].([]any)[0].(map[string]any)
	scope := rs["scopeSpans"].([]any)[0].(map[string]any)
	span := scope["spans"].([]any)[0].(map[string]any)

	if span["name"] != "diction.cleanup" {
		t.Errorf("span name: got %v", span["name"])
	}
	if span["traceId"] == "" || span["spanId"] == "" {
		t.Error("missing traceId/spanId")
	}
	if span["startTimeUnixNano"] != strconv.FormatInt(start.UnixNano(), 10) {
		t.Errorf("startTimeUnixNano: got %v", span["startTimeUnixNano"])
	}
	if span["endTimeUnixNano"] != strconv.FormatInt(end.UnixNano(), 10) {
		t.Errorf("endTimeUnixNano: got %v", span["endTimeUnixNano"])
	}

	attrs := map[string]any{}
	for _, a := range span["attributes"].([]any) {
		m := a.(map[string]any)
		v := m["value"].(map[string]any)
		if s, ok := v["stringValue"]; ok {
			attrs[m["key"].(string)] = s
		} else if n, ok := v["intValue"]; ok {
			attrs[m["key"].(string)] = n
		} else {
			attrs[m["key"].(string)] = v
		}
	}
	want := map[string]any{
		"langfuse.observation.type":          "generation",
		"langfuse.trace.name":                "Diction dictation",
		"langfuse.observation.model.name":    "deepseek-v4.1-flash",
		"langfuse.observation.usage_details": `{"input":558,"output":32}`,
		"gen_ai.usage.input_tokens":          "558",
		"gen_ai.usage.output_tokens":         "32",
	}
	for k, v := range want {
		if attrs[k] != v {
			t.Errorf("attr %s: got %v want %v", k, attrs[k], v)
		}
	}
	tags := attrs["langfuse.trace.tags"].(map[string]any)["arrayValue"].(map[string]any)["values"].([]any)
	if len(tags) != 1 || tags[0].(map[string]any)["stringValue"] != "diction" {
		t.Errorf("tags: got %v", tags)
	}
	if _, has := attrs["langfuse.observation.input"]; has {
		t.Error("dictation text must never be sent as observation input")
	}
	if _, has := attrs["langfuse.observation.output"]; has {
		t.Error("model answer must never be sent as observation output")
	}

	res := map[string]string{}
	for _, a := range rs["resource"].(map[string]any)["attributes"].([]any) {
		m := a.(map[string]any)
		res[m["key"].(string)] = m["value"].(map[string]any)["stringValue"].(string)
	}
	if res["service.name"] != "diction-gateway" {
		t.Errorf("service.name: got %q", res["service.name"])
	}
}

func TestUsageReporter_Post(t *testing.T) {
	var gotAuth, gotMethod, gotPath, gotVersion, gotType string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		gotMethod = r.Method
		gotPath = r.URL.Path
		gotVersion = r.Header.Get("x-langfuse-ingestion-version")
		gotType = r.Header.Get("Content-Type")
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	t.Setenv("LANGFUSE_HOST", srv.URL+"/")
	t.Setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
	t.Setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
	r := newUsageReporter()
	if r == nil {
		t.Fatal("reporter nil with all env set")
	}
	if r.endpoint != srv.URL+"/api/public/otel/v1/traces" {
		t.Errorf("endpoint: got %q", r.endpoint)
	}
	start := time.Now()
	if err := r.post(buildUsagePayload("cleanup", "m", start, start, llmUsage{Input: 1, Output: 1})); err != nil {
		t.Fatalf("post: %v", err)
	}
	if gotMethod != http.MethodPost || gotPath != "/api/public/otel/v1/traces" {
		t.Errorf("request: %s %s", gotMethod, gotPath)
	}
	if !strings.HasPrefix(gotAuth, "Basic ") {
		t.Errorf("auth header: %q", gotAuth)
	}
	if gotVersion != "4" || gotType != "application/json" {
		t.Errorf("headers: version=%q type=%q", gotVersion, gotType)
	}
}

func TestCallLLM_ReportsUsage(t *testing.T) {
	llmSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"choices":[{"message":{"content":"fixed text"},"finish_reason":"stop"}],`+
			`"usage":{"prompt_tokens":120,"completion_tokens":15,"total_tokens":135}}`)
	}))
	defer llmSrv.Close()

	type captured struct {
		auth string
		body []byte
	}
	ch := make(chan captured, 4)
	lfSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		ch <- captured{auth: r.Header.Get("Authorization"), body: b}
		w.WriteHeader(http.StatusOK)
	}))
	defer lfSrv.Close()

	t.Setenv("LANGFUSE_HOST", lfSrv.URL)
	t.Setenv("LANGFUSE_PUBLIC_KEY", "pk")
	t.Setenv("LANGFUSE_SECRET_KEY", "sk")
	old := usage
	usage = newUsageReporter()
	defer func() { usage = old }()

	cfg := llmConfig{Enabled: true, APIKey: "test", BaseURL: llmSrv.URL, Model: "test-model", Prompt: "Clean up."}
	if _, err := cfg.process(context.Background(), "hello there"); err != nil {
		t.Fatalf("process: %v", err)
	}

	var c captured
	select {
	case c = <-ch:
	case <-time.After(2 * time.Second):
		t.Fatal("no usage report arrived")
	}
	if !strings.HasPrefix(c.auth, "Basic ") {
		t.Errorf("auth: %q", c.auth)
	}
	if !strings.Contains(string(c.body), `"name":"diction.cleanup"`) {
		t.Errorf("span name missing: %s", c.body)
	}
	if !strings.Contains(string(c.body), `"test-model"`) {
		t.Errorf("model missing: %s", c.body)
	}
	if !strings.Contains(string(c.body), `{\"input\":120,\"output\":15}`) {
		t.Errorf("usage missing: %s", c.body)
	}
}

func TestUsageReporter_ConcurrentReports(t *testing.T) {
	var mu sync.Mutex
	n := 0
	lfSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		n++
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
	}))
	defer lfSrv.Close()
	t.Setenv("LANGFUSE_HOST", lfSrv.URL)
	t.Setenv("LANGFUSE_PUBLIC_KEY", "pk")
	t.Setenv("LANGFUSE_SECRET_KEY", "sk")
	r := newUsageReporter()
	for i := 0; i < 5; i++ {
		r.report("cleanup", "m", time.Now(), time.Now(), llmUsage{Input: 1, Output: 1})
	}
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		mu.Lock()
		if n == 5 {
			mu.Unlock()
			return
		}
		mu.Unlock()
		time.Sleep(10 * time.Millisecond)
	}
	t.Errorf("expected 5 reports, got %d", n)
}
