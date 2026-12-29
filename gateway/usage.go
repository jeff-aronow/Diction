package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"log"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/DictionLabs/Diction/gateway/core"
)

// coreVersion is the build string the /health endpoint reports.
func coreVersion() string {
	if core.Version == "" {
		return "dev"
	}
	return core.Version
}

// Langfuse usage reporting for the text-LLM lane.
//
// One OTLP span per chat-completions call: a Langfuse "generation" carrying the
// operation, the model name and the token counts the provider billed. The
// dictation text and the model's answer are NOT sent — input/output never touch
// the trace. That is deliberate: the point is metering, not content capture.
//
// Enabled only when LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY
// are all set. With any of them missing the reporter is nil and every call is a
// no-op, so an install with no Langfuse credentials behaves exactly as before.

const (
	langfuseTraceName = "Diction dictation"
	langfuseTag       = "diction"
)

type usageReporter struct {
	endpoint string
	auth     string
	client   *http.Client
}

// usage is the process-wide reporter, built once from the environment.
var usage = newUsageReporter()

func newUsageReporter() *usageReporter {
	host := strings.TrimSpace(os.Getenv("LANGFUSE_HOST"))
	pub := strings.TrimSpace(os.Getenv("LANGFUSE_PUBLIC_KEY"))
	sec := strings.TrimSpace(os.Getenv("LANGFUSE_SECRET_KEY"))
	if host == "" || pub == "" || sec == "" {
		return nil
	}
	return &usageReporter{
		endpoint: strings.TrimRight(host, "/") + "/api/public/otel/v1/traces",
		auth:     "Basic " + base64.StdEncoding.EncodeToString([]byte(pub+":"+sec)),
		client:   &http.Client{Timeout: 5 * time.Second},
	}
}

// llmUsage is the token split Langfuse prices.
type llmUsage struct {
	Input  int
	Output int
}

// opKey carries the operation name (cleanup, summarize, suggest, ...) from the
// public handler down to callLLM, so one LLM entry point can report them all.
type opKey struct{}

func withLLMOp(ctx context.Context, op string) context.Context {
	return context.WithValue(ctx, opKey{}, op)
}

func llmOpFrom(ctx context.Context) string {
	if ctx != nil {
		if op, ok := ctx.Value(opKey{}).(string); ok && op != "" {
			return op
		}
	}
	return "text"
}

func otelString(v string) map[string]any { return map[string]any{"stringValue": v} }

func otelInt(v int) map[string]any { return map[string]any{"intValue": strconv.Itoa(v)} }

func otelAttr(key string, value map[string]any) map[string]any {
	return map[string]any{"key": key, "value": value}
}

func randomHex(nBytes int) string {
	b := make([]byte, nBytes)
	if _, err := rand.Read(b); err != nil {
		return strings.Repeat("0", nBytes*2)
	}
	return hex.EncodeToString(b)
}

// buildUsagePayload makes the OTLP/HTTP JSON body for one generation span.
func buildUsagePayload(op, model string, start, end time.Time, u llmUsage) []byte {
	usageDetails, _ := json.Marshal(map[string]int{"input": u.Input, "output": u.Output})
	span := map[string]any{
		"traceId":           randomHex(16),
		"spanId":            randomHex(8),
		"name":              "diction." + op,
		"kind":              3,
		"startTimeUnixNano": strconv.FormatInt(start.UnixNano(), 10),
		"endTimeUnixNano":   strconv.FormatInt(end.UnixNano(), 10),
		"status":            map[string]any{"code": 1},
		"attributes": []any{
			otelAttr("langfuse.observation.type", otelString("generation")),
			otelAttr("langfuse.trace.name", otelString(langfuseTraceName)),
			otelAttr("langfuse.trace.tags", map[string]any{
				"arrayValue": map[string]any{"values": []any{otelString(langfuseTag)}},
			}),
			otelAttr("langfuse.observation.model.name", otelString(model)),
			otelAttr("langfuse.observation.usage_details", otelString(string(usageDetails))),
			otelAttr("gen_ai.request.model", otelString(model)),
			otelAttr("gen_ai.usage.input_tokens", otelInt(u.Input)),
			otelAttr("gen_ai.usage.output_tokens", otelInt(u.Output)),
		},
	}
	payload := map[string]any{
		"resourceSpans": []any{map[string]any{
			"resource": map[string]any{"attributes": []any{
				otelAttr("service.name", otelString("diction-gateway")),
				otelAttr("service.version", otelString(coreVersion())),
			}},
			"scopeSpans": []any{map[string]any{
				"scope": map[string]any{"name": "diction-gateway", "version": coreVersion()},
				"spans": []any{span},
			}},
		}},
	}
	body, _ := json.Marshal(payload)
	return body
}

// post sends one payload; tests call it directly, report() calls it in a goroutine.
func (r *usageReporter) post(body []byte) error {
	req, err := http.NewRequest(http.MethodPost, r.endpoint, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", r.auth)
	req.Header.Set("x-langfuse-ingestion-version", "4")
	resp, err := r.client.Do(req)
	if err != nil {
		return err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return &otelStatusError{Status: resp.StatusCode}
	}
	return nil
}

type otelStatusError struct{ Status int }

func (e *otelStatusError) Error() string {
	return "langfuse otel ingest returned HTTP " + strconv.Itoa(e.Status)
}

// report fires a usage span in the background: telemetry must never delay or
// fail the dictation request itself.
func (r *usageReporter) report(op, model string, start, end time.Time, u llmUsage) {
	if r == nil || (u.Input == 0 && u.Output == 0) {
		return
	}
	body := buildUsagePayload(op, model, start, end, u)
	go func() {
		if err := r.post(body); err != nil {
			log.Printf("langfuse usage report: %v", err)
		}
	}()
}
