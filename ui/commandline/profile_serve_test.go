// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package commandline

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestPerfettoTraceHandler(t *testing.T) {
	traceData := []byte(`{"traceEvents":[]}`)
	handler := newPerfettoTraceHandler("my_trace.json.gz", traceData)

	t.Run("LauncherHTML", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/", nil)
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)

		if rec.Code != http.StatusOK {
			t.Fatalf("GET /: got status %d, want 200", rec.Code)
		}
		if ct := rec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "text/html") {
			t.Errorf("GET /: unexpected Content-Type %q", ct)
		}
		body := rec.Body.String()
		for _, want := range []string{
			`data-ui-origin="https://ui.perfetto.dev"`,
			`data-fname="my_trace.json.gz"`,
			`data-trace-path="/my_trace.json.gz"`,
			`win.postMessage('PING', uiOrigin)`,
			`perfetto: {`,
		} {
			if !strings.Contains(body, want) {
				t.Errorf("GET /: expected launcher HTML to contain %q", want)
			}
		}
	})

	t.Run("TraceDownloadAndCORS", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/my_trace.json.gz", nil)
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)

		if rec.Code != http.StatusOK {
			t.Fatalf("GET /my_trace.json.gz: got status %d, want 200", rec.Code)
		}
		if got := rec.Header().Get("Access-Control-Allow-Origin"); got != "https://ui.perfetto.dev" {
			t.Errorf("Access-Control-Allow-Origin = %q, want https://ui.perfetto.dev", got)
		}
		if got := rec.Header().Get("Access-Control-Allow-Private-Network"); got != "true" {
			t.Errorf("Access-Control-Allow-Private-Network = %q, want true", got)
		}
		if !bytes.Equal(rec.Body.Bytes(), traceData) {
			t.Errorf("body mismatch: got %q, want %q", rec.Body.Bytes(), traceData)
		}
	})

	t.Run("OptionsPreflight", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodOptions, "/my_trace.json.gz", nil)
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)

		if rec.Code != http.StatusNoContent {
			t.Fatalf("OPTIONS /my_trace.json.gz: got status %d, want 204", rec.Code)
		}
		if got := rec.Header().Get("Access-Control-Allow-Private-Network"); got != "true" {
			t.Errorf("OPTIONS Access-Control-Allow-Private-Network = %q, want true", got)
		}
	})

	t.Run("NotFound", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/other.json", nil)
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)

		if rec.Code != http.StatusNotFound {
			t.Fatalf("GET /other.json: got status %d, want 404", rec.Code)
		}
	})
}
