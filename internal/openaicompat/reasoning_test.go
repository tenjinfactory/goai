package openaicompat

import (
	"encoding/json"
	"testing"

	"github.com/tenjinfactory/goai/provider"
)

// userMsg is a minimal single-turn message slice for request tests.
func userMsg(text string) []provider.Message {
	return []provider.Message{
		{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: text}}},
	}
}

// TestApplyReasoningEffort_DeepSeek verifies the current DeepSeek thinking-mode
// contract: omission keeps the enabled-by-default provider behavior, "none"
// explicitly disables thinking, and active values use high/max effort.
func TestApplyReasoningEffort_DeepSeek(t *testing.T) {
	tests := []struct {
		effort       string
		wantThinking string
		wantEffort   string
		wantNoThink  bool
	}{
		{"high", "enabled", "high", false},
		{"medium", "enabled", "high", false},
		{"", "", "", true},
		{"none", "disabled", "", false},
	}
	for _, tc := range tests {
		t.Run("effort="+tc.effort, func(t *testing.T) {
			params := provider.GenerateParams{Messages: userMsg("hi"), ReasoningEffort: tc.effort}
			body := BuildRequest(params, "deepseek-v4-flash", false, RequestConfig{ProviderID: "deepseek", IncludeReasoningContent: true})

			if tc.wantNoThink {
				if _, ok := body["thinking"]; ok {
					t.Errorf("effort=%q: expected no thinking field, got %v", tc.effort, body["thinking"])
				}
			} else {
				th, ok := body["thinking"].(map[string]any)
				if !ok || th["type"] != tc.wantThinking {
					t.Errorf("effort=%q: thinking = %v, want type=%q", tc.effort, body["thinking"], tc.wantThinking)
				}
			}
			if tc.wantEffort == "" {
				if _, ok := body["reasoning_effort"]; ok {
					t.Errorf("effort=%q: unexpected reasoning_effort %v", tc.effort, body["reasoning_effort"])
				}
			} else if body["reasoning_effort"] != tc.wantEffort {
				t.Errorf("effort=%q: reasoning_effort = %v, want %q", tc.effort, body["reasoning_effort"], tc.wantEffort)
			}
		})
	}
}

// TestApplyReasoningEffort_OpenRouter verifies OpenRouter forwards reasoning_effort
// verbatim when enabled and sends nothing for ""/"none". Mirrors LiteLLM
// OpenrouterConfig (pass-through; OpenRouter normalises it upstream).
func TestApplyReasoningEffort_OpenRouter(t *testing.T) {
	tests := []struct {
		effort     string
		wantEffort any
	}{
		{"high", "high"},
		{"low", "low"},
		{"", nil},
		{"none", nil},
	}
	for _, tc := range tests {
		t.Run("effort="+tc.effort, func(t *testing.T) {
			params := provider.GenerateParams{Messages: userMsg("hi"), ReasoningEffort: tc.effort}
			body := BuildRequest(params, "deepseek/deepseek-chat", false, RequestConfig{ProviderID: "openrouter"})

			if tc.wantEffort == nil {
				if _, ok := body["reasoning_effort"]; ok {
					t.Errorf("effort=%q: expected no reasoning_effort, got %v", tc.effort, body["reasoning_effort"])
				}
			} else if body["reasoning_effort"] != tc.wantEffort {
				t.Errorf("effort=%q: reasoning_effort = %v, want %v", tc.effort, body["reasoning_effort"], tc.wantEffort)
			}
			// OpenRouter never emits the DeepSeek-native thinking blob.
			if _, ok := body["thinking"]; ok {
				t.Errorf("effort=%q: OpenRouter must not send thinking, got %v", tc.effort, body["thinking"])
			}
		})
	}
}

// TestFillDeepSeekReasoningContent verifies that request conversion passes real
// reasoning_content back and never fabricates a placeholder for missing history.
func TestFillDeepSeekReasoningContent(t *testing.T) {
	msgs := []provider.Message{
		{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "q1"}}},
		// Assistant turn with a tool call but no reasoning stays missing. The API
		// must reject incomplete replay rather than receive invented reasoning.
		{Role: provider.RoleAssistant, Content: []provider.Part{
			{Type: provider.PartToolCall, ToolCallID: "c1", ToolName: "t", ToolInput: json.RawMessage(`{}`)},
		}},
		{Role: provider.RoleTool, Content: []provider.Part{{Type: provider.PartToolResult, ToolCallID: "c1", Text: "ok"}}},
		// assistant turn that already carries reasoning -> must be preserved.
		{Role: provider.RoleAssistant, Content: []provider.Part{
			{Type: provider.PartReasoning, Text: "real reasoning"},
			{Type: provider.PartText, Text: "answer"},
		}},
	}

	t.Run("deepseek preserves only real reasoning", func(t *testing.T) {
		body := BuildRequest(provider.GenerateParams{Messages: msgs, ReasoningEffort: "high"}, "deepseek-v4-flash", false, RequestConfig{ProviderID: "deepseek", IncludeReasoningContent: true})
		wire := body["messages"].([]map[string]any)
		var assistants []map[string]any
		for _, m := range wire {
			if m["role"] == "assistant" {
				assistants = append(assistants, m)
			}
		}
		if len(assistants) != 2 {
			t.Fatalf("want 2 assistant messages, got %d", len(assistants))
		}
		if _, ok := assistants[0]["reasoning_content"]; ok {
			t.Errorf("missing-reasoning assistant: fabricated reasoning_content = %q", assistants[0]["reasoning_content"])
		}
		if assistants[1]["reasoning_content"] != "real reasoning" {
			t.Errorf("real-reasoning assistant: reasoning_content = %q, want preserved", assistants[1]["reasoning_content"])
		}
	})

	t.Run("no fabricated reasoning with provider default", func(t *testing.T) {
		body := BuildRequest(provider.GenerateParams{Messages: msgs}, "deepseek-v4-flash", false, RequestConfig{ProviderID: "deepseek", IncludeReasoningContent: true})
		for _, m := range body["messages"].([]map[string]any) {
			if m["role"] == "assistant" {
				if rc, ok := m["reasoning_content"]; ok && rc == " " {
					t.Error("thinking off: must not backfill placeholder reasoning_content")
				}
			}
		}
	})

	t.Run("no backfill for non-deepseek", func(t *testing.T) {
		body := BuildRequest(provider.GenerateParams{Messages: msgs, ReasoningEffort: "high"}, "deepseek/deepseek-chat", false, RequestConfig{ProviderID: "openrouter"})
		for _, m := range body["messages"].([]map[string]any) {
			if m["role"] == "assistant" {
				if rc, ok := m["reasoning_content"]; ok && rc == " " {
					t.Error("openrouter: must not backfill DeepSeek reasoning placeholder")
				}
			}
		}
	})
}

// TestParseResponse_ReasoningFallback verifies the response reasoning normalisation:
// reasoning_content wins, but OpenRouter's `reasoning` field is used when
// reasoning_content is absent. Mirrors LiteLLM aliasing reasoning -> reasoning_content.
func TestParseResponse_ReasoningFallback(t *testing.T) {
	t.Run("openrouter reasoning field", func(t *testing.T) {
		raw := `{"choices":[{"message":{"role":"assistant","content":"hi","reasoning":"because"},"finish_reason":"stop"}]}`
		res, err := ParseResponse([]byte(raw))
		if err != nil {
			t.Fatal(err)
		}
		if res.Reasoning != "because" {
			t.Errorf("Reasoning = %q, want %q", res.Reasoning, "because")
		}
	})

	t.Run("reasoning_content takes precedence", func(t *testing.T) {
		raw := `{"choices":[{"message":{"role":"assistant","content":"hi","reasoning_content":"native","reasoning":"alias"},"finish_reason":"stop"}]}`
		res, err := ParseResponse([]byte(raw))
		if err != nil {
			t.Fatal(err)
		}
		if res.Reasoning != "native" {
			t.Errorf("Reasoning = %q, want reasoning_content to win", res.Reasoning)
		}
	})
}
