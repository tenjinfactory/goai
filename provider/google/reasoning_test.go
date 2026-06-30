package google

import "testing"

// TestReasoningEffortThinkingConfig verifies the canonical reasoning-effort scale
// maps onto Gemini thinkingLevel tiers, mirroring LiteLLM's
// _map_reasoning_effort_to_thinking_level: gemini-3-flash exposes "minimal",
// other gemini-3 models clamp it up to "low"; "medium" stays "medium" only on
// flash / gemini-3.1-pro-preview and clamps up to "high" elsewhere; "max"
// collapses to "high"; non-gemini-3 and unknown values return nil. includeThoughts
// is true for every active tier and false only for "none".
func TestReasoningEffortThinkingConfig(t *testing.T) {
	tests := []struct {
		name        string
		model       string
		effort      string
		wantLevel   any // nil means expect a nil config
		wantInclude bool
	}{
		{"flash minimal", "gemini-3.1-flash-lite", "minimal", "minimal", true},
		{"pro minimal clamps to low", "gemini-3-pro", "minimal", "low", true},
		{"low", "gemini-3.1-flash-lite", "low", "low", true},
		{"flash medium", "gemini-3.1-flash-lite", "medium", "medium", true},
		{"3.1-pro medium stays medium", "gemini-3.1-pro-preview", "medium", "medium", true},
		{"plain pro medium clamps to high", "gemini-3-pro", "medium", "high", true},
		{"high", "gemini-3.1-flash-lite", "high", "high", true},
		{"max collapses to high", "gemini-3.1-flash-lite", "max", "high", true},
		{"none flash -> minimal, thoughts off", "gemini-3.1-flash-lite", "none", "minimal", false},
		{"none pro -> low, thoughts off", "gemini-3-pro", "none", "low", false},
		{"non-gemini-3 returns nil", "gemini-2.5-flash-lite", "high", nil, false},
		{"unknown effort returns nil", "gemini-3.1-flash-lite", "bananas", nil, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := reasoningEffortThinkingConfig(tc.model, tc.effort)
			if tc.wantLevel == nil {
				if got != nil {
					t.Fatalf("got %v, want nil", got)
				}
				return
			}
			if got == nil {
				t.Fatalf("got nil, want thinkingLevel=%v", tc.wantLevel)
			}
			if got["thinkingLevel"] != tc.wantLevel {
				t.Errorf("thinkingLevel = %v, want %v", got["thinkingLevel"], tc.wantLevel)
			}
			if got["includeThoughts"] != tc.wantInclude {
				t.Errorf("includeThoughts = %v, want %v", got["includeThoughts"], tc.wantInclude)
			}
		})
	}
}
