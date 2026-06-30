// Package openaicompat provides shared request building and response parsing
// for OpenAI-compatible API providers (OpenAI, OpenRouter, Groq, DeepInfra, etc.).
//
// Provider-specific packages call BuildRequest to construct the wire format,
// and ParseStream/ParseResponse to decode responses into GoAI provider types.
package openaicompat

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/tenjinfactory/goai"
	"github.com/tenjinfactory/goai/internal/sse"
	"github.com/tenjinfactory/goai/provider"
)

// openAIKnownKeys lists provider option keys that applyProviderOptions handles
// explicitly and that must not be forwarded verbatim in the passthrough loop.
// Allocated once at package init to avoid per-request map allocation.
var openAIKnownKeys = map[string]bool{
	"structuredOutputs": true,
	"strictJsonSchema":  true,
	"useResponsesAPI":   true,
	"parallelToolCalls": true,
	"user":              true,
	"logprobs":          true,
	"metadata":          true,
	"safetyIdentifier":  true,
	"store":             true,
	"serviceTier":       true,
}

// openAIProtectedKeys lists wire-format keys that must not be overwritten by
// provider option passthrough. Allocated once at package init to avoid
// per-request map allocation.
var openAIProtectedKeys = map[string]bool{
	"model": true, "stream": true, "messages": true,
	"max_tokens": true, "max_completion_tokens": true,
	"temperature": true, "top_p": true, "stop": true,
	"seed": true, "frequency_penalty": true, "presence_penalty": true,
	"tools": true, "tool_choice": true, "response_format": true,
}

// RequestConfig holds provider-specific settings for building requests.
type RequestConfig struct {
	// IncludeStreamOptions adds stream_options.include_usage to the request.
	IncludeStreamOptions bool

	// ExtraBody contains provider-specific fields to merge into the request body.
	ExtraBody map[string]any

	// OmitToolStrict suppresses the "strict" field on function tool objects.
	// Set for providers on standard (non-beta) endpoints that do not honor strict.
	OmitToolStrict bool

	// ProviderID identifies the calling provider (e.g. "deepseek", "openrouter").
	// BuildRequest uses it to translate GenerateParams.ReasoningEffort into the
	// provider's native wire shape. Empty falls back to the OpenAI-style
	// reasoning_effort field.
	ProviderID string
}

// BuildRequest creates a standard OpenAI chat/completions request body.
func BuildRequest(params provider.GenerateParams, modelID string, streaming bool, cfg RequestConfig) map[string]any {
	body := map[string]any{
		"model":  modelID,
		"stream": streaming,
	}

	if params.MaxOutputTokens > 0 {
		body["max_tokens"] = params.MaxOutputTokens
	}

	if streaming && cfg.IncludeStreamOptions {
		body["stream_options"] = map[string]any{
			"include_usage": true,
		}
	}

	// Messages
	messages := ConvertMessages(params.Messages, params.System)
	if cfg.ProviderID == "deepseek" && reasoningEnabled(params.ReasoningEffort) {
		// DeepSeek thinking mode rejects the request ("The reasoning_content in
		// the thinking mode must be passed back to the API") if a prior assistant
		// message lacks reasoning_content. Backfill a single-space placeholder for
		// any assistant turn missing it. Mirrors LiteLLM DeepSeekChatConfig
		// ._fill_reasoning_content, guarded by thinking being active.
		messages = withDeepSeekReasoningContent(messages)
	}
	body["messages"] = messages

	// Extract structuredOutputs and strictJsonSchema once -- used by both tools and response format.
	structuredOutputs := true // default true, matching Vercel
	strictJSON := false       // default false, matching Vercel
	if v, ok := params.ProviderOptions["structuredOutputs"]; ok {
		if b, ok := v.(bool); ok {
			structuredOutputs = b
		}
	}
	if v, ok := params.ProviderOptions["strictJsonSchema"]; ok {
		if b, ok := v.(bool); ok {
			strictJSON = b
		}
	}

	// Tools -- with optional strict JSON schema support via ProviderOptions.
	// Provider-defined tools (ProviderDefinedType != "") are sent as {"type": providerType, ...opts}
	// matching Groq's browser_search and similar provider tool formats.
	if len(params.Tools) > 0 {
		tools := make([]map[string]any, len(params.Tools))
		for i, t := range params.Tools {
			if t.ProviderDefinedType != "" {
				// Provider-defined tool -- send type + options as flat object.
				tool := map[string]any{
					"type": t.ProviderDefinedType,
				}
				for k, v := range t.ProviderDefinedOptions {
					tool[k] = v
				}
				tools[i] = tool
			} else {
				// Regular function tool.
				var schema any
				if err := json.Unmarshal(t.InputSchema, &schema); err != nil {
					schema = map[string]any{}
				}
				fn := map[string]any{
					"name":        t.Name,
					"description": t.Description,
					"parameters":  schema,
				}
				if structuredOutputs && !cfg.OmitToolStrict {
					fn["strict"] = strictJSON
				}
				tools[i] = map[string]any{
					"type":     "function",
					"function": fn,
				}
			}
		}
		body["tools"] = tools
	}

	// Tool choice
	if params.ToolChoice != "" {
		switch params.ToolChoice {
		case "auto", "none", "required":
			body["tool_choice"] = params.ToolChoice
		default:
			// Specific tool name
			body["tool_choice"] = map[string]any{
				"type": "function",
				"function": map[string]any{
					"name": params.ToolChoice,
				},
			}
		}
	}

	// Temperature
	if params.Temperature != nil {
		body["temperature"] = *params.Temperature
	}
	if params.TopP != nil {
		body["top_p"] = *params.TopP
	}
	if params.TopK != nil {
		body["top_k"] = *params.TopK
	}
	if params.FrequencyPenalty != nil {
		body["frequency_penalty"] = *params.FrequencyPenalty
	}
	if params.PresencePenalty != nil {
		body["presence_penalty"] = *params.PresencePenalty
	}
	if params.Seed != nil {
		body["seed"] = *params.Seed
	}

	// Stop sequences
	if len(params.StopSequences) > 0 {
		body["stop"] = params.StopSequences
	}

	// Extra body (provider-specific)
	for k, v := range cfg.ExtraBody {
		body[k] = v
	}

	// Provider options passthrough -- maps known provider options to wire format,
	// then passes through any remaining arbitrary fields.
	applyProviderOptions(body, params.ProviderOptions)

	// Reasoning effort -- translate the canonical scale into this provider's
	// native wire shape. Runs after applyProviderOptions so the typed field is
	// authoritative over any stray reasoning_effort passed via ProviderOptions.
	applyReasoningEffort(body, params.ReasoningEffort, cfg.ProviderID)

	// Response format (structured output / JSON mode).
	if params.ResponseFormat != nil {
		schemaSet := false
		if structuredOutputs && len(params.ResponseFormat.Schema) > 0 {
			var schema any
			if err := json.Unmarshal(params.ResponseFormat.Schema, &schema); err == nil {
				body["response_format"] = map[string]any{
					"type": "json_schema",
					"json_schema": map[string]any{
						"name":   params.ResponseFormat.Name,
						"schema": schema,
						"strict": strictJSON,
					},
				}
				schemaSet = true
			}
		}
		if !schemaSet {
			// Schema-less JSON mode (json_object) -- item 7.
			body["response_format"] = map[string]any{
				"type": "json_object",
			}
		}
	}

	// Per-request headers (extracted in doHTTP before marshaling).
	if len(params.Headers) > 0 {
		body["_headers"] = params.Headers
	}

	// Reasoning models (o-series, gpt-5+, codex) require
	// max_completion_tokens instead of max_tokens. The rename is keyed
	// on the model id, not on reasoning_effort being present: a
	// reasoning model rejects max_tokens outright (Azure gpt-5 returns
	// `Unsupported parameter: 'max_tokens'`) whether or not the caller
	// passed a reasoning_effort.
	if IsReasoningModel(modelID) {
		if v, ok := body["max_tokens"]; ok {
			body["max_completion_tokens"] = v
			delete(body, "max_tokens")
		}
	}

	return body
}

// IsReasoningModel reports whether modelID is an OpenAI-family reasoning
// model (o-series, gpt-5+, codex). Reasoning models require
// max_completion_tokens in place of max_tokens, do not accept a
// temperature, and support reasoning. provider/openai consumes this
// predicate for capability detection.
func IsReasoningModel(modelID string) bool {
	id := strings.ToLower(modelID)
	// o-series reasoning models (o1, o3, o4, ...).
	if len(id) >= 2 && id[0] == 'o' && id[1] >= '0' && id[1] <= '9' {
		return true
	}
	// GPT-5+ models (gpt-5-chat is NOT a reasoning model, per Vercel).
	if strings.HasPrefix(id, "gpt-5") && !strings.HasPrefix(id, "gpt-5-chat") {
		return true
	}
	// codex- prefix models.
	return strings.HasPrefix(id, "codex-")
}

// applyProviderOptions maps known provider options to their wire-format keys,
// then passes through any unknown keys directly.
func applyProviderOptions(body map[string]any, opts map[string]any) {
	if opts == nil {
		return
	}

	if v, ok := opts["parallelToolCalls"]; ok {
		body["parallel_tool_calls"] = v
	}
	if v, ok := opts["user"]; ok {
		body["user"] = v
	}
	if v, ok := opts["logprobs"]; ok {
		switch lp := v.(type) {
		case bool:
			if lp {
				body["logprobs"] = true
				body["top_logprobs"] = 0
			}
		case int:
			body["logprobs"] = true
			body["top_logprobs"] = lp
		case float64:
			body["logprobs"] = true
			body["top_logprobs"] = int(lp)
		}
	}
	if v, ok := opts["metadata"]; ok {
		body["metadata"] = v
	}
	if v, ok := opts["safetyIdentifier"]; ok {
		body["safety_identifier"] = v
	}
	if v, ok := opts["store"]; ok {
		body["store"] = v
	}
	if v, ok := opts["serviceTier"]; ok {
		body["service_tier"] = v
	}

	// Pass through any remaining unknown keys (not handled above, not protected).
	for k, v := range opts {
		if !openAIKnownKeys[k] && !openAIProtectedKeys[k] {
			body[k] = v
		}
	}
}

// reasoningEnabled reports whether a canonical reasoning-effort value asks for
// thinking to be ON. "" (provider default) and "none" (explicitly off) do not.
func reasoningEnabled(effort string) bool {
	return effort != "" && effort != "none"
}

// withDeepSeekReasoningContent returns a copy of messages with a single-space
// reasoning_content backfilled on any assistant message that lacks it. DeepSeek
// thinking mode requires reasoning_content to be echoed back on every assistant
// turn of a multi-turn conversation; a missing field is a hard 400. Mirrors
// LiteLLM DeepSeekChatConfig._fill_reasoning_content. Callers that preserve the
// real reasoning_content (via PartReasoning) keep full multi-turn quality; the
// placeholder only covers turns where none was retained.
//
// Copy-on-write per goai's no-input-mutation rule: only the assistant maps that
// need the backfill are shallow-cloned; every other entry is passed through.
func withDeepSeekReasoningContent(messages []map[string]any) []map[string]any {
	out := make([]map[string]any, len(messages))
	for i, m := range messages {
		if m["role"] != "assistant" {
			out[i] = m
			continue
		}
		if rc, ok := m["reasoning_content"].(string); ok && rc != "" {
			out[i] = m
			continue
		}
		clone := make(map[string]any, len(m)+1)
		for k, v := range m {
			clone[k] = v
		}
		clone["reasoning_content"] = " "
		out[i] = clone
	}
	return out
}

// applyReasoningEffort maps the canonical GenerateParams.ReasoningEffort scale
// onto the calling provider's native chat/completions wire shape. This is the
// one place that knows each provider's reasoning dialect, so callers express the
// intent once (WithReasoningEffort) instead of hand-building request fields.
//
//   - "" leaves the body untouched (provider default).
//   - DeepSeek: thinking is binary and opt-in. Enabled -> thinking={type:enabled}
//     ONLY; DeepSeek ignores reasoning_effort, so it is not sent. "" and "none"
//     send nothing (thinking stays off). Mirrors LiteLLM DeepSeekChatConfig,
//     which pops reasoning_effort and forwards only thinking. Ref:
//     https://api-docs.deepseek.com/guides/thinking_mode
//   - OpenRouter: enabled -> reasoning_effort=<effort> forwarded verbatim;
//     OpenRouter normalises it to whichever upstream model the route resolves
//     to. "none" sends nothing. Mirrors LiteLLM OpenrouterConfig (pass-through).
//     Ref: https://openrouter.ai/docs/use-cases/reasoning-tokens
//   - default (OpenAI-style and other compat providers): enabled ->
//     reasoning_effort=<effort>; "none" sends nothing.
func applyReasoningEffort(body map[string]any, effort, providerID string) {
	if !reasoningEnabled(effort) {
		// "" (provider default) and "none" (explicitly off) both send no reasoning
		// fields. DeepSeek/OpenRouter treat thinking as opt-in, so omitting the
		// field is how it stays off — matching LiteLLM, which never emits an
		// explicit disable for these providers.
		return
	}
	switch providerID {
	case "deepseek":
		body["thinking"] = map[string]any{"type": "enabled"}
	default: // openrouter, openai, and other OpenAI-compatible providers
		body["reasoning_effort"] = effort
	}
}

// streamResponse is the JSON structure of an OpenAI SSE data line.
type streamResponse struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	Model   string `json:"model"`

	Choices []struct {
		Index int `json:"index"`
		Delta struct {
			Role             string          `json:"role,omitempty"`
			Content          json.RawMessage `json:"content,omitempty"`
			ReasoningContent string          `json:"reasoning_content,omitempty"`
			// Reasoning is OpenRouter's normalised reasoning field; other
			// OpenAI-compatible providers use reasoning_content. Either may carry
			// the model's thinking text.
			Reasoning string `json:"reasoning,omitempty"`
			ToolCalls []struct {
				Index    int    `json:"index"`
				ID       string `json:"id,omitempty"`
				Type     string `json:"type,omitempty"`
				Function struct {
					Name      string `json:"name,omitempty"`
					Arguments string `json:"arguments,omitempty"`
				} `json:"function,omitempty"`
			} `json:"tool_calls,omitempty"`
			Annotations []annotation `json:"annotations,omitempty"`
		} `json:"delta"`
		Logprobs     *json.RawMessage `json:"logprobs,omitempty"`
		FinishReason string           `json:"finish_reason,omitempty"`
	} `json:"choices"`

	// Citations is a top-level URL array returned by xAI and Perplexity
	// (as opposed to per-annotation citations from OpenAI).
	Citations []string `json:"citations,omitempty"`

	Usage *streamUsage `json:"usage,omitempty"`
}

type streamUsage struct {
	PromptTokens     int     `json:"prompt_tokens"`
	CompletionTokens int     `json:"completion_tokens"`
	TotalTokens      int     `json:"total_tokens"`
	Cost             float64 `json:"cost"`

	PromptTokensDetails *struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details,omitempty"`

	CompletionTokensDetails *struct {
		ReasoningTokens          int `json:"reasoning_tokens"`
		AcceptedPredictionTokens int `json:"accepted_prediction_tokens"`
		RejectedPredictionTokens int `json:"rejected_prediction_tokens"`
	} `json:"completion_tokens_details,omitempty"`
}

// annotation represents a url_citation annotation in a chat completions response.
type annotation struct {
	Type        string `json:"type"`
	URLCitation *struct {
		URL        string `json:"url"`
		Title      string `json:"title"`
		StartIndex int    `json:"start_index"`
		EndIndex   int    `json:"end_index"`
	} `json:"url_citation,omitempty"`
}

// ParseStream reads SSE from the scanner and sends StreamChunks on out.
// It handles tool call accumulation, usage normalization, and error detection.
// The out channel is closed when the stream ends.
func ParseStream(ctx context.Context, scanner *sse.Scanner, out chan<- provider.StreamChunk) {
	defer close(out)
	// Track active tool calls by index, accumulating argument fragments.
	type activeToolCall struct {
		id   string
		name string
		args strings.Builder
	}
	activeTools := make(map[int]*activeToolCall)
	var usage provider.Usage
	var responseMeta provider.ResponseMetadata
	providerMeta := map[string]any{}
	var citations []string

	for {
		data, ok := scanner.Next()
		if !ok {
			break
		}

		// Check for stream error events first (they are valid JSON but not chat responses).
		if streamErr := goai.ClassifyStreamError([]byte(data)); streamErr != nil {
			provider.TrySend(ctx, out, provider.StreamChunk{
				Type:  provider.ChunkError,
				Error: streamErr,
			})
			return
		}

		var resp streamResponse
		if err := json.Unmarshal([]byte(data), &resp); err != nil {
			continue
		}

		// Capture response ID and model from the first chunk that has them.
		if responseMeta.ID == "" && resp.ID != "" {
			responseMeta.ID = resp.ID
		}
		if responseMeta.Model == "" && resp.Model != "" {
			responseMeta.Model = resp.Model
		}

		// Handle usage -- normalize InputTokens to exclude cached tokens
		// (matching Anthropic convention). Item 1: compute TotalTokens correctly.
		if resp.Usage != nil {
			usage.InputTokens = resp.Usage.PromptTokens
			usage.OutputTokens = resp.Usage.CompletionTokens
			usage.TotalTokens = resp.Usage.TotalTokens
			// Provider-reported charge (OpenRouter usage.cost, in USD).
			usage.Cost = resp.Usage.Cost
			if resp.Usage.PromptTokensDetails != nil {
				usage.CacheReadTokens = resp.Usage.PromptTokensDetails.CachedTokens
				usage.InputTokens -= usage.CacheReadTokens
				if usage.InputTokens < 0 {
					usage.InputTokens = 0
				}
			}
			// Item 10: extract prediction tokens + reasoning tokens from completion_tokens_details.
			if resp.Usage.CompletionTokensDetails != nil {
				usage.ReasoningTokens = resp.Usage.CompletionTokensDetails.ReasoningTokens
				if resp.Usage.CompletionTokensDetails.AcceptedPredictionTokens > 0 {
					providerMeta["acceptedPredictionTokens"] = resp.Usage.CompletionTokensDetails.AcceptedPredictionTokens
				}
				if resp.Usage.CompletionTokensDetails.RejectedPredictionTokens > 0 {
					providerMeta["rejectedPredictionTokens"] = resp.Usage.CompletionTokensDetails.RejectedPredictionTokens
				}
			}
		}

		// Capture top-level citations (xAI, Perplexity) -- accumulate across chunks.
		if len(resp.Citations) > 0 {
			citations = append(citations, resp.Citations...)
		}

		if len(resp.Choices) == 0 {
			continue
		}

		choice := resp.Choices[0]
		delta := choice.Delta

		// Text content -- handle both string and array [{type:"text",text:"..."}] formats.
		if text := extractTextContent(delta.Content); text != "" {
			if !provider.TrySend(ctx, out, provider.StreamChunk{Type: provider.ChunkText, Text: text}) {
				return
			}
		}

		// Reasoning content -- reasoning_content (DeepSeek/OpenAI-compat) or
		// reasoning (OpenRouter); whichever the provider populated.
		if reasoning := delta.ReasoningContent; reasoning != "" || delta.Reasoning != "" {
			if reasoning == "" {
				reasoning = delta.Reasoning
			}
			if !provider.TrySend(ctx, out, provider.StreamChunk{Type: provider.ChunkReasoning, Text: reasoning}) {
				return
			}
		}

		// Item 12: extract logprobs from stream.
		if choice.Logprobs != nil {
			var lp any
			if json.Unmarshal(*choice.Logprobs, &lp) == nil && lp != nil {
				providerMeta["logprobs"] = lp
			}
		}

		// Item 11: extract annotations (url_citation) from stream.
		for _, ann := range delta.Annotations {
			if ann.Type == "url_citation" && ann.URLCitation != nil {
				if !provider.TrySend(ctx, out, provider.StreamChunk{
					Type: provider.ChunkText,
					Metadata: map[string]any{
						"source": provider.Source{
							Type:       "url",
							URL:        ann.URLCitation.URL,
							Title:      ann.URLCitation.Title,
							StartIndex: ann.URLCitation.StartIndex,
							EndIndex:   ann.URLCitation.EndIndex,
						},
					},
				}) {
					return
				}
			}
		}

		// Tool calls -- item 17: generate fallback ID if provider omits it.
		for _, tc := range delta.ToolCalls {
			tcID := tc.ID
			if tcID == "" && tc.Function.Name != "" {
				// First chunk for a tool call with no ID -- generate one.
				if active := activeTools[tc.Index]; active == nil {
					tcID = generateToolCallID()
				}
			}

			if tcID != "" {
				activeTools[tc.Index] = &activeToolCall{id: tcID, name: tc.Function.Name}
				if !provider.TrySend(ctx, out, provider.StreamChunk{
					Type:       provider.ChunkToolCallStreamStart,
					ToolCallID: tcID,
					ToolName:   tc.Function.Name,
				}) {
					return
				}
			}

			if tc.Function.Arguments != "" {
				active := activeTools[tc.Index]
				if active == nil {
					active = &activeToolCall{}
					activeTools[tc.Index] = active
				}
				active.args.WriteString(tc.Function.Arguments)

				// Emit delta for UI streaming progress.
				if !provider.TrySend(ctx, out, provider.StreamChunk{
					Type:       provider.ChunkToolCallDelta,
					ToolCallID: active.id,
					ToolName:   active.name,
					ToolInput:  tc.Function.Arguments,
				}) {
					return
				}

				// Emit ChunkToolCall when accumulated args form valid JSON.
				if accumulated := active.args.String(); json.Valid([]byte(accumulated)) {
					if !provider.TrySend(ctx, out, provider.StreamChunk{
						Type:       provider.ChunkToolCall,
						ToolCallID: active.id,
						ToolName:   active.name,
						ToolInput:  accumulated,
					}) {
						return
					}
					active.args.Reset()
				}
			}
		}

		// Finish reason -- flush remaining accumulated args.
		if choice.FinishReason != "" {
			if choice.FinishReason == "tool_calls" {
				for _, active := range activeTools {
					if remaining := active.args.String(); remaining != "" {
						if !provider.TrySend(ctx, out, provider.StreamChunk{
							Type:       provider.ChunkToolCall,
							ToolCallID: active.id,
							ToolName:   active.name,
							ToolInput:  remaining,
						}) {
							return
						}
						active.args.Reset()
					}
				}
			}
			if !provider.TrySend(ctx, out, provider.StreamChunk{
				Type:         provider.ChunkStepFinish,
				FinishReason: mapFinishReason(choice.FinishReason),
			}) {
				return
			}
		}
	}

	// Stream ended (DONE or EOF).
	if err := scanner.Err(); err != nil {
		if !provider.TrySend(ctx, out, provider.StreamChunk{Type: provider.ChunkError, Error: fmt.Errorf("reading stream: %w", err)}) {
			return
		}
		return
	}

	chunk := provider.StreamChunk{
		Type:     provider.ChunkFinish,
		Usage:    usage,
		Response: responseMeta,
	}
	if len(providerMeta) > 0 || len(citations) > 0 {
		if chunk.Metadata == nil {
			chunk.Metadata = map[string]any{}
		}
		if len(providerMeta) > 0 {
			chunk.Metadata["providerMetadata"] = map[string]map[string]any{"openai": providerMeta}
		}
		if len(citations) > 0 {
			sources := make([]provider.Source, len(citations))
			for i, c := range citations {
				sources[i] = provider.Source{
					Type: "url",
					URL:  c,
					ID:   fmt.Sprintf("citation_%d", i),
				}
			}
			chunk.Metadata["sources"] = sources
		}
	}
	if !provider.TrySend(ctx, out, chunk) {
		return
	}
}

// chatResponse is the JSON structure of a non-streaming OpenAI response.
type chatResponse struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Model   string `json:"model"`
	Choices []struct {
		Index   int `json:"index"`
		Message struct {
			Role             string          `json:"role"`
			Content          json.RawMessage `json:"content"`
			ReasoningContent string          `json:"reasoning_content,omitempty"`
			// Reasoning is OpenRouter's normalised reasoning field; other
			// OpenAI-compatible providers use reasoning_content.
			Reasoning string `json:"reasoning,omitempty"`
			ToolCalls []struct {
				ID       string `json:"id"`
				Type     string `json:"type"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls,omitempty"`
			Annotations []annotation `json:"annotations,omitempty"`
		} `json:"message"`
		Logprobs     *json.RawMessage `json:"logprobs,omitempty"`
		FinishReason string           `json:"finish_reason"`
	} `json:"choices"`

	// Citations is a top-level URL array returned by xAI and Perplexity.
	Citations []string `json:"citations,omitempty"`

	Usage *struct {
		PromptTokens        int     `json:"prompt_tokens"`
		CompletionTokens    int     `json:"completion_tokens"`
		TotalTokens         int     `json:"total_tokens"`
		Cost                float64 `json:"cost"`
		PromptTokensDetails *struct {
			CachedTokens int `json:"cached_tokens"`
		} `json:"prompt_tokens_details,omitempty"`
		CompletionTokensDetails *struct {
			ReasoningTokens          int `json:"reasoning_tokens"`
			AcceptedPredictionTokens int `json:"accepted_prediction_tokens"`
			RejectedPredictionTokens int `json:"rejected_prediction_tokens"`
		} `json:"completion_tokens_details,omitempty"`
	} `json:"usage,omitempty"`
}

// ParseResponse parses a non-streaming chat/completions JSON response.
func ParseResponse(body []byte) (*provider.GenerateResult, error) {
	var resp chatResponse
	if err := json.Unmarshal(body, &resp); err != nil {
		return nil, fmt.Errorf("parsing response: %w", err)
	}

	result := &provider.GenerateResult{
		Response: provider.ResponseMetadata{
			ID:    resp.ID,
			Model: resp.Model,
		},
	}

	providerMeta := map[string]any{}

	if len(resp.Choices) > 0 {
		choice := resp.Choices[0]
		result.Text = extractTextContent(choice.Message.Content)
		// reasoning_content (DeepSeek/OpenAI-compat) or reasoning (OpenRouter),
		// whichever the provider populated. Mirrors LiteLLM aliasing OpenRouter's
		// `reasoning` onto reasoning_content.
		result.Reasoning = choice.Message.ReasoningContent
		if result.Reasoning == "" {
			result.Reasoning = choice.Message.Reasoning
		}
		result.FinishReason = mapFinishReason(choice.FinishReason)

		for _, tc := range choice.Message.ToolCalls {
			id := tc.ID
			if id == "" {
				id = generateToolCallID() // Item 17: fallback ID.
			}
			result.ToolCalls = append(result.ToolCalls, provider.ToolCall{
				ID:    id,
				Name:  tc.Function.Name,
				Input: json.RawMessage(tc.Function.Arguments),
			})
		}

		// Item 11: extract annotations (url_citation).
		for _, ann := range choice.Message.Annotations {
			if ann.Type == "url_citation" && ann.URLCitation != nil {
				result.Sources = append(result.Sources, provider.Source{
					Type:       "url",
					URL:        ann.URLCitation.URL,
					Title:      ann.URLCitation.Title,
					StartIndex: ann.URLCitation.StartIndex,
					EndIndex:   ann.URLCitation.EndIndex,
				})
			}
		}

		// Item 12: extract logprobs.
		if choice.Logprobs != nil {
			var lp any
			if json.Unmarshal(*choice.Logprobs, &lp) == nil && lp != nil {
				providerMeta["logprobs"] = lp
			}
		}
	}

	// Top-level citations (xAI, Perplexity) -- simple URL array.
	for i, c := range resp.Citations {
		result.Sources = append(result.Sources, provider.Source{
			Type: "url",
			URL:  c,
			ID:   fmt.Sprintf("citation_%d", i),
		})
	}

	// Item 1: compute TotalTokens correctly from the response.
	if resp.Usage != nil {
		result.Usage.InputTokens = resp.Usage.PromptTokens
		result.Usage.OutputTokens = resp.Usage.CompletionTokens
		result.Usage.TotalTokens = resp.Usage.TotalTokens
		// Provider-reported charge (OpenRouter usage.cost, in USD). 0 / absent
		// for providers that do not report it.
		result.Usage.Cost = resp.Usage.Cost
		if resp.Usage.PromptTokensDetails != nil {
			result.Usage.CacheReadTokens = resp.Usage.PromptTokensDetails.CachedTokens
			result.Usage.InputTokens -= result.Usage.CacheReadTokens
			if result.Usage.InputTokens < 0 {
				result.Usage.InputTokens = 0
			}
		}
		// Item 10: extract prediction tokens + reasoning tokens.
		if resp.Usage.CompletionTokensDetails != nil {
			result.Usage.ReasoningTokens = resp.Usage.CompletionTokensDetails.ReasoningTokens
			if resp.Usage.CompletionTokensDetails.AcceptedPredictionTokens > 0 {
				providerMeta["acceptedPredictionTokens"] = resp.Usage.CompletionTokensDetails.AcceptedPredictionTokens
			}
			if resp.Usage.CompletionTokensDetails.RejectedPredictionTokens > 0 {
				providerMeta["rejectedPredictionTokens"] = resp.Usage.CompletionTokensDetails.RejectedPredictionTokens
			}
		}
	}

	if len(providerMeta) > 0 {
		result.ProviderMetadata = map[string]map[string]any{"openai": providerMeta}
	}

	return result, nil
}

// extractTextContent extracts text from a content field that can be either a
// JSON string or an array of content objects [{type:"text",text:"..."}].
// Matches Vercel AI SDK's Mistral provider which handles union(string | array).
func extractTextContent(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}

	// Fast path: try string first (most common case).
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s
	}

	// Array path: [{type:"text",text:"..."}, {type:"thinking",thinking:"..."}]
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if json.Unmarshal(raw, &parts) == nil {
		var b strings.Builder
		for _, p := range parts {
			if p.Type == "text" && p.Text != "" {
				b.WriteString(p.Text)
			}
		}
		return b.String()
	}

	return ""
}

// mapFinishReason converts OpenAI wire format finish reasons to GoAI FinishReason.
func mapFinishReason(reason string) provider.FinishReason {
	switch reason {
	case "stop":
		return provider.FinishStop
	case "tool_calls":
		return provider.FinishToolCalls
	case "length":
		return provider.FinishLength
	case "content_filter":
		return provider.FinishContentFilter
	default:
		return provider.FinishOther
	}
}

// generateToolCallID generates a random tool call ID when the provider omits one.
// Follows the format "call_" + random hex string (item 17).
func generateToolCallID() string {
	b := make([]byte, 12)
	_, _ = rand.Read(b)
	return "call_" + hex.EncodeToString(b)
}
