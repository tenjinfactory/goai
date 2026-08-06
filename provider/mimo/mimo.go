// Package mimo provides Xiaomi MiMo V2.5 language models through the official
// OpenAI-compatible Chat Completions endpoint.
package mimo

import (
	"context"
	"fmt"
	"net/http"
	"os"

	"github.com/tenjinfactory/goai/internal/openaicompat"
	"github.com/tenjinfactory/goai/provider"
)

const defaultBaseURL = "https://api.xiaomimimo.com/v1"

var supportedModels = map[string]struct{}{
	"mimo-v2.5":     {},
	"mimo-v2.5-pro": {},
}

// Option configures the MiMo provider.
type Option func(*options)

type options struct {
	tokenSource provider.TokenSource
	baseURL     string
	headers     map[string]string
	httpClient  *http.Client
}

// WithAPIKey sets a static API key for authentication.
func WithAPIKey(key string) Option {
	return func(o *options) { o.tokenSource = provider.StaticToken(key) }
}

// WithTokenSource sets a dynamic token source for authentication.
func WithTokenSource(ts provider.TokenSource) Option {
	return func(o *options) { o.tokenSource = ts }
}

// WithBaseURL overrides the default MiMo API base URL.
func WithBaseURL(url string) Option {
	return func(o *options) { o.baseURL = url }
}

// WithHeaders sets additional HTTP headers sent with every request.
func WithHeaders(headers map[string]string) Option {
	return func(o *options) { o.headers = headers }
}

// WithHTTPClient sets a custom HTTP client for all requests.
func WithHTTPClient(client *http.Client) Option {
	return func(o *options) { o.httpClient = client }
}

// Chat creates a MiMo language model. MiMo's OpenAI-compatible endpoint supports
// only mimo-v2.5 and mimo-v2.5-pro, and tool choice is automatic-only.
func Chat(modelID string, opts ...Option) provider.LanguageModel {
	o := options{baseURL: defaultBaseURL}
	for _, opt := range opts {
		opt(&o)
	}
	if o.tokenSource == nil {
		if key := os.Getenv("MIMO_API_KEY"); key != "" {
			o.tokenSource = provider.StaticToken(key)
		}
	}
	if o.baseURL == defaultBaseURL {
		if baseURL := os.Getenv("MIMO_BASE_URL"); baseURL != "" {
			o.baseURL = baseURL
		}
	}

	model := &chatModel{id: modelID}
	if _, ok := supportedModels[modelID]; !ok {
		model.configErr = fmt.Errorf("mimo: unsupported model %q; supported models are mimo-v2.5 and mimo-v2.5-pro", modelID)
		return model
	}
	model.inner = openaicompat.NewChatModel(openaicompat.ChatModelConfig{
		ProviderID:        "mimo",
		ModelID:           modelID,
		BaseURL:           o.baseURL,
		TokenSource:       o.tokenSource,
		TokenRequired:     true,
		Headers:           o.headers,
		HTTPClient:        o.httpClient,
		Capabilities:      chatCapabilities,
		WarnPromptCaching: true,
		// mimo-v2.5 is a thinking model on the OpenAI-compatible wire: it
		// requires reasoning_content back on replayed tool-call turns.
		IncludeReasoningContent: true,
	})
	return model
}

type chatModel struct {
	id        string
	inner     provider.LanguageModel
	configErr error
}

var (
	_ provider.LanguageModel = (*chatModel)(nil)
	_ provider.CapableModel  = (*chatModel)(nil)
)

func (m *chatModel) ModelID() string { return m.id }

func (m *chatModel) Capabilities() provider.ModelCapabilities { return chatCapabilities }

func (m *chatModel) DoGenerate(ctx context.Context, params provider.GenerateParams) (*provider.GenerateResult, error) {
	if err := m.validate(params); err != nil {
		return nil, err
	}
	return m.inner.DoGenerate(ctx, params)
}

func (m *chatModel) DoStream(ctx context.Context, params provider.GenerateParams) (*provider.StreamResult, error) {
	if err := m.validate(params); err != nil {
		return nil, err
	}
	return m.inner.DoStream(ctx, params)
}

func (m *chatModel) validate(params provider.GenerateParams) error {
	if m.configErr != nil {
		return m.configErr
	}
	if params.ToolChoice != "" && params.ToolChoice != "auto" {
		return fmt.Errorf("mimo: unsupported tool choice %q; only automatic tool choice is supported", params.ToolChoice)
	}
	return nil
}

var chatCapabilities = provider.ModelCapabilities{
	Temperature:      true,
	Reasoning:        true,
	ToolCall:         true,
	InputModalities:  provider.ModalitySet{Text: true, Image: true},
	OutputModalities: provider.ModalitySet{Text: true},
}
