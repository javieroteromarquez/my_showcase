---
title: Customer Service Agent with MCP
emoji: 🛍️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.1.0
app_file: app.py
pinned: false
license: mit
python_version: 3.12
---

# Customer Service Agent - Streaming with MCP

A sophisticated AI-powered customer service agent that uses OpenAI Agents with Model Context Protocol (MCP) for handling customer queries about products, orders, and customer information.

## Features

- 🤖 **AI-Powered Responses**: Utilizes OpenAI's agent framework for intelligent conversations
- 🔄 **Streaming Responses**: Real-time token-by-token response streaming for better UX
- 🛡️ **Safety Guardrails**: Built-in input validation to ensure safe and appropriate interactions
- 🔧 **MCP Integration**: Connects to external tools via Model Context Protocol
- 📊 **Observability**: Integrated with Langfuse for monitoring and tracing
- 🎨 **Modern UI**: Clean, responsive interface built with Gradio
- ⚡ **Retry Logic**: Automatic retry on rate limits and temporary errors
- 💾 **Session Management**: Maintains conversation context using SQLite

## Requirements

- Python 3.12+
- OpenAI API key (or compatible LiteLLM model)
- Optional: Langfuse credentials for observability

## Environment Variables

Create a `.env` file with the following variables:

```bash
# Required: Your OpenAI API key or LiteLLM compatible key
OPENAI_API_KEY=your_openai_api_key_here

# Optional: Model selection (default: openai/gpt-4.1-mini)
MODEL=openai/gpt-4.1-mini

# Optional: Langfuse credentials for observability
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_HOST=https://cloud.langfuse.com
```

## Architecture

### Core Components

1. **Safety Guardrail Agent**: Validates user input for safety and appropriateness
2. **Main Assistant Agent**: Handles customer queries using MCP tools
3. **MCP Server Integration**: Connects to external HTTP-based MCP server for tool access
4. **Streaming Response Handler**: Processes and yields response tokens in real-time

### Technology Stack

- **Gradio 5.49.1**: Web UI framework
- **OpenAI Agents 0.4.1**: Agent orchestration framework
- **LiteLLM 1.78.6**: Multi-provider LLM interface
- **Langfuse 3.10.5**: LLM observability and tracing
- **MCP 1.23.3**: Model Context Protocol for tool integration
- **Tenacity**: Retry logic for resilience

## Usage

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Create .env file with your API keys
cp env.example .env  # Edit with your keys

# Run the application
python main.py
```

The app will launch on `http://localhost:7860`

### Hugging Face Spaces Deployment

1. **Create a new Space** on Hugging Face
2. **Select Gradio SDK** with Python 3.12
3. **Clone or upload** this repository to your Space
4. **Add environment variables** in Space Settings > Variables and secrets:
   - `OPENAI_API_KEY` (required)
   - `MODEL` (optional, default: openai/gpt-4.1-mini)
   - `LANGFUSE_SECRET_KEY` (optional)
   - `LANGFUSE_PUBLIC_KEY` (optional)
   - `LANGFUSE_HOST` (optional)
5. **Save and deploy** - the app will automatically start

The Space will be accessible at: `https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME`

## How It Works

1. User sends a message through the Gradio interface
2. Input is validated by the safety guardrail agent
3. If safe, the main agent processes the request
4. Agent connects to MCP server to access external tools
5. Response is streamed back token-by-token
6. All interactions are traced via Langfuse (if configured)

## Error Handling

The application includes comprehensive error handling:

- **Connection Errors**: Graceful fallback with user-friendly messages
- **Rate Limiting**: Automatic retry with exponential backoff
- **Timeout Handling**: Clear timeout messages with retry suggestions
- **Guardrail Violations**: Polite rejection of inappropriate requests
- **Session Failures**: Automatic session recovery

## Observability

The app is instrumented with:

- **OpenInference**: Automatic tracing of OpenAI Agents
- **Langfuse**: Session tracking, message tracing, and analytics
- **Logging**: Comprehensive logging at INFO level

## Customization

You can customize:

- **Model**: Change the `MODEL` environment variable to use different LLMs
- **MCP Server**: Update the URL in line 139 to connect to your own MCP server
- **Instructions**: Modify agent instructions in lines 78-88 and 150
- **Theme**: Adjust Gradio theme settings in lines 232-247

## License

MIT License

## Credits

Built with OpenAI Agents, Gradio, and Model Context Protocol.
