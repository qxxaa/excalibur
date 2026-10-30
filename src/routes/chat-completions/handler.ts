import consola from "consola"
import type { Context } from "hono"

import { streamSSE, type SSEMessage } from "hono/streaming"

import { guardChatCompletionsStream } from "~/lib/http/chat-completions-stream"
import { resolveMappedModel } from "~/lib/config"
import { recordChatCompletionFirstToken } from "~/lib/http/first-token"
import { createHandlerLogger, debugJson, debugLazy } from "~/lib/logger"
import { findEndpointModel } from "~/lib/catalog/models"
import { writeSSEIfConnected } from "~/lib/http/sse"
import { setPluginRequestModel } from "~/lib/http/request-events"
import { resolveConfiguredProviderModelAlias } from "~/lib/providers/provider-resolver"
import {
  createCopilotTokenUsageRecorder,
  normalizeAnthropicUsage,
  normalizeOpenAIUsage,
  normalizeOptionalToken,
  normalizeResponsesUsage,
  type UsageTokens,
} from "~/lib/token-usage"
import {
  generateRequestIdFromPayload,
  getUUID,
  isAsyncIterable,
  isNullish,
} from "~/lib/utils"
import { handleProviderChatCompletionsForProvider } from "~/routes/provider/chat-completions/handler"
import type {
  ChatCompletionResponse,
  ChatCompletionsPayload,
} from "~/lib/types/chat-completions"
import type { ResponseStreamEvent } from "~/lib/types/responses"
import type { AnthropicStreamEventData } from "~/lib/types/anthropic"
import { createChatCompletions } from "~/services/copilot/create-chat-completions"
import { createResponses } from "~/services/copilot/create-responses"
import { createMessages } from "~/services/copilot/create-messages"
import {
  getResponsesTransportForModel,
  getResponsesRequestOptions,
  normalizeResponsesReasoningEffort,
} from "~/routes/responses/utils"
import {
  appendClaudeContinuationMessage,
  prepareMessagesApiPayload,
} from "~/routes/messages/preprocess"
import type { Model } from "~/lib/types/models"
import {
  translateCompletionsToResponsesPayload,
  translateResponsesResultToCompletions,
} from "./completions-responses-translation"
import {
  createCompletionsStreamState,
  translateResponsesStreamEventToCompletions,
} from "./completions-responses-stream-translation"
import {
  translateCompletionsToMessagesPayload,
  translateAnthropicResultToCompletions,
} from "./completions-messages-translation"
import {
  createCompletionsFromMessagesStreamState,
  translateAnthropicStreamToCompletions,
} from "./completions-messages-stream-translation"

const logger = createHandlerLogger("chat-completions-handler")

export const chatCompletionsHandlerDependencies = {
  createChatCompletions,
}

export async function handleCompletion(c: Context) {
  let payload = await c.req.json<ChatCompletionsPayload>()
  setPluginRequestModel(payload.model)
  const requestedModel = payload.model
  payload.model = resolveMappedModel(payload.model)
  if (payload.model !== requestedModel) {
    consola.debug(
      `Resolved model mapping: ${requestedModel} -> ${payload.model}`,
    )
  }

  const providerModelAlias = await resolveConfiguredProviderModelAlias(
    payload.model,
  )
  if (providerModelAlias) {
    payload.model = providerModelAlias.model
    return await handleProviderChatCompletionsForProvider(c, {
      payload,
      provider: providerModelAlias.provider,
    })
  }

  debugJson(logger, "Request payload:", payload)

  const selectedModel = findEndpointModel(payload.model)
  payload.model = selectedModel?.id ?? payload.model

  if (
    isNullish(payload.max_tokens)
    && isNullish(payload.max_completion_tokens)
  ) {
    payload = {
      ...payload,
      max_tokens: selectedModel?.capabilities.limits.max_output_tokens,
    }
    debugJson(logger, "Set max_tokens to:", payload.max_tokens)
  }

  if (payload.model.includes("gpt")) {
    if (isNullish(payload.max_completion_tokens)) {
      payload.max_completion_tokens = payload.max_tokens
    }
    delete payload.max_tokens
  }

  // Check if this model requires the Responses API (supports /responses but NOT /chat/completions)
  const responsesTransport = getResponsesTransportForModel(selectedModel)
  const supportsChatCompletions =
    selectedModel?.supported_endpoints?.includes("/chat/completions") ?? false
  if (responsesTransport && !supportsChatCompletions) {
    return await handleWithResponsesApi(c, payload, selectedModel)
  }

  // Prefer Messages over native completions when available (mirrors upstream
  // Responses handler). The Messages path supports forced tool_use for
  // structured output enforcement, which Copilot's completions endpoint
  // silently drops for non-GPT models.
  const supportsMessages =
    selectedModel?.supported_endpoints?.includes("/v1/messages") ?? false
  if (supportsMessages) {
    return await handleWithMessagesApi(c, payload, selectedModel)
  }

  // not support subagent marker for now , set sessionId = getUUID(requestId)
  const requestId = generateRequestIdFromPayload(payload)
  logger.debug("Generated request ID:", requestId)

  const sessionId = getUUID(requestId)
  logger.debug("Extracted session ID:", sessionId)
  const recordUsage = createCopilotTokenUsageRecorder({
    endpoint: "chat_completions",
    fallbackSessionId: sessionId,
    model: payload.model,
  })

  const response =
    await chatCompletionsHandlerDependencies.createChatCompletions(payload, {
      clientSignal: c.req.raw.signal,
      ...(isExplicitAgentInitiator(c) ? { initiator: "agent" } : {}),
      requestId,
      sessionId,
    })

  if (isNonStreaming(response)) {
    debugJson(logger, "Non-streaming response:", response)
    recordUsage({
      ...normalizeOpenAIUsage(response.usage),
      total_nano_aiu: normalizeOptionalToken(
        response.copilot_usage?.total_nano_aiu,
      ),
    })
    return c.json(response)
  }

  logger.debug("Streaming response")
  return streamSSE(c, async (stream) => {
    let usage: UsageTokens = {}

    try {
      for await (const {
        message: chunk,
        completion: parsedChunk,
      } of guardChatCompletionsStream(response)) {
        debugJson(logger, "Streaming chunk:", chunk)
        recordChatCompletionFirstToken(parsedChunk)
        if (parsedChunk?.usage || parsedChunk?.copilot_usage) {
          usage = {
            ...normalizeOpenAIUsage(parsedChunk.usage),
            total_nano_aiu: normalizeOptionalToken(
              parsedChunk.copilot_usage?.total_nano_aiu,
            ),
          }
        }
        await writeSSEIfConnected(stream, chunk as SSEMessage)
      }
    } finally {
      recordUsage(usage)
    }
  })
}

// ---------------------------------------------------------------------------
// Responses API flow for models that don't support /chat/completions
// ---------------------------------------------------------------------------

const handleWithResponsesApi = async (
  c: Context,
  payload: ChatCompletionsPayload,
  selectedModel?: Model,
) => {
  const responsesPayload = translateCompletionsToResponsesPayload(payload)
  const resolvedModel = selectedModel ?? findEndpointModel(payload.model)
  normalizeResponsesReasoningEffort(
    responsesPayload,
    resolvedModel?.capabilities?.supports?.reasoning_effort,
  )

  const requestId = generateRequestIdFromPayload(payload)
  logger.debug("Generated request ID (responses flow):", requestId)

  const sessionId = getUUID(requestId)
  logger.debug("Extracted session ID (responses flow):", sessionId)

  const recordUsage = createCopilotTokenUsageRecorder({
    endpoint: "responses",
    fallbackSessionId: sessionId,
    model: payload.model,
  })

  debugJson(logger, "Translated Responses payload:", responsesPayload)

  const { vision, initiator: inferredInitiator } =
    getResponsesRequestOptions(responsesPayload)
  const initiator = isExplicitAgentInitiator(c) ? "agent" : inferredInitiator
  const transport = getResponsesTransportForModel(resolvedModel) ?? "http"

  const response = await createResponses(responsesPayload, {
    clientSignal: c.req.raw.signal,
    vision,
    initiator,
    requestId,
    sessionId,
    transport,
  })

  // Non-streaming
  if (!payload.stream && !isAsyncIterable(response)) {
    const result = response
    debugJson(logger, "Non-streaming Responses result:", result)
    const completionResponse = translateResponsesResultToCompletions(result)
    recordUsage({
      ...normalizeResponsesUsage(result.usage),
      total_nano_aiu: normalizeOptionalToken(
        result.copilot_usage?.total_nano_aiu,
      ),
    })
    debugJson(logger, "Translated Completions response:", completionResponse)
    return c.json(completionResponse)
  }

  // Streaming
  logger.debug("Streaming response from Copilot (Responses API)")
  return streamSSE(c, async (stream) => {
    const streamState = createCompletionsStreamState()
    let usage: UsageTokens = {}

    for await (const chunk of response as AsyncIterable<{
      data?: string
      event?: string
    }>) {
      const eventName = chunk.event
      if (eventName === "ping") {
        continue
      }

      const data = chunk.data
      if (!data) {
        continue
      }

      debugLazy(logger, () => ["Responses raw stream event:", data])

      const responseEvent = JSON.parse(data) as ResponseStreamEvent
      if (
        responseEvent.type === "response.completed"
        || responseEvent.type === "response.failed"
        || responseEvent.type === "response.incomplete"
      ) {
        usage = {
          ...normalizeResponsesUsage(responseEvent.response.usage),
          total_nano_aiu: normalizeOptionalToken(
            responseEvent.copilot_usage?.total_nano_aiu,
          ),
        }
      }

      const sseMessages = translateResponsesStreamEventToCompletions(
        responseEvent,
        streamState,
      )
      for (const msg of sseMessages) {
        if (msg.data) {
          debugLazy(logger, () => ["Translated Completions chunk:", msg.data])
          await stream.writeSSE(msg as SSEMessage)
        }
      }
    }

    recordUsage(usage)
  })
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const isNonStreaming = (
  response: Awaited<ReturnType<typeof createChatCompletions>>,
): response is ChatCompletionResponse => Object.hasOwn(response, "choices")

const isExplicitAgentInitiator = (c: Context): boolean =>
  c.req.header("x-initiator")?.trim().toLowerCase() === "agent"

// ---------------------------------------------------------------------------
// Messages API flow for models that only support /v1/messages
// ---------------------------------------------------------------------------

const handleWithMessagesApi = async (
  c: Context,
  payload: ChatCompletionsPayload,
  selectedModel?: Model,
) => {
  const messagesPayload = translateCompletionsToMessagesPayload(payload)
  const resolvedModel = selectedModel ?? findEndpointModel(payload.model)
  appendClaudeContinuationMessage(messagesPayload)
  prepareMessagesApiPayload(messagesPayload, resolvedModel)

  // Detect if we injected a synthetic tool for structured output
  const rf = payload.response_format
  const forcedToolName =
    rf && rf.type === "json_schema" ? "structured_response" : undefined

  const requestId = generateRequestIdFromPayload(payload)
  logger.debug("Generated request ID (messages flow):", requestId)

  const sessionId = getUUID(requestId)
  logger.debug("Extracted session ID (messages flow):", sessionId)

  const recordUsage = createCopilotTokenUsageRecorder({
    endpoint: "messages",
    fallbackSessionId: sessionId,
    model: payload.model,
  })

  debugJson(logger, "Translated Messages payload:", messagesPayload)

  const response = await createMessages(messagesPayload, undefined, {
    clientSignal: c.req.raw.signal,
    ...(isExplicitAgentInitiator(c) ? { initiator: "agent" } : {}),
    requestId,
    sessionId,
  })

  // Non-streaming
  if (!payload.stream && !isAsyncIterable(response)) {
    const anthropicResult = response
    debugJson(logger, "Non-streaming Messages result:", anthropicResult)
    const completionResponse = translateAnthropicResultToCompletions(
      anthropicResult,
      forcedToolName,
    )
    recordUsage({
      ...normalizeAnthropicUsage(anthropicResult.usage),
      total_nano_aiu: normalizeOptionalToken(
        anthropicResult.copilot_usage?.total_nano_aiu,
      ),
    })
    debugJson(logger, "Translated Completions response:", completionResponse)
    return c.json(completionResponse)
  }

  // Streaming
  logger.debug("Streaming response from Copilot (Messages API)")
  return streamSSE(c, async (stream) => {
    const streamState = createCompletionsFromMessagesStreamState(forcedToolName)
    let usage: UsageTokens = {}

    for await (const chunk of response as AsyncIterable<{
      event?: string
      data?: string
    }>) {
      const data = chunk.data
      if (!data || data === "[DONE]") {
        continue
      }

      let parsedEvent: AnthropicStreamEventData | null = null
      try {
        parsedEvent = JSON.parse(data) as AnthropicStreamEventData
      } catch {
        continue
      }

      if (!parsedEvent) continue

      // Track usage
      if (parsedEvent.type === "message_start") {
        usage = {
          ...normalizeAnthropicUsage(parsedEvent.message.usage),
          total_nano_aiu: normalizeOptionalToken(
            (
              parsedEvent.message as {
                copilot_usage?: { total_nano_aiu?: number }
              }
            ).copilot_usage?.total_nano_aiu,
          ),
        }
      } else if (parsedEvent.type === "message_delta") {
        if (parsedEvent.usage) {
          usage = {
            ...usage,
            ...normalizeAnthropicUsage(parsedEvent.usage),
            total_nano_aiu: normalizeOptionalToken(
              parsedEvent.copilot_usage?.total_nano_aiu,
            ),
          }
        }
      }

      const sseMessages = translateAnthropicStreamToCompletions(
        parsedEvent,
        streamState,
      )
      for (const msg of sseMessages) {
        if (msg.data) {
          await stream.writeSSE(msg as SSEMessage)
        }
      }
    }

    recordUsage(usage)
  })
}
