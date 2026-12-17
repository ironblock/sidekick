// Foundation Models C-ABI shim for sidekick.
//
// Exposes a deliberately tiny surface: availability probing, model info,
// session create/free, and a blocking respond and a streamed one, each with
// optional guided generation from a schema the Rust side has already
// validated (see `dynamicSchema`) and a sampling mode. All strings cross
// the boundary as (pointer, length) UTF-8 buffers; every buffer returned to
// Rust is malloc'd here and freed by Rust via sk_fm_buf_free/
// sk_fm_string_free.
//
// respond() returns a JSON envelope rather than bare text so it can carry
// token usage, a truncation flag, and a *typed* error classification (see
// `classify`) without a C header for Swift and Rust to agree on. The Rust
// side parses it in src/envelope.rs.
//
// SDK gating: the runtime floor is macOS 26.0. APIs that only exist in the
// macOS 27 SDK (per-response usage, model variant and capabilities, typed
// LanguageModelError) are compiled only when build.rs defines SK_SDK_27, and
// run only under `#available(macOS 27.0, *)`. build.rs requires the 26.4 SDK
// or newer, so 26.4 APIs (tokenCount, contextSize) compile unconditionally.

import Foundation
#if canImport(FoundationModels)
import FoundationModels
#endif

// Availability codes shared with Rust (see src/ffi.rs).
private let SK_AVAILABLE: Int32 = 0
private let SK_DEVICE_NOT_ELIGIBLE: Int32 = 1
private let SK_AI_NOT_ENABLED: Int32 = 2
private let SK_MODEL_NOT_READY: Int32 = 3
private let SK_OTHER: Int32 = 4
private let SK_OS_TOO_OLD: Int32 = 5

private func mallocBuffer(_ s: String) -> (UnsafeMutablePointer<UInt8>, Int) {
    let bytes = Array(s.utf8)
    let ptr = UnsafeMutablePointer<UInt8>.allocate(capacity: max(bytes.count, 1))
    if !bytes.isEmpty {
        ptr.update(from: bytes, count: bytes.count)
    }
    return (ptr, bytes.count)
}

private func setError(_ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?, _ message: String) {
    guard let err else { return }
    err.pointee = strdup(message)
}

private func takeString(_ ptr: UnsafePointer<UInt8>?, _ len: UInt) -> String {
    guard let ptr, len > 0 else { return "" }
    return String(decoding: UnsafeBufferPointer(start: ptr, count: Int(len)), as: UTF8.self)
}

/// Serialize a JSON-compatible dictionary and hand it to Rust as a
/// malloc'd buffer. Returns false if serialization failed.
private func writeJSON(
    _ object: [String: Any],
    _ out: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>,
    _ outLen: UnsafeMutablePointer<UInt>
) -> Bool {
    guard
        JSONSerialization.isValidJSONObject(object),
        let data = try? JSONSerialization.data(withJSONObject: object),
        let text = String(data: data, encoding: .utf8)
    else { return false }
    let (ptr, len) = mallocBuffer(text)
    out.pointee = ptr
    outLen.pointee = UInt(len)
    return true
}

@_cdecl("sk_fm_buf_free")
public func sk_fm_buf_free(_ ptr: UnsafeMutablePointer<UInt8>?, _ len: UInt) {
    ptr?.deallocate()
}

@_cdecl("sk_fm_string_free")
public func sk_fm_string_free(_ ptr: UnsafeMutablePointer<CChar>?) {
    free(ptr)
}

@_cdecl("sk_fm_availability")
public func sk_fm_availability() -> Int32 {
    #if canImport(FoundationModels)
    if #available(macOS 26.0, *) {
        switch SystemLanguageModel.default.availability {
        case .available:
            return SK_AVAILABLE
        case .unavailable(let reason):
            switch reason {
            case .deviceNotEligible:
                return SK_DEVICE_NOT_ELIGIBLE
            case .appleIntelligenceNotEnabled:
                return SK_AI_NOT_ENABLED
            case .modelNotReady:
                return SK_MODEL_NOT_READY
            @unknown default:
                return SK_OTHER
            }
        }
    }
    return SK_OS_TOO_OLD
    #else
    return SK_OS_TOO_OLD
    #endif
}

#if canImport(FoundationModels)

/// Box holding a session so it can cross the C boundary as an opaque pointer.
/// Access is serialized on the Rust side (one respond at a time per session).
@available(macOS 26.0, *)
private final class SessionBox: @unchecked Sendable {
    let session: LanguageModelSession
    init(instructions: String) {
        if instructions.isEmpty {
            self.session = LanguageModelSession()
        } else {
            self.session = LanguageModelSession(instructions: instructions)
        }
    }
}

/// Build a DynamicGenerationSchema from the shim's schema form, which the
/// Rust side writes from a request's validated JSON Schema (src/bridge.rs):
/// {"kind": "object", "name", "description"?, "properties": [{"name",
/// "description"?, "optional", "schema"}]} | {"kind": "array", "items",
/// "min_items", "max_items"} | {"kind": "enum", "name", "values"} |
/// {"kind": "string" | "integer" | "number" | "boolean"}. Properties are a
/// list, in the client's order: the model generates them in this order.
/// Validation happened in Rust; anything unexpected here is a shim bug.
@available(macOS 26.0, *)
private func dynamicSchema(from json: [String: Any]) throws -> DynamicGenerationSchema {
    let kind = json["kind"] as? String ?? ""
    let name = json["name"] as? String ?? ""
    let description = json["description"] as? String

    switch kind {
    case "object":
        var properties: [DynamicGenerationSchema.Property] = []
        for property in json["properties"] as? [[String: Any]] ?? [] {
            guard
                let propertyName = property["name"] as? String,
                let schema = property["schema"] as? [String: Any]
            else { throw shimError("malformed object property") }
            properties.append(
                DynamicGenerationSchema.Property(
                    name: propertyName,
                    description: property["description"] as? String,
                    schema: try dynamicSchema(from: schema),
                    isOptional: property["optional"] as? Bool ?? false
                )
            )
        }
        return DynamicGenerationSchema(name: name, description: description, properties: properties)
    case "array":
        guard let items = json["items"] as? [String: Any] else { throw shimError("array without items") }
        return DynamicGenerationSchema(
            arrayOf: try dynamicSchema(from: items),
            minimumElements: json["min_items"] as? Int,
            maximumElements: json["max_items"] as? Int
        )
    case "enum":
        return DynamicGenerationSchema(
            name: name, description: description, anyOf: json["values"] as? [String] ?? []
        )
    case "string":
        return DynamicGenerationSchema(type: String.self)
    case "integer":
        return DynamicGenerationSchema(type: Int.self)
    case "number":
        return DynamicGenerationSchema(type: Double.self)
    case "boolean":
        return DynamicGenerationSchema(type: Bool.self)
    default:
        throw shimError("unknown schema kind `\(kind)`")
    }
}

private func shimError(_ message: String) -> NSError {
    NSError(domain: "sidekick.fm", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
}

/// Generation options from the C arguments. `sampling` is 0 for Foundation
/// Models' default, 1 for greedy, 2 for random sampling with
/// `probabilityThreshold` and, when `hasSeed` is nonzero, `seed`
/// (src/bridge.rs decides which). A negative temperature means unset;
/// greedy decoding ignores it.
@available(macOS 26.0, *)
private func generationOptions(
    temperature: Double, sampling: Int32, probabilityThreshold: Double, seed: UInt64, hasSeed: Int32,
    maxTokens: Int64
) -> GenerationOptions {
    var options = GenerationOptions()
    var mode: GenerationOptions.SamplingMode?
    switch sampling {
    case 1:
        mode = .greedy
    case 2:
        mode = .random(probabilityThreshold: probabilityThreshold, seed: hasSeed != 0 ? seed : nil)
    default:
        mode = nil
    }
    if let mode {
        #if SK_SDK_27
        options.samplingMode = mode
        #else
        options.sampling = mode
        #endif
    }
    if temperature >= 0 && sampling != 1 {
        options.temperature = temperature
    }
    if maxTokens > 0 {
        options.maximumResponseTokens = Int(maxTokens)
    }
    return options
}

// MARK: - Error classification

/// Map a Foundation Models error to a stable kind the Rust side maps to an
/// HTTP status. Typed matching first (macOS 27 `LanguageModelError` and
/// friends, then macOS 26 `GenerationError`); the only string matching left
/// is a fallback for context overflow, for binaries built without the 27
/// SDK running on macOS 27, where the typed error is invisible.
///
/// Kinds: context_overflow, content_filter, rate_limited, transient,
/// model_not_ready, unsupported_guide, unsupported_language, other.
@available(macOS 26.0, *)
private func classify(_ error: Error) -> [String: Any] {
    var out: [String: Any] = ["kind": "other", "message": String(describing: error)]

    #if SK_SDK_27
    if #available(macOS 27.0, *) {
        if let e = error as? LanguageModelError {
            switch e {
            case .contextSizeExceeded(let info):
                out["kind"] = "context_overflow"
                out["token_count"] = info.tokenCount
                out["context_size"] = info.contextSize
            case .rateLimited(let info):
                out["kind"] = "rate_limited"
                if let reset = info.resetDate {
                    out["retry_after_secs"] = max(0, Int(reset.timeIntervalSinceNow.rounded(.up)))
                }
            case .guardrailViolation, .refusal:
                out["kind"] = "content_filter"
            case .timeout:
                out["kind"] = "transient"
            case .unsupportedGenerationGuide:
                out["kind"] = "unsupported_guide"
            case .unsupportedLanguageOrLocale:
                out["kind"] = "unsupported_language"
            case .unsupportedCapability, .unsupportedTranscriptContent:
                break
            @unknown default:
                break
            }
            return out
        }
        if let e = error as? LanguageModelSession.Error {
            switch e {
            case .concurrentRequests, .transcriptMutationWhileResponding:
                out["kind"] = "transient"
            @unknown default:
                break
            }
            return out
        }
        if let e = error as? SystemLanguageModel.Error {
            switch e {
            case .assetsUnavailable:
                out["kind"] = "model_not_ready"
            @unknown default:
                break
            }
            return out
        }
    }
    #endif

    if let e = error as? LanguageModelSession.GenerationError {
        switch e {
        case .exceededContextWindowSize:
            out["kind"] = "context_overflow"
        case .assetsUnavailable:
            out["kind"] = "model_not_ready"
        case .guardrailViolation, .refusal:
            out["kind"] = "content_filter"
        case .unsupportedGuide:
            out["kind"] = "unsupported_guide"
        case .unsupportedLanguageOrLocale:
            out["kind"] = "unsupported_language"
        case .rateLimited:
            out["kind"] = "rate_limited"
        case .concurrentRequests:
            out["kind"] = "transient"
        case .decodingFailure:
            break
        @unknown default:
            break
        }
        return out
    }

    // Untyped fallback: macOS 27's context-overflow message, e.g. "Content
    // contains 4459 tokens, which exceeds the maximum allowed context size
    // of 4096."
    let text = "\(String(describing: error)) \(error.localizedDescription)"
    if text.contains("exceeds the maximum allowed context size") {
        out["kind"] = "context_overflow"
        if let regex = try? NSRegularExpression(
            pattern: #"contains (\d+) tokens.*context size of (\d+)"#
        ),
            let match = regex.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
            let tokens = Range(match.range(at: 1), in: text).flatMap({ Int(text[$0]) }),
            let limit = Range(match.range(at: 2), in: text).flatMap({ Int(text[$0]) })
        {
            out["token_count"] = tokens
            out["context_size"] = limit
        }
    }
    return out
}

// MARK: - Truncation

/// `tokenCount(for:)` of the empty string: the constant framing the count
/// adds to any text (1 on macOS 27). Measured once per process.
private final class TokenOverhead: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Int?

    @available(macOS 26.4, *)
    func get() async throws -> Int {
        if let cached = lock.withLock({ value }) {
            return cached
        }
        let measured = try await SystemLanguageModel.default.tokenCount(for: "")
        lock.withLock { value = measured }
        return measured
    }
}

private let tokenOverhead = TokenOverhead()

/// Did generation stop because it hit `maxTokens`? Foundation Models has no
/// finish reason, so this is inferred; nil means "can't tell".
/// - Plain text: fewer UTF-8 bytes than the limit can't have hit it (every
///   token covers at least one byte); on macOS 27 an output count under the
///   limit can't either; otherwise re-count the text (~45 ms) and compare
///   net of the counting overhead. Measured on macOS 27: truncated replies
///   re-count to exactly the limit, natural ones well below it.
/// - Constrained output doesn't re-tokenize to what was generated (structure
///   tokens), and a truncated one still reports `isComplete`, so the macOS 27
///   per-response output count is the only signal.
@available(macOS 26.0, *)
private func isTruncated(text: String, constrained: Bool, maxTokens: Int, outputTokens: Int?) async -> Bool? {
    if let output = outputTokens, output < maxTokens {
        return false
    }
    if constrained {
        return outputTokens.map { $0 >= maxTokens }
    }
    if text.utf8.count < maxTokens {
        return false
    }
    guard #available(macOS 26.4, *) else { return nil }
    do {
        let overhead = try await tokenOverhead.get()
        let count = try await SystemLanguageModel.default.tokenCount(for: text)
        return count - overhead >= maxTokens
    } catch {
        return nil
    }
}

// MARK: - Respond

#if SK_SDK_27
@available(macOS 27.0, *)
private func usageJSON(_ usage: LanguageModelSession.Usage) -> [String: Any] {
    [
        "input": usage.input.totalTokenCount,
        "cached": usage.input.cachedTokenCount,
        "output": usage.output.totalTokenCount,
        "reasoning": usage.output.reasoningTokenCount,
    ]
}
#endif

private func errorEnvelope(_ error: [String: Any]) -> [String: Any] {
    ["text": NSNull(), "usage": NSNull(), "truncated": NSNull(), "error": error]
}

/// The generation schema in `schemaText` (the shim's form, see
/// `dynamicSchema`), nil when it is empty; or the error envelope for a bad
/// one. A bad schema is the caller's error, not the model's, and must not be
/// classified as a generation failure, so it is parsed before generating.
@available(macOS 26.0, *)
private func parseSchema(_ schemaText: String) -> Result<GenerationSchema?, SchemaError> {
    if schemaText.isEmpty {
        return .success(nil)
    }
    do {
        guard
            let data = schemaText.data(using: .utf8),
            let parsed = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            return .failure(SchemaError(envelope: errorEnvelope(
                ["kind": "unsupported_guide", "message": "schema is not a JSON object"])))
        }
        let root = try dynamicSchema(from: parsed)
        return .success(try GenerationSchema(root: root, dependencies: []))
    } catch {
        return .failure(SchemaError(envelope: errorEnvelope(
            ["kind": "unsupported_guide", "message": String(describing: error)])))
    }
}

/// A schema the shim couldn't build, as the error envelope to return.
private struct SchemaError: Error, @unchecked Sendable {
    let envelope: [String: Any]
}

@available(macOS 26.0, *)
private func respondEnvelope(
    session: LanguageModelSession,
    prompt: String,
    schemaText: String,
    options: GenerationOptions,
    maxTokens: Int
) async -> [String: Any] {
    let schema: GenerationSchema?
    switch parseSchema(schemaText) {
    case .success(let parsed): schema = parsed
    case .failure(let bad): return bad.envelope
    }

    do {
        let text: String
        var usage: Any = NSNull()
        var outputTokens: Int?
        if let schema {
            let response = try await session.respond(to: prompt, schema: schema, options: options)
            text = response.content.jsonString
            #if SK_SDK_27
            if #available(macOS 27.0, *) {
                usage = usageJSON(response.usage)
                outputTokens = response.usage.output.totalTokenCount
            }
            #endif
        } else {
            let response = try await session.respond(to: prompt, options: options)
            text = response.content
            #if SK_SDK_27
            if #available(macOS 27.0, *) {
                usage = usageJSON(response.usage)
                outputTokens = response.usage.output.totalTokenCount
            }
            #endif
        }
        var truncated: Any = NSNull()
        if maxTokens > 0,
           let hit = await isTruncated(
               text: text, constrained: schema != nil, maxTokens: maxTokens, outputTokens: outputTokens
           )
        {
            truncated = hit
        }
        return ["text": text, "usage": usage, "truncated": truncated, "error": NSNull()]
    } catch {
        return errorEnvelope(classify(error))
    }
}

/// C callback receiving the cumulative text of each streamed snapshot.
/// Returning nonzero asks the shim to stop generating.
public typealias SkSnapshotCallback = @convention(c) (UnsafeMutableRawPointer?, UnsafePointer<UInt8>?, UInt) -> Int32

/// Opaque callback context, carried into the generation task. The Rust side
/// keeps it valid until sk_fm_respond_stream returns, and callbacks happen
/// one at a time, before that return.
private struct CallbackContext: @unchecked Sendable {
    let pointer: UnsafeMutableRawPointer?
}

/// Streamed respond: hands each snapshot to `onSnapshot`, stops generating
/// when it returns nonzero (by leaving the stream loop, which ends
/// generation promptly — measured on macOS 27), and returns the same
/// envelope as `respondEnvelope` plus "cancelled".
///
/// Plain text's snapshots carry its cumulative text. With a schema
/// (`schemaText` not empty) generation is guided as `respondEnvelope`'s is,
/// and the callback gets no text, only the chance to stop: a partial JSON
/// snapshot isn't prefix-stable, and serializing each one costs time for
/// nothing. The envelope's text is then the final content's JSON, as
/// `respondEnvelope` writes it.
///
/// A session whose stream was left early must never be used again: on
/// macOS 27 the next respond on it traps the process. The Rust side drops
/// such sessions.
@available(macOS 26.0, *)
private func streamEnvelope(
    session: LanguageModelSession,
    prompt: String,
    schemaText: String,
    options: GenerationOptions,
    maxTokens: Int,
    onSnapshot: SkSnapshotCallback,
    context: CallbackContext
) async -> [String: Any] {
    let schema: GenerationSchema?
    switch parseSchema(schemaText) {
    case .success(let parsed): schema = parsed
    case .failure(let bad):
        var envelope = bad.envelope
        envelope["cancelled"] = false
        return envelope
    }
    let drained: Drained
    do {
        if let schema {
            drained = try await drain(
                session.streamResponse(to: prompt, schema: schema, options: options),
                text: { _ in nil }, final: { $0.jsonString },
                onSnapshot: onSnapshot, context: context
            )
        } else {
            drained = try await drain(
                session.streamResponse(to: prompt, options: options),
                text: { $0 }, final: { $0 },
                onSnapshot: onSnapshot, context: context
            )
        }
    } catch {
        var envelope = errorEnvelope(classify(error))
        envelope["cancelled"] = false
        return envelope
    }
    var truncated: Any = NSNull()
    if !drained.cancelled, maxTokens > 0,
       let hit = await isTruncated(
           text: drained.text, constrained: schema != nil, maxTokens: maxTokens, outputTokens: drained.outputTokens
       )
    {
        truncated = hit
    }
    return [
        "text": drained.text, "usage": drained.usage, "truncated": truncated, "error": NSNull(),
        "cancelled": drained.cancelled,
    ]
}

/// What a drained stream left: the text of its last snapshot, its usage
/// (macOS 27), and whether the callback stopped it.
private struct Drained {
    var text = ""
    var usage: Any = NSNull()
    var outputTokens: Int?
    var cancelled = false
}

/// Iterate `stream`, handing each snapshot's `text` (empty when nil) to
/// `onSnapshot` until it returns nonzero; the result's text is `final` of
/// the last snapshot's content.
@available(macOS 26.0, *)
private func drain<Content>(
    _ stream: sending LanguageModelSession.ResponseStream<Content>,
    text: (Content.PartiallyGenerated) -> String?,
    final: (Content.PartiallyGenerated) -> String,
    onSnapshot: SkSnapshotCallback,
    context: CallbackContext
) async throws -> Drained {
    var out = Drained()
    var last: Content.PartiallyGenerated?
    for try await snapshot in stream {
        last = snapshot.content
        #if SK_SDK_27
        if #available(macOS 27.0, *) {
            out.usage = usageJSON(snapshot.usage)
            out.outputTokens = snapshot.usage.output.totalTokenCount
        }
        #endif
        let bytes = Array((text(snapshot.content) ?? "").utf8)
        let rc = bytes.withUnsafeBufferPointer { buffer in
            onSnapshot(context.pointer, buffer.baseAddress, UInt(buffer.count))
        }
        if rc != 0 {
            out.cancelled = true
            break
        }
    }
    if let last {
        out.text = final(last)
    }
    return out
}

#endif

@_cdecl("sk_fm_session_create")
public func sk_fm_session_create(
    _ instructions: UnsafePointer<UInt8>?,
    _ instructionsLen: UInt,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> UnsafeMutableRawPointer? {
    #if canImport(FoundationModels)
    if #available(macOS 26.0, *) {
        let box = SessionBox(instructions: takeString(instructions, instructionsLen))
        return Unmanaged.passRetained(box).toOpaque()
    }
    #endif
    setError(err, "Foundation Models requires macOS 26 or later")
    return nil
}

@_cdecl("sk_fm_session_free")
public func sk_fm_session_free(_ session: UnsafeMutableRawPointer?) {
    #if canImport(FoundationModels)
    if #available(macOS 26.0, *) {
        guard let session else { return }
        Unmanaged<SessionBox>.fromOpaque(session).release()
    }
    #endif
}

/// Blocking respond. Returns 0 with a JSON envelope in `out`:
///   {"text": str|null,
///    "usage": {"input","cached","output","reasoning"}|null,   (macOS 27)
///    "truncated": bool|null,
///    "error": {"kind","message","token_count"?,"context_size"?,
///              "retry_after_secs"?}|null}
/// Returns 1 with `err` set only for failures of the shim itself.
@_cdecl("sk_fm_respond")
public func sk_fm_respond(
    _ session: UnsafeMutableRawPointer?,
    _ prompt: UnsafePointer<UInt8>?,
    _ promptLen: UInt,
    _ schemaJson: UnsafePointer<UInt8>?,
    _ schemaLen: UInt,
    _ temperature: Double,
    _ sampling: Int32,
    _ probabilityThreshold: Double,
    _ seed: UInt64,
    _ hasSeed: Int32,
    _ maxTokens: Int64,
    _ out: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>?,
    _ outLen: UnsafeMutablePointer<UInt>?,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    #if canImport(FoundationModels)
    if #available(macOS 26.0, *) {
        guard let session, let out, let outLen else {
            setError(err, "null argument")
            return 1
        }
        let box = Unmanaged<SessionBox>.fromOpaque(session).takeUnretainedValue()
        let promptText = takeString(prompt, promptLen)
        let schemaText = takeString(schemaJson, schemaLen)

        let options = generationOptions(
            temperature: temperature, sampling: sampling, probabilityThreshold: probabilityThreshold,
            seed: seed, hasSeed: hasSeed, maxTokens: maxTokens
        )

        let semaphore = DispatchSemaphore(value: 0)
        var envelope: [String: Any] = [:]
        Task {
            defer { semaphore.signal() }
            envelope = await respondEnvelope(
                session: box.session,
                prompt: promptText,
                schemaText: schemaText,
                options: options,
                maxTokens: Int(maxTokens)
            )
        }
        semaphore.wait()

        if writeJSON(envelope, out, outLen) {
            return 0
        }
        setError(err, "could not encode the response envelope")
        return 1
    }
    #endif
    setError(err, "Foundation Models requires macOS 26 or later")
    return 1
}

/// Blocking streamed respond, guided by `schemaJson` when it isn't empty
/// (the form `sk_fm_respond` takes). Calls `onSnapshot(ctx, text, len)`
/// for each snapshot, with its cumulative text for plain text and no text
/// for guided output, from a Swift concurrency thread, one call at a time,
/// all before this function returns; a nonzero return stops generation.
/// Returns 0 with the respond envelope plus "cancelled": bool in `out`, or 1
/// with `err` set for failures of the shim itself.
@_cdecl("sk_fm_respond_stream")
public func sk_fm_respond_stream(
    _ session: UnsafeMutableRawPointer?,
    _ prompt: UnsafePointer<UInt8>?,
    _ promptLen: UInt,
    _ schemaJson: UnsafePointer<UInt8>?,
    _ schemaLen: UInt,
    _ temperature: Double,
    _ sampling: Int32,
    _ probabilityThreshold: Double,
    _ seed: UInt64,
    _ hasSeed: Int32,
    _ maxTokens: Int64,
    _ onSnapshot: SkSnapshotCallback?,
    _ ctx: UnsafeMutableRawPointer?,
    _ out: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>?,
    _ outLen: UnsafeMutablePointer<UInt>?,
    _ err: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    #if canImport(FoundationModels)
    if #available(macOS 26.0, *) {
        guard let session, let onSnapshot, let out, let outLen else {
            setError(err, "null argument")
            return 1
        }
        let box = Unmanaged<SessionBox>.fromOpaque(session).takeUnretainedValue()
        let promptText = takeString(prompt, promptLen)
        let schemaText = takeString(schemaJson, schemaLen)
        let context = CallbackContext(pointer: ctx)

        let options = generationOptions(
            temperature: temperature, sampling: sampling, probabilityThreshold: probabilityThreshold,
            seed: seed, hasSeed: hasSeed, maxTokens: maxTokens
        )

        let semaphore = DispatchSemaphore(value: 0)
        var envelope: [String: Any] = [:]
        Task {
            defer { semaphore.signal() }
            envelope = await streamEnvelope(
                session: box.session,
                prompt: promptText,
                schemaText: schemaText,
                options: options,
                maxTokens: Int(maxTokens),
                onSnapshot: onSnapshot,
                context: context
            )
        }
        semaphore.wait()

        if writeJSON(envelope, out, outLen) {
            return 0
        }
        setError(err, "could not encode the response envelope")
        return 1
    }
    #endif
    setError(err, "Foundation Models requires macOS 26 or later")
    return 1
}

/// Model facts as JSON: {"variant", "variant_id", "context_size",
/// "capabilities"} — each null when unknown. Variant and capabilities are
/// macOS 27 APIs; `capabilities` is built by probing `contains(_:)`, since
/// `LanguageModelCapabilities` doesn't enumerate. Only read while the model
/// is available. Returns 0 on success.
@_cdecl("sk_fm_model_info")
public func sk_fm_model_info(
    _ out: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>?,
    _ outLen: UnsafeMutablePointer<UInt>?
) -> Int32 {
    guard let out, let outLen else { return 1 }
    var info: [String: Any] = [
        "variant": NSNull(), "variant_id": NSNull(), "context_size": NSNull(), "capabilities": NSNull(),
    ]
    #if canImport(FoundationModels)
    if #available(macOS 26.0, *) {
        let model = SystemLanguageModel.default
        if model.isAvailable {
            let size = model.contextSize
            if size > 0 {
                info["context_size"] = size
            }
            #if SK_SDK_27
            if #available(macOS 27.0, *) {
                let variant = model.variant
                info["variant"] = variant.displayName
                info["variant_id"] =
                    variant == .core3 ? "core3" : variant == .coreAdvanced3 ? "core_advanced3" : "other"
                let capabilities = model.capabilities
                let probes: [(String, LanguageModelCapabilities.Capability)] = [
                    ("guided_generation", .guidedGeneration),
                    ("tool_calling", .toolCalling),
                    ("vision", .vision),
                    ("reasoning", .reasoning),
                ]
                info["capabilities"] = probes.filter { capabilities.contains($0.1) }.map { $0.0 }
            }
            #endif
        }
    }
    #endif
    return writeJSON(info, out, outLen) ? 0 : 1
}

/// Self-test for `classify`: runs it over constructed errors (no model
/// needed, so it runs in CI) and returns JSON {"sdk27": bool, "runtime27":
/// bool, "cases": [{"case", "kind", ...}]} for a Rust test to check.
@_cdecl("sk_fm_selftest")
public func sk_fm_selftest(
    _ out: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>?,
    _ outLen: UnsafeMutablePointer<UInt>?
) -> Int32 {
    guard let out, let outLen else { return 1 }
    var result: [String: Any] = ["sdk27": false, "runtime27": false, "cases": [[String: Any]]()]
    #if canImport(FoundationModels)
    if #available(macOS 26.0, *) {
        var cases: [[String: Any]] = []
        func add(_ name: String, _ error: Error) {
            var entry = classify(error)
            entry["case"] = name
            cases.append(entry)
        }
        typealias GenerationError = LanguageModelSession.GenerationError
        let context = GenerationError.Context(debugDescription: "selftest")
        add("gen.exceededContextWindowSize", GenerationError.exceededContextWindowSize(context))
        add("gen.assetsUnavailable", GenerationError.assetsUnavailable(context))
        add("gen.guardrailViolation", GenerationError.guardrailViolation(context))
        add("gen.refusal", GenerationError.refusal(.init(transcriptEntries: []), context))
        add("gen.unsupportedGuide", GenerationError.unsupportedGuide(context))
        add("gen.unsupportedLanguageOrLocale", GenerationError.unsupportedLanguageOrLocale(context))
        add("gen.decodingFailure", GenerationError.decodingFailure(context))
        add("gen.rateLimited", GenerationError.rateLimited(context))
        add("gen.concurrentRequests", GenerationError.concurrentRequests(context))
        add("message.contextOverflow", NSError(
            domain: "selftest", code: 1,
            userInfo: [NSLocalizedDescriptionKey:
                "Content contains 4459 tokens, which exceeds the maximum allowed context size of 4096."]
        ))
        add("message.other", NSError(
            domain: "selftest", code: 2, userInfo: [NSLocalizedDescriptionKey: "something else"]
        ))
        #if SK_SDK_27
        result["sdk27"] = true
        if #available(macOS 27.0, *) {
            result["runtime27"] = true
            add("lm.contextSizeExceeded", LanguageModelError.contextSizeExceeded(
                .init(contextSize: 4096, tokenCount: 5000, debugDescription: "selftest")))
            add("lm.rateLimited", LanguageModelError.rateLimited(
                .init(resetDate: Date().addingTimeInterval(30), debugDescription: "selftest")))
            add("lm.guardrailViolation", LanguageModelError.guardrailViolation(
                .init(debugDescription: "selftest")))
            add("lm.refusal", LanguageModelError.refusal(
                .init(explanation: "selftest", debugDescription: "selftest")))
            add("lm.timeout", LanguageModelError.timeout(.init(debugDescription: "selftest")))
            add("lm.unsupportedLanguageOrLocale", LanguageModelError.unsupportedLanguageOrLocale(
                .init(languageCode: Locale.LanguageCode("xx"), debugDescription: "selftest")))
            add("lm.unsupportedGenerationGuide", LanguageModelError.unsupportedGenerationGuide(
                .init(schemaName: "Response", debugDescription: "selftest")))
            add("session.concurrentRequests", LanguageModelSession.Error.concurrentRequests)
            add("session.transcriptMutationWhileResponding",
                LanguageModelSession.Error.transcriptMutationWhileResponding)
            add("system.assetsUnavailable", SystemLanguageModel.Error.assetsUnavailable(
                .init(debugDescription: "selftest")))
        }
        #endif
        result["cases"] = cases
    }
    #endif
    return writeJSON(result, out, outLen) ? 0 : 1
}
