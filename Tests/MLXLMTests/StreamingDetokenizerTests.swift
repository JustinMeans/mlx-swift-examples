// Copyright © 2025 Apple Inc.

import Foundation
import MLXLMCommon
import Testing
import Tokenizers

// MARK: - Mock tokenizer for unit tests

/// Minimal Tokenizer mock: maps integer IDs to word strings and back.
/// decode() simply joins the words with no separator (simulating a byte-pair or sentencepiece tokenizer).
private struct MockTokenizer: Tokenizer {
    /// Maps token id -> string fragment
    let vocab: [Int: String]

    func tokenize(text: String) -> [String] { [] }
    func encode(text: String) -> [Int] { [] }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func callAsFunction(_ text: String, addSpecialTokens: Bool) -> [Int] { [] }

    func decode(tokens: [Int]) -> String {
        tokens.compactMap { vocab[$0] }.joined()
    }

    func decode(tokens: [Int], skipSpecialTokens: Bool) -> String {
        decode(tokens: tokens)
    }

    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertTokensToIds(_ tokens: [String]) -> [Int?] { [] }
    func convertIdToToken(_ id: Int) -> String? { vocab[id] }
    func convertIdsToTokens(_ ids: [Int]) -> [String?] { ids.map { vocab[$0] } }

    var bosToken: String? { nil }
    var bosTokenId: Int? { nil }
    var eosToken: String? { nil }
    var eosTokenId: Int? { nil }
    var unknownToken: String? { nil }
    var unknownTokenId: Int? { nil }
    var hasChatTemplate: Bool { false }

    func applyChatTemplate(messages: [Message]) throws -> [Int] { [] }
    func applyChatTemplate(messages: [Message], tools: [ToolSpec]?) throws -> [Int] { [] }
    func applyChatTemplate(messages: [Message], tools: [ToolSpec]?, additionalContext: [String: Any]?) throws -> [Int] { [] }
    func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument) throws -> [Int] { [] }
    func applyChatTemplate(messages: [Message], chatTemplate: String) throws -> [Int] { [] }
    func applyChatTemplate(
        messages: [Message],
        chatTemplate: ChatTemplateArgument?,
        addGenerationPrompt: Bool,
        truncation: Bool,
        maxLength: Int?,
        tools: [ToolSpec]?
    ) throws -> [Int] { [] }
    func applyChatTemplate(
        messages: [Message],
        chatTemplate: ChatTemplateArgument?,
        addGenerationPrompt: Bool,
        truncation: Bool,
        maxLength: Int?,
        tools: [ToolSpec]?,
        additionalContext: [String: Any]?
    ) throws -> [Int] { [] }
}

// MARK: - Tests

@Suite("NaiveStreamingDetokenizer")
struct StreamingDetokenizerTests {

    // Vocab: simple word-per-token mapping
    //  0 -> "Hello"
    //  1 -> " world"
    //  2 -> "!\n"   (token that ends with newline, triggering segment reset)
    //  3 -> " How"
    //  4 -> " are"
    //  5 -> " you"
    //  6 -> "\u{fffd}" (replacement character — incomplete UTF-8)
    private func makeDetokenizer() -> NaiveStreamingDetokenizer {
        let vocab: [Int: String] = [
            0: "Hello",
            1: " world",
            2: "!\n",
            3: " How",
            4: " are",
            5: " you",
            6: "\u{fffd}",
        ]
        return NaiveStreamingDetokenizer(tokenizer: MockTokenizer(vocab: vocab))
    }

    // MARK: Basic incremental output

    @Test("Each appended token emits its incremental text fragment")
    func basicIncrementalOutput() {
        var detokenizer = makeDetokenizer()

        detokenizer.append(token: 0)          // "Hello"
        #expect(detokenizer.next() == "Hello")

        detokenizer.append(token: 1)          // " world"
        #expect(detokenizer.next() == " world")

        detokenizer.append(token: 2)          // "!\n"
        #expect(detokenizer.next() == "!\n")
    }

    // MARK: Nil on replacement character (incomplete unicode)

    @Test("Returns nil when decoded segment ends with replacement character")
    func nilOnReplacementCharacter() {
        var detokenizer = makeDetokenizer()

        detokenizer.append(token: 6)          // "\u{fffd}"
        #expect(detokenizer.next() == nil)
    }

    // MARK: Bug regression: nil instead of empty string when no new content

    /// Before the fix, calling next() without appending a new token would return ""
    /// (empty string) instead of nil, because:
    ///   newSegment.count == segment.count  =>  suffix(0) == ""
    ///   "" does not trigger the \u{fffd} guard  =>  returns String("") == ""
    /// The empty string passes `if let chunk = detokenizer.next()` and is incorrectly
    /// yielded to callers. After the fix this must return nil.
    @Test("Returns nil when called without appending a token (no new content)")
    func nilWhenNoNewContent() {
        var detokenizer = makeDetokenizer()

        // Emit one token to establish a baseline segment.
        detokenizer.append(token: 0)
        _ = detokenizer.next()               // consume "Hello"

        // Call next() again WITHOUT appending another token.
        // State: segmentTokens = [0], segment = "Hello", newSegment = "Hello"
        // old (buggy): suffix(0) == "" -> returned ""
        // new (fixed): returns nil
        let result = detokenizer.next()
        #expect(result == nil, "Expected nil when no new token was appended, got \(String(describing: result))")
    }

    // MARK: Bug regression: underflow guard

    /// After a newline token the segment is reset to just the last token.
    /// Subsequent tokens build a new segment. Verify that content emitted
    /// after a reset is correct and does not contain pre-reset text.
    @Test("Correctly emits text after a newline-triggered segment reset")
    func correctOutputAfterNewlineReset() {
        var detokenizer = makeDetokenizer()

        detokenizer.append(token: 0)    // "Hello"
        _ = detokenizer.next()

        detokenizer.append(token: 1)    // " world"
        _ = detokenizer.next()

        // Token 2 ends with "\n" — triggers startNewSegment()
        detokenizer.append(token: 2)    // "!\n"
        let afterNewline = detokenizer.next()
        #expect(afterNewline == "!\n")

        // After reset, segmentTokens = [2], segment = "!\n"
        // Next token should emit only its incremental contribution.
        detokenizer.append(token: 3)    // " How"
        let chunk = detokenizer.next()
        #expect(chunk == " How", "Expected only \" How\" after reset, got \(String(describing: chunk))")
    }

    // MARK: Full sequence

    @Test("Full token sequence produces correct concatenated output")
    func fullSequence() {
        var detokenizer = makeDetokenizer()
        var output = ""

        for token in [0, 1, 3, 4, 5] {
            detokenizer.append(token: token)
            if let chunk = detokenizer.next() {
                output += chunk
            }
        }

        // expected: "Hello world How are you"
        #expect(output == "Hello world How are you")
    }
}
