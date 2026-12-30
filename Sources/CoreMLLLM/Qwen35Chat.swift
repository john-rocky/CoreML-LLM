import CoreML
import Foundation
import Tokenizers

/// Qwen3.5 has its own files and engine. This puts them behind `CoreMLLLM`, so that
/// `load(repo: "qwen3.5-0.8b")` works like every other model.
final class Qwen35Chat: @unchecked Sendable {
    static let contextLength = 2048
    private static let layouts: [(folder: String, name: String, tokenizer: String, config: Qwen35MLKVGenerator.Config)] = [
        ("qwen3_5_0_8b_decode_chunks_mlkv", "Qwen3.5 0.8B", "Qwen/Qwen3.5-0.8B", .default0_8B),
        ("qwen3_5_2b_decode_chunks_mlkv", "Qwen3.5 2B", "Qwen/Qwen3.5-2B", .default2B),
    ]

    let name: String
    let tokenizer: any Tokenizer
    private let generator: Qwen35MLKVGenerator
    private let lock = NSLock()
    private var last: Task<Void, Never>?

    private init(name: String, tokenizer: any Tokenizer, generator: Qwen35MLKVGenerator) {
        self.name = name
        self.tokenizer = tokenizer
        self.generator = generator
    }

    /// Nil when the folder holds another model.
    static func load(
        from directory: URL, computeUnits: MLComputeUnits, onProgress: ((String) -> Void)?
    ) async throws -> Qwen35Chat? {
        guard let layout = layouts.first(where: {
            FileManager.default.fileExists(
                atPath: directory.appendingPathComponent($0.folder).appendingPathComponent("embed_weight.bin").path)
        }) else { return nil }
        onProgress?("Loading tokenizer...")
        let tokenizer = try await AutoTokenizer.from(pretrained: layout.tokenizer)
        onProgress?("Compiling model...")
        let generator = Qwen35MLKVGenerator(cfg: layout.config)
        generator.setModelFolder(directory)
        generator.setComputeUnits(computeUnits)
        try await generator.load()
        return Qwen35Chat(name: layout.name, tokenizer: tokenizer, generator: generator)
    }

    func prompt(_ messages: [CoreMLLLM.Message]) throws -> [Int32] {
        let turns: [[String: any Sendable]] = messages.map { ["role": $0.role.rawValue, "content": $0.content] }
        return try tokenizer.applyChatTemplate(messages: turns).map(Int32.init)
    }

    /// One answer at a time: a new one stops the one before and starts when that has ended.
    func stream(
        _ prompt: [Int32], maxTokens: Int, done: @escaping @Sendable ([Int32], Double) -> Void
    ) -> AsyncStream<String> {
        AsyncStream { continuation in
            lock.lock()
            defer { lock.unlock() }
            let before = last
            before?.cancel()
            let task = Task { [self] in
                await before?.value
                defer { continuation.finish() }
                let end = Set([248044, 248045, 248046] + [tokenizer.eosTokenId].compactMap { $0 }.map(Int32.init))
                var ids: [Int] = [], shown = ""
                _ = try? await generator.generate(
                    inputIds: prompt, maxNewTokens: min(maxTokens, Self.contextLength - prompt.count),
                    temperature: 0, repetitionPenalty: 1.1, eosTokenIds: end
                ) { [self] id in
                    guard !end.contains(id) else { return }
                    ids.append(Int(id))
                    var text = tokenizer.decode(tokens: ids)
                    while text.hasSuffix("\u{FFFD}") { text.removeLast() }  // half of a character
                    guard text.hasPrefix(shown), text.count > shown.count else { return }
                    continuation.yield(String(text.dropFirst(shown.count)))
                    shown = text
                }
                done(ids.map(Int32.init), generator.tokensPerSecond)
            }
            last = task
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

extension ModelConfig {
    /// For an engine that reads nothing else from the configuration.
    init(modelName: String, architecture: String, contextLength: Int) {
        self.init(
            modelName: modelName, architecture: architecture, hiddenSize: 0, contextLength: contextLength, vocabSize: 0,
            bosTokenId: 0, eosTokenId: 0, perLayerDim: 0, numLayers: 0, slidingWindow: 0, embedScale: 1,
            perLayerProjScale: 1, perLayerInputScale: 1, perLayerEmbedScale: 1, layerTypes: [], numKvSharedLayers: 0,
            lfm2NumConvLayers: 0, lfm2ConvLPad: 0)
    }
}
