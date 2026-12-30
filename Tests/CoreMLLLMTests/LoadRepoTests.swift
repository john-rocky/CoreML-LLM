import XCTest
@testable import CoreMLLLM

final class LoadRepoTests: XCTestCase {
    func testAModelWithItsOwnClassSaysSoBeforeTheDownload() async {
        for id in ["qwen3-vl-2b", "qwen3-vl-2b-stateful"] {
            do {
                _ = try await CoreMLLLM.load(repo: id)
                XCTFail("\(id) loaded")
            } catch {
                XCTAssertTrue(error.localizedDescription.contains("Qwen3VL2BGenerator"), "\(error)")
            }
        }
    }

    func testOnlyAQwen35FolderIsQwen35() async throws {
        let chat = try await Qwen35Chat.load(
            from: FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString),
            computeUnits: .cpuOnly, onProgress: nil)
        XCTAssertNil(chat)
    }
}
