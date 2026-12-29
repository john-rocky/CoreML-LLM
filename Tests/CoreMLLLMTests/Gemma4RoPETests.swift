import Foundation
import XCTest
@testable import CoreMLLLM

final class Gemma4RoPETests: XCTestCase {
    private let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    private var cos: URL { dir.appendingPathComponent("cos_full.npy") }
    private var sin: URL { dir.appendingPathComponent("sin_full.npy") }

    override func setUpWithError() throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: dir)
    }

    private func table(_ identity: UInt16, old: Bool, rows: Int = 3) -> Data {
        let header = "{'descr': '<f2', 'fortran_order': False, 'shape': (\(rows), 512), }"
        var data = Data([0x93, 78, 85, 77, 80, 89, 1, 0, 182, 0])
        data.append(contentsOf: (header.padding(toLength: 181, withPad: " ", startingAt: 0) + "\n").utf8)
        for i in 0..<rows {
            for j in 0..<512 {
                var word = j % 256 < 64 ? UInt16(i + j) : identity
                if old && ((i == 1 && j % 256 == 193) || (i > 1 && j % 256 >= 64)) { word = 0x3555 }
                withUnsafeBytes(of: word) { data.append(contentsOf: $0) }
            }
        }
        return data
    }

    func testRepairAndRestart() throws {
        for (oldCos, oldSin) in [(true, true), (true, false), (false, true)] {
            try table(0x3c00, old: oldCos).write(to: cos)
            try table(0, old: oldSin).write(to: sin)
            let c, s: Data?
            (c, s) = try loadGemma4FullRoPE(in: dir, rows: 3)
            XCTAssertEqual(c, table(0x3c00, old: false))
            XCTAssertEqual(s, table(0, old: false))
            XCTAssertEqual(try Data(contentsOf: cos), c)
            XCTAssertEqual(try Data(contentsOf: sin), s)
            func inode(_ url: URL) throws -> NSNumber {
                let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
                return try XCTUnwrap(attrs[.systemFileNumber] as? NSNumber)
            }
            let before = try [cos, sin].map(inode)
            _ = try loadGemma4FullRoPE(in: dir, rows: 3)
            XCTAssertEqual(try [cos, sin].map(inode), before)
        }
    }

    func testConfiguredRotation() throws {
        let hf = dir.appendingPathComponent("hf_model")
        try FileManager.default.createDirectory(at: hf, withIntermediateDirectories: false)
        for nested in [true, false] {
            for factor in [0.5, 1.0, 0.25] {
                let text = ["rope_parameters": ["full_attention": ["partial_rotary_factor": factor]]]
                let config: [String: Any] = nested ? ["text_config": text] : text
                try JSONSerialization.data(withJSONObject: config).write(to: hf.appendingPathComponent("config.json"))
                try table(0x3c00, old: true).write(to: cos)
                try table(0, old: true).write(to: sin)
                let (c, s) = try loadGemma4FullRoPE(in: dir, rows: 3)
                XCTAssertEqual(c, table(0x3c00, old: factor != 0.25))
                XCTAssertEqual(s, table(0, old: factor != 0.25))
                XCTAssertEqual(try Data(contentsOf: cos), c)
                XCTAssertEqual(try Data(contentsOf: sin), s)
            }
        }
    }

    func testMissingOrDamagedTablesExplainRecovery() throws {
        for data in [nil, Data([0]), table(0x3c00, old: true)] {
            try data?.write(to: cos)
            XCTAssertThrowsError(try loadGemma4FullRoPE(in: dir, rows: 3)) { error in
                for word in ["cos_full.npy", "sin_full.npy", "Delete", "download"] {
                    XCTAssertTrue(error.localizedDescription.contains(word))
                }
            }
        }
    }

    func testReadOnly() throws {
        let c = table(0x3c00, old: true)
        let s = table(0, old: true)
        try c.write(to: cos)
        try s.write(to: sin)
        let fm = FileManager.default
        try fm.setAttributes([.posixPermissions: 0o555], ofItemAtPath: dir.path)
        defer { try? fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: dir.path) }
        let result = try loadGemma4FullRoPE(in: dir, rows: 2)
        XCTAssertEqual(result.0, table(0x3c00, old: false))
        XCTAssertEqual(result.1, table(0, old: false))
        XCTAssertEqual(try Data(contentsOf: cos), c)
        XCTAssertEqual(try Data(contentsOf: sin), s)
    }

    func testRejectBadPairBeforeWriting() throws {
        let c = table(0x3c00, old: true)
        try c.write(to: cos)
        for bad in [Data(), c.dropLast(), table(0, old: true, rows: 4)] {
            try bad.write(to: sin)
            XCTAssertThrowsError(try loadGemma4FullRoPE(in: dir, rows: 3))
            XCTAssertEqual(try Data(contentsOf: cos), c)
        }
        try c.write(to: sin)
        XCTAssertThrowsError(try loadGemma4FullRoPE(in: dir, rows: 4))
    }
}
