import Foundation
import XCTest
@testable import CoreMLLLM

final class StoredZipTests: XCTestCase {
    private let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    private var zip: URL { dir.appendingPathComponent("model.zip") }
    private var dest: URL { dir.appendingPathComponent("out") }

    override func setUpWithError() throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: dir)
    }

    private func archive(_ names: [String]) -> Data {
        func word(_ value: Int) -> Data {
            withUnsafeBytes(of: UInt16(value).littleEndian) { Data($0) }
        }
        func dword(_ value: Int) -> Data {
            withUnsafeBytes(of: UInt32(value).littleEndian) { Data($0) }
        }
        var data = Data(), directory = Data()
        for name in names {
            let offset = data.count
            let bytes = Data(name.utf8)
            let payload = name.hasSuffix("/") ? Data() : Data("abc".utf8)
            var fields = word(20) + word(0) + word(0) + dword(0)
            fields += dword(payload.isEmpty ? 0 : 0x352441c2)
            fields += dword(payload.count) + dword(payload.count) + word(bytes.count) + word(0)
            data += dword(0x04034b50) + fields + bytes + payload
            directory += dword(0x02014b50) + word(20) + fields
            directory += Data(count: 10) + dword(offset) + bytes
        }
        let offset = data.count
        data += directory + dword(0x06054b50) + dword(0)
        data += word(names.count) + word(names.count) + dword(directory.count) + dword(offset) + word(0)
        return data
    }

    func testStoredFiles() throws {
        let files = (1...9).map { "model/file\($0)" }
        try archive(["model/"] + files).write(to: zip)
        try extractZipNative(from: zip, to: dest)
        for name in files {
            XCTAssertEqual(try Data(contentsOf: dest.appendingPathComponent(name)), Data("abc".utf8))
        }
    }

    func testRejectInvalidHeadersAndRanges() throws {
        let data = archive(["file"])
        let cd = 30 + 4 + 3
        let end = data.count - 22
        for index in [0, 8, 18, 22, 26, 28, cd + 2, cd + 10, cd + 20, cd + 24,
                      cd + 28, cd + 30, cd + 32, cd + 42, end + 10, end + 12, end + 16] {
            var bad = data
            bad[index] = 255
            try bad.write(to: zip)
            XCTAssertThrowsError(try extractZipNative(from: zip, to: dest), "offset \(index)")
        }
        for indices in [[8, cd + 10], [18, 22, cd + 20, cd + 24]] {
            var bad = data
            for index in indices { bad[index] = 8 }
            try bad.write(to: zip)
            XCTAssertThrowsError(try extractZipNative(from: zip, to: dest))
        }
        for bad in [Data(), data.dropLast(), data.prefix(21), archive(["good", "../bad"])] {
            try bad.write(to: zip)
            XCTAssertThrowsError(try extractZipNative(from: zip, to: dest))
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: dest.path))
    }
}
