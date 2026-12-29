import Foundation

public enum DownloadError: LocalizedError {
    case invalidURL, extractionFailed
    public var errorDescription: String? {
        switch self {
        case .invalidURL: return "Invalid download URL"
        case .extractionFailed: return "Failed to extract model"
        }
    }
}

func extractZipNative(from zipURL: URL, to destDir: URL) throws {
    let data = try Data(contentsOf: zipURL, options: .mappedIfSafe)
    let failure = DownloadError.extractionFailed

    // ZIP headers can start at odd offsets.
    func readUInt16LE(at i: Int) -> Int {
        Int(data[i]) | (Int(data[i + 1]) << 8)
    }
    func readUInt32LE(at i: Int) -> Int {
        readUInt16LE(at: i) | (readUInt16LE(at: i + 2) << 16)
    }

    guard data.count >= 22 else { throw failure }
    let last = data.count - 22
    guard let end = stride(from: last, through: max(0, last - 65535), by: -1).first(where: {
        readUInt32LE(at: $0) == 0x06054b50 && readUInt16LE(at: $0 + 20) == last - $0
    }) else { throw failure }
    let cdCount = readUInt16LE(at: end + 10)
    let cdOffset = readUInt32LE(at: end + 16)
    guard cdCount > 0, readUInt32LE(at: end + 4) == 0,
          readUInt16LE(at: end + 8) == cdCount,
          readUInt32LE(at: end + 12) == end - cdOffset else { throw failure }

    var entries: [(String, Range<Int>)] = []
    var pos = cdOffset
    for _ in 0..<cdCount {
        guard pos <= end - 46, readUInt32LE(at: pos) == 0x02014b50,
              readUInt16LE(at: pos + 10) == 0 else { throw failure }
        let flags = readUInt16LE(at: pos + 8)
        let size = readUInt32LE(at: pos + 20)
        let nameLen = readUInt16LE(at: pos + 28)
        let extraLen = readUInt16LE(at: pos + 30)
        let commentLen = readUInt16LE(at: pos + 32)
        let local = readUInt32LE(at: pos + 42)
        let nameStart = pos + 46
        let next = nameStart + nameLen + extraLen + commentLen
        guard flags & 1 == 0, size == readUInt32LE(at: pos + 24),
              next <= end, nameLen > 0,
              let name = String(data: data[nameStart..<nameStart + nameLen], encoding: .utf8),
              !name.hasPrefix("/"), !name.contains("\0"), !name.split(separator: "/").contains(".."),
              local <= cdOffset - 30, readUInt32LE(at: local) == 0x04034b50,
              readUInt16LE(at: local + 6) == flags, readUInt16LE(at: local + 8) == 0,
              readUInt16LE(at: local + 26) == nameLen else { throw failure }

        let start = local + 30 + nameLen + readUInt16LE(at: local + 28)
        guard size <= cdOffset - start,
              data[local + 30..<local + 30 + nameLen] == data[nameStart..<nameStart + nameLen] else {
            throw failure
        }
        // With a data descriptor the local sizes may be zero.
        let compressed = readUInt32LE(at: local + 18)
        let uncompressed = readUInt32LE(at: local + 22)
        guard compressed == uncompressed, compressed == size || (flags & 8 != 0 && compressed == 0),
              !name.hasSuffix("/") || size == 0 else { throw failure }
        entries.append((name, start..<start + size))
        pos = next
    }
    guard pos == end else { throw failure }

    for (name, range) in entries {
        let url = destDir.appendingPathComponent(name)
        let directory = name.hasSuffix("/") ? url : url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        if !name.hasSuffix("/") { try data[range].write(to: url) }
    }
}
