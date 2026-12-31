import Foundation

private struct InvalidRoPETables: LocalizedError {
    var errorDescription: String? {
        "Missing or damaged cos_full.npy or sin_full.npy. Delete the model folder and download the model again."
    }
}

func loadGemma4FullRoPE(in directory: URL, rows: Int) throws -> (Data, Data) {
    let cosURL = directory.appendingPathComponent("cos_full.npy")
    let sinURL = directory.appendingPathComponent("sin_full.npy")
    let rowBytes = 512 * 2

    func read(_ url: URL) throws -> (Data, Int) {
        guard let data = try? Data(contentsOf: url, options: .mappedIfSafe),
              data.count >= 10, data.starts(with: [0x93, 78, 85, 77, 80, 89, 1, 0]) else {
            throw InvalidRoPETables()
        }
        let offset = 10 + Int(data[8]) + 256 * Int(data[9])
        let size = data.count - offset
        guard size / rowBytes >= max(2, rows), size % rowBytes == 0, offset % 2 == 0,
              let header = String(data: data[10..<offset], encoding: .ascii)?.filter({ !$0.isWhitespace }),
              header.contains("'descr':'<f2'"), header.contains("'fortran_order':False"),
              header.contains("'shape':(\(size / rowBytes),512)") else {
            throw InvalidRoPETables()
        }
        return (data, offset)
    }

    var (cos, c) = try read(cosURL)
    var (sin, s) = try read(sinURL)
    guard cos.count - c == sin.count - s else { throw InvalidRoPETables() }

    let configURL = directory.appendingPathComponent("hf_model/config.json")
    if let data = try? Data(contentsOf: configURL),
       let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
        let text = root["text_config"] as? [String: Any] ?? root
        let rope = text["rope_parameters"] as? [String: Any]
        let full = rope?["full_attention"] as? [String: Any]
        let factor = full?["partial_rotary_factor"] ?? rope?["partial_rotary_factor"] ?? text["partial_rotary_factor"]
        if let factor = factor as? Double, factor != 0.25 {
            return (cos, sin)
        }
    }

    let one = Float16(1).bitPattern
    func turns(_ data: Data, _ offset: Int, _ identity: UInt16) -> Bool {
        data.withUnsafeBytes { raw in
            let words = raw.bindMemory(to: UInt16.self)
            let start = (offset + rowBytes) / 2
            return (64..<256).contains { words[start + $0] != identity || words[start + 256 + $0] != identity }
        }
    }
    guard turns(cos, c, one) || turns(sin, s, 0) else { return (cos, sin) }

    func fix(_ data: inout Data, _ offset: Int, _ identity: UInt16) {
        // The file is mapped, and on an iPhone a write into the mapped pages ends the app: change a copy.
        data = data.withUnsafeBytes { Data(bytes: $0.baseAddress!, count: $0.count) }
        data.withUnsafeMutableBytes { raw in
            let words = raw.bindMemory(to: UInt16.self)
            for i in stride(from: offset / 2 + 64, to: words.count, by: 256) {
                words.baseAddress!.advanced(by: i).update(repeating: identity, count: 192)
            }
        }
    }
    fix(&cos, c, one)
    fix(&sin, s, 0)
    let suffix = UUID().uuidString
    let tmpSin = sinURL.appendingPathExtension(suffix)
    let tmpCos = cosURL.appendingPathExtension(suffix)
    defer {
        try? FileManager.default.removeItem(at: tmpSin)
        try? FileManager.default.removeItem(at: tmpCos)
    }
    do {
        try sin.write(to: tmpSin, options: .withoutOverwriting)
        try cos.write(to: tmpCos, options: .withoutOverwriting)
        // Commit cosine last so the check above still finds an interrupted repair.
        if rename(tmpSin.path, sinURL.path) == 0 {
            _ = rename(tmpCos.path, cosURL.path)
        }
    } catch {
        // Bundled models can use the repaired copies without write access.
    }
    return (cos, sin)
}
