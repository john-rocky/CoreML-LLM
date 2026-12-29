import Foundation
import XCTest
@testable import CoreMLLLM

final class Gemma4PrefillTests: XCTestCase {
    func testLimits() {
        for n in [0, 1, 300, 511, 512, 513, 700, 2000] {
            let plan = Gemma4Prefill(count: n, window: 512)
            for capacity in [0, 256, 512, 1024] {
                XCTAssertEqual(plan.prefix(capacity: capacity), min(n, capacity, 512))
            }
            for t in [4, 8, 16] {
                for start in [0, 3, 496, 505, 512, 520] where start <= n {
                    let end = plan.batchEnd(from: start, width: t)
                    XCTAssertEqual((end - start) % t, 0)
                    XCTAssertGreaterThanOrEqual(end, start)
                    XCTAssertLessThanOrEqual(end, max(start, min(n, 512)))
                    XCTAssertGreaterThan(end + t, min(n, 512))
                }
            }
        }
    }

    private func attend(_ q: Double, _ values: ArraySlice<Double>) -> Double {
        var sum = 0.0, weight = 0.0
        for x in values {
            let w = exp(q * x)
            sum += w * x
            weight += w
        }
        return sum / weight
    }

    func testMixedAttention() {
        checkAttention(w: 8, t: 4, n: 25)
        checkAttention(w: 512, t: 8, n: 700)
    }

    private func checkAttention(w: Int, t: Int, n: Int) {
        let plan = Gemma4Prefill(count: n, window: w)
        let x = (0...n).map { sin(Double($0 + 1)) }
        let serial = (0...n).map { i in
            attend(x[i], x[max(0, i + 1 - w)...i])
        }
        let logits = (0...n).map { i in attend(serial[i], serial[0...i]) }

        // The sliding output supplies full KV, then a shared layer reads it without writing.
        func run(ring: Bool, end: Int, resume: Int = 0, skip: Bool) -> ([Double], [Double]) {
            var slots = [Double](repeating: 0, count: w)
            var full = [Double](), output = [Double]()
            var i = 0
            while i <= n {
                let width = i < resume || i >= end ? 1 : (ring ? t : end)
                let batch = i..<(i + width)
                if ring {
                    for j in batch { slots[j % w] = x[j] }
                } else {
                    slots = Array((slots + x[batch]).suffix(w))
                }
                for j in batch {
                    let keys: ArraySlice<Double>
                    if ring {
                        keys = slots.prefix(min(w, j + 1))
                    } else {
                        keys = width > 1 ? x[0...j] : slots.suffix(min(w, j + 1))
                    }
                    full.append(attend(x[j], keys))
                }
                if !skip || !plan.kvOnly(end: batch.upperBound) {
                    output.append(attend(full.last!, full[...]))
                }
                i += width
            }
            return (full, output)
        }

        XCTAssertNotEqual(run(ring: false, end: n, skip: false).0[w], serial[w])
        XCTAssertNotEqual(run(ring: true, end: n / t * t, skip: false).0[w], serial[w])
        for (ring, start) in [(false, 0), (true, 0), (true, 3), (true, w + 1)] {
            let end = ring ? plan.batchEnd(from: start, width: t) : plan.prefix(capacity: 1024)
            for skip in [false, true] {
                let (kv, outputs) = run(ring: ring, end: end, resume: start, skip: skip)
                for i in 0...n { XCTAssertEqual(kv[i], serial[i], accuracy: 1e-12) }
                let batches = ring ? (end - start) / t : 1
                XCTAssertEqual(outputs.count, skip ? 2 : start + batches + n + 1 - end)
                for (a, b) in zip(outputs.suffix(2), logits.suffix(2)) {
                    XCTAssertEqual(a, b, accuracy: 1e-12)
                }
            }
        }
    }
}
