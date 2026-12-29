struct Gemma4Prefill {
    let count: Int
    let window: Int

    func prefix(capacity: Int) -> Int {
        // The common mask cannot evict a key only for sliding layers.
        min(count, capacity, window)
    }

    func batchEnd(from start: Int, width: Int) -> Int {
        // A whole ring write precedes attention, so even a contiguous overwrite loses history.
        let available = max(0, min(count, window) - start)
        return start + available / width * width
    }

    func kvOnly(end: Int) -> Bool {
        // Only the final prompt prediction is consumed.
        end < count
    }
}
