struct Gemma4Prefill {
    let count: Int
    let window: Int

    func prefix(capacity: Int) -> Int {
        // The common mask cannot evict a key only for sliding layers.
        min(count, capacity, window)
    }

    /// End of the prompt part that runs in ring writes of `width` tokens. No write crosses the end of the ring.
    func batchEnd(from start: Int, width: Int) -> Int {
        let slot = start % window
        let room: Int
        if width > 8 {
            // Beyond the window, each write evicts up to width - 1 keys its first tokens still need.
            room = max(0, min(count, window) - start)
        } else if slot % width == 0, window % width == 0 {
            room = count - start
        } else {
            room = min(count - start, window - slot)
        }
        return start + room / width * width
    }

    /// Ring slots the token at `position` must not see, in a write that ends before `end`.
    func hiddenSlots(position: Int, end: Int) -> Range<Int> {
        let next = position % window + 1
        // A full ring holds old keys everywhere except where this write put later tokens.
        return next..<(position < window ? window : next + end - position - 1)
    }

    func kvOnly(end: Int) -> Bool {
        // Only the final prompt prediction is consumed.
        end < count
    }
}
