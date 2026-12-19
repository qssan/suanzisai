    const uint32_t firstRow = shifted ? lo / g.step : 0U;
    const uint32_t stopRow = shifted ? 1U + (hi - 1U) / g.step : 0U;
    uint32_t cursor = firstRow;
    uint32_t partGroup = 0U;
    for (uint64_t j = id; shifted ? cursor < stopRow : j < g.jobs; j += p.blockCount) {
        const uint32_t job = static_cast<uint32_t>(j), above = job / groupsBelow;
        const uint32_t r = shifted ? cursor % g.rows : (above % g.planes) * g.width;
        const uint32_t capacity = static_cast<uint32_t>(Minimum(g.width, g.rows - r));
        const uint32_t owned = shifted ? static_cast<uint32_t>(Minimum(capacity, stopRow - cursor)) : capacity;
        const uint32_t active = !shifted ? owned : (useHalf5HD ? (owned + 15U) / 16U * 16U :
            (IsByteRun(run) ? Align32(owned) : owned));
        const uint32_t back = active > g.rows - r ? active - (g.rows - r) : 0U;
        const uint32_t base = shifted ? (cursor - back) * g.step + partGroup * g.pack * block :
            (above / g.planes * g.rows + r) * g.step + (job % groupsBelow) * g.pack * block;
        if (shifted && ++partGroup == groupsBelow) {
            partGroup = 0U;
            cursor += owned;
        }

