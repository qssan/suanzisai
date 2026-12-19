from pathlib import Path
def optimize(h,t,ultra):
 def inc(n):return Path(__file__).with_name(n).read_text(encoding='utf-8-sig')
 def sub(s,x,y):
  assert s.count(x)==1,x
  return s.replace(x,y)
 t=sub(t,'(groupsY >= targetWorkers ||','((uc >= 32ULL && uc <= 512ULL && groupsY * 2ULL >= targetWorkers) || groupsY >= targetWorkers ||')
 t=sub(t,'if (mode != 0 && !intraRow && uc >= 32ULL','if (mode == 0 && !hostDirectY && !intraRow && uc >= 32ULL && uc <= 512ULL && !(uc % 8ULL)) {\n                wsSize = workers * ((maxRowsHost * elemSize + 31ULL) / 32ULL * 32ULL);\n            } else if (mode != 0 && !intraRow && uc >= 32ULL')
 h=sub(h,'const bool compact = workers > 1U && workers <= p->rows && p->reduction &&','''const bool compactY = !p->reduction && workers > 1U && workers <= p->rows &&
            p->classes >= 32ULL && p->classes <= 512ULL && !(p->classes % 8ULL);
        const bool compact = compactY || (workers > 1U && workers <= p->rows && p->reduction &&''')
 h=sub(h,'!(p->classes % 4ULL)));','!(p->classes % 4ULL))));')
 h=sub(h,'if (cpUnaligned || wp == nullptr)', 'if (cpUnaligned || (!compactY && wp == nullptr))')
 h=sub(h,'const uint64_t ySlotBytes = ((maxRowsPerCore * sizeof(T)) + 511ULL) / 512ULL * 512ULL;', '''const uint64_t alignY = compactY ? 32ULL : 512ULL;
                    const uint64_t ySlotBytes = ((maxRowsPerCore * sizeof(T)) + alignY - 1ULL) / alignY * alignY;''')
 h=sub(h,'    __aicore__ inline bool RowFastMultiTile(',inc('dense.inc')+'\n    __aicore__ inline bool RowFastMultiTile(')
 h=sub(h,'        // Stack-tracked Zero-Shuffle scan:', '''        const uint32_t denseWidth = (classes + 63U) & ~63U;
        if (!directOutput && p->reduction && !boundaryStage && classes >= 128U && classes <= 512U &&
            !(classes & 1U) && !(labelCount & 1U) && labelCount >= 32U && chunkRows * denseWidth <= 2048U &&
            pairStride >= denseWidth && ids.GetValue(31U) >= 0) {
            DenseChunk(r0, chunkRows, classes, labelCount, cStride, x32All, workerSum, workerExact);
            return;
        }
        // Stack-tracked Zero-Shuffle scan:''')
 h=sub(h,'        if (B > 1U) {\n            auto blkNT', '''        if (B > 1U && B <= 8U) {
            CarryBlocks(prefNT, prefSumA, swork, swork[64U], swork[128U], swork[640U], B, B);
        } else if (B > 1U) {
            auto blkNT''')
 h=sub(h,'        for (uint32_t pos = 0; pos < end;) {\n            const uint32_t n = (pos == 0)', '''        if (size >= 128U && size <= 512U && !(size & 1U) && end <= kLabelChunk && !(end & 1U) && firstLabels >= 32U && lbuf.GetValue(31U) >= 0) {
            if (firstLabels < end) Read(lbuf, labels[row * p->labels], end);
            totalUnique = PackedHist(lbuf, cnt, end, size, uniqStack, cnt, false);
            numUnique = totalUnique > 64U ? 64U : totalUnique;
            listComplete = totalUnique <= 64U;
        } else for (uint32_t pos = 0; pos < end;) {
            const uint32_t n = (pos == 0)''')
 h=sub(h,'? 10U : (16U * subWorkers);','? 10U : ((size == 512U ? 32U : 16U) * subWorkers);')
 # The base table for shift four also encodes shifts one and two beyond lane 3.
 start=h.index('            const uint32_t h1 = s1 >> 1;')
 end=h.index('            scanOffLevel = 1U;',start)
 h=h[:start]+"""            const uint32_t h2 = s2 >> 1;
            for (uint32_t i = 0; i < 64U; i += 2U) {
                const uint32_t a4 = (i > 3U) ? ((i - 4U) << 2) : 0U;
                const uint32_t b4 = (i > 2U) ? ((i - 3U) << 2) : 0U;
                off64.SetValue(h2 + (i >> 1), static_cast<uint64_t>(a4) | (static_cast<uint64_t>(b4) << 32));
            }
            Wait<HardEvent::S_V>();
            auto table = scanOffBuf.Get<int32_t>();
            Adds(table, table[s2], int32_t(12), 64U);
            Adds(table[s1], table[s2], int32_t(8), 64U);
            Wait<HardEvent::V_S>();
            off64.SetValue(0, 0ULL);
            off64.SetValue(1, 4ULL | (8ULL << 32));
            off64.SetValue(s1 >> 1, 0ULL);
            off64.SetValue((s1 >> 1) + 1U, 4ULL << 32);
            Wait<HardEvent::S_V>();
"""+h[end:]
 h=h.replace('firstLabels >= 32U && lbuf.GetValue(31U) >= 0','firstLabels >= 32U && lbuf.GetValue(7U) >= 0')
 h=h.replace('if (firstLabels < end) Read(lbuf, labels[row * p->labels], end);','if (firstLabels < end && lbuf.GetValue(firstLabels - 1U) >= 0) Read(lbuf, labels[row * p->labels], end);\n            else if (firstLabels < end) end = firstLabels;')
 h=h.replace('pipe->InitBuffer(labelsBuf, labelElems * 4);','pipe->InitBuffer(labelsBuf, (labelElems * 4U + 31U) & ~31U);')
 h=h.replace('            } else if (fastReduce64) {','\n'.join(['            } else if (fastReduce64 && classes == 128U) {','                WholeReduceSum(swork[2048], accAll, 64, static_cast<int32_t>(chunkRows * full64Reduce), 1, 1, 8);','            } else if (fastReduce64) {']),1)
 return h,t

