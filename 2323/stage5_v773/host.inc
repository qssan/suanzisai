const uint32_t unit = ctd::ElementBytes(context->GetInputDesc(0)->GetDataType());
    if (plan.axisCount && plan.totalBytes && (unit == 1U || unit == 2U || unit == 4U) &&
        plan.totalBytes <= 128ULL * unit && raw->GetCapacity() >= sizeof(CTDTinyMap) && ub >= 4096U) {
        CTDTinyMap m{};
        m.bytes = static_cast<uint32_t>(plan.totalBytes);
        m.word = unit;
        for (uint32_t i=0; i<m.bytes; i+=unit) {
            uint64_t index = i / plan.runBytes, offset = i % plan.runBytes;
            for (uint32_t d=plan.axisCount; d && index; --d) {
                offset += (index % plan.extent[d-1]) * plan.srcStride[d-1];
                index /= plan.extent[d-1];
            }
            if (offset + unit > m.bytes) return ge::GRAPH_FAILED;
            m.offsets[i/unit] = static_cast<uint32_t>(unit == 1U ? 2U*offset : offset);
        }
        context->SetBlockDim(1);
        if (!Store(context,m)) return ge::GRAPH_FAILED;
        context->SetTilingKey(GET_TPL_TILING_KEY(CTD_TINY));
        return ge::GRAPH_SUCCESS;
    }
    if (plan.axisCount > 4U && plan.batchRuns > 1U && plan.totalBytes <= 0x7fffffffULL &&
        raw->GetCapacity() >= sizeof(CTDExtGrid) && plan.runBytes <= 4U) {
        CTDExtGrid ext{};
        ext.plan = plan;
        if (SelectGridHost(plan, ext.grid, plan.tileBytes)) {
            if (!Store(context,ext)) return ge::GRAPH_FAILED;
            context->SetTilingKey(GET_TPL_TILING_KEY(CTD_EXTGRID));
            return ge::GRAPH_SUCCESS;
        }
    }
