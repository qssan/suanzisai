// Compact labels before visiting x. A repeated id contributes its multiplicity.
        uint8_t order[16];
        int32_t cReg[16];
        uint32_t used = 0;
        const bool small = c <= 16U;
        if (small) {
            for (uint32_t j=0;j<c;++j) cReg[j]=0;
        } else {
            for (uint32_t j=0;j<c;++j) cnt[base+j]=0;
        }
        for (uint32_t j=0;j<k;++j) {
            const int32_t id=ids[lbase+j];
            if (id<0) break;
            const uint32_t u=static_cast<uint32_t>(id);
            if (u>=c) continue;
            int32_t prev;
            if (small) prev=cReg[u]++;
            else { prev=cnt[base+u]; cnt[base+u]=prev+1; }
            if (!prev) order[used++]=static_cast<uint8_t>(u);
        }
        if (small) {
            uint32_t j=0;
            if (!(base&1U)) {
                auto paired=(__ubuf__ uint64_t*)counts;
                for (;j+1U<c;j+=2U)
                    paired[(base+j)>>1]=uint64_t(cReg[j]) | (uint64_t(cReg[j+1U])<<32);
            }
            for (;j<c;++j) cnt[base+j]=cReg[j];
        }
        float rowSum=0.0f;
        bool rowOk=true;
        if (used && used<c) {
            // Compact positives, then stream negatives once, including the singleton case.
            float score[16];
            int32_t mult[16];
            for (uint32_t t=0;t<used;++t) {
                const uint32_t u=order[t];
                score[t]=InputValue<T>::Read(vals[base+u]);
                mult[t]=small ? cReg[u] : cnt[base+u];
            }
            if (used==1U) {
                const float s=score[0], w=static_cast<float>(mult[0]);
                const uint32_t u=order[0];
                for (uint32_t j=0;j<c;++j) {
                    if (j==u) continue;
                    const float d=(InputValue<T>::Read(vals[base+j])+1.0f)-s;
                    if (d>0.0f) rowSum+=d*w;
                    if (!TinyFinite(d)) rowOk=false;
                }
            } else {
                float shiftedReg[16];
                uint32_t neg=0;
                for (uint32_t j=0;j<c;++j) {
                    if (small ? cReg[j]!=0 : cnt[base+j]!=0) continue;
                    shiftedReg[neg++]=InputValue<T>::Read(vals[base+j])+1.0f;
                    if (neg==16U) {
                        for (uint32_t t=0;t<used;++t) {
                            for (uint32_t a=0;a<16U;++a) {
                                const float d=shiftedReg[a]-score[t];
                                if (d>0.0f) rowSum+=d*static_cast<float>(mult[t]);
                                if (!TinyFinite(d)) rowOk=false;
                            }
                        }
                        neg=0;
                    }
                }
                for (uint32_t t=0;t<used;++t) {
                    for (uint32_t a=0;a<neg;++a) {
                        const float d=shiftedReg[a]-score[t];
                        if (d>0.0f) rowSum+=d*static_cast<float>(mult[t]);
                        if (!TinyFinite(d)) rowOk=false;
                    }
                }
            }
        }
