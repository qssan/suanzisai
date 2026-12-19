const uint32_t panel=rowsPad*rowStride;
        const uint32_t active=rowsPad*width;
        const uint8_t colStep=static_cast<uint8_t>(rowsPad/8U);
        const BinaryRepeatParams byRow{1,1,1,colStep,colStep,0};
        // UB index seed is only for returning normalized FP32 to row-major.
        for (uint32_t j=0;j<8U;++j)
            idxI32.SetValue(j,static_cast<int32_t>(j*rowsPad*4U));
        Sync<HardEvent::S_V>();
        for (uint32_t j=8U;j<rowStride;j*=2U) {
            const uint32_t n=j<rowStride-j?j:rowStride-j;
            Adds(idxI32[j],idxI32,static_cast<int32_t>(j*rowsPad*4U),n);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t r=1U;r<rows;r*=2U) {
            const uint32_t n=r<rows-r?r:rows-r;
            Adds(idxI32[r*rowStride],idxI32,static_cast<int32_t>(r*4U),n*rowStride);
            PipeBarrier<PIPE_V>();
        }
        Sync<HardEvent::MTE2_V>();
        PackColumns(y32.template ReinterpretCast<uint16_t>(),input,rows,rowStride,rowsPad);
        Cast(transF32,y32.template ReinterpretCast<bfloat16_t>(),RoundMode::CAST_NONE,panel);
        // WEIGHTS
        PipeBarrier<PIPE_V>();
        // The first column is already an exact BF16 value.
        Adds(mean32,transF32,0.0f,rowsPad);
        PipeBarrier<PIPE_V>();
        FoldColumns(mean32,transF32,means16.template ReinterpretCast<bfloat16_t>(),rows,rowsPad,1U,width);
        Muls(mean32,mean32,p->invWidth,rowsPad);
        PipeBarrier<PIPE_V>();
        Cast(means16.template ReinterpretCast<bfloat16_t>(),mean32,RoundMode::CAST_RINT,rowsPad);
        PipeBarrier<PIPE_V>();
        Cast(mean32,means16.template ReinterpretCast<bfloat16_t>(),RoundMode::CAST_NONE,rowsPad);
        PipeBarrier<PIPE_V>();
        // Preserve rounded residuals for affine. Square directly in column order.
        Sub(transF32,transF32,mean32,rowsPad,static_cast<uint8_t>(width),byRow);
        PipeBarrier<PIPE_V>();
        Cast(input.template ReinterpretCast<bfloat16_t>(),transF32,RoundMode::CAST_RINT,active);
        PipeBarrier<PIPE_V>();
        Cast(transF32,input.template ReinterpretCast<bfloat16_t>(),RoundMode::CAST_NONE,active);
        PipeBarrier<PIPE_V>();
        Mul(x32,transF32,transF32,active);
        PipeBarrier<PIPE_V>();
        Cast(input.template ReinterpretCast<bfloat16_t>(),x32,RoundMode::CAST_RINT,active);
        PipeBarrier<PIPE_V>();
        Cast(x32,input.template ReinterpretCast<bfloat16_t>(),RoundMode::CAST_NONE,active);
        PipeBarrier<PIPE_V>();
        Adds(rstd32,x32,0.0f,rowsPad);
        PipeBarrier<PIPE_V>();
        FoldColumns(rstd32,x32,invs16.template ReinterpretCast<bfloat16_t>(),rows,rowsPad,1U,width);
        Muls(rstd32,rstd32,p->invWidth,rowsPad);
        PipeBarrier<PIPE_V>();
        Cast(invs16.template ReinterpretCast<bfloat16_t>(),rstd32,RoundMode::CAST_RINT,rowsPad);
        PipeBarrier<PIPE_V>();
        Cast(rstd32,invs16.template ReinterpretCast<bfloat16_t>(),RoundMode::CAST_NONE,rowsPad);
        PipeBarrier<PIPE_V>();
        Adds(rstd32,rstd32,p->epsilon,rowsPad);
        PipeBarrier<PIPE_V>();
        Sqrt(sumWork,rstd32,rowsPad);
        PipeBarrier<PIPE_V>();
        Div(rstd32,ones,sumWork,rowsPad);
        PipeBarrier<PIPE_V>();
        if (wantR) Cast(invs16.template ReinterpretCast<bfloat16_t>(),rstd32,RoundMode::CAST_RINT,rowsPad);
        if (gScalar) {
            Muls(sumWork,rstd32,g0,rowsPad);
            PipeBarrier<PIPE_V>();
            Mul(transF32,transF32,sumWork,rowsPad,static_cast<uint8_t>(width),byRow);
        } else {
            Mul(transF32,transF32,rstd32,rowsPad,static_cast<uint8_t>(width),byRow);
        }
        PipeBarrier<PIPE_V>();
        Gather(y32.template ReinterpretCast<uint32_t>(),transU32,idxU32,0U,elems);
        PipeBarrier<PIPE_V>();
        const uint8_t step=static_cast<uint8_t>(rowStride/8U);
        const BinaryRepeatParams perCol{1,1,1,step,step,0};
        if (!gScalar) {
            Mul(y32,y32,g32,width,static_cast<uint8_t>(rows),perCol);
            PipeBarrier<PIPE_V>();
        }
        if (bScalar) Adds(y32,y32,b0,elems);
        else Add(y32,y32,b32,width,static_cast<uint8_t>(rows),perCol);
        PipeBarrier<PIPE_V>();
        Cast(output.template ReinterpretCast<bfloat16_t>(),y32,RoundMode::CAST_RINT,elems);
