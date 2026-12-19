# 2323 Stage 3

原 S3A 对 [8,256,512] 的实际 Grid 为 span=inner=256、width=96、rows=512、step=512，末块 32 行，5HD 未触发。现仅对连续三维批次、整行 512B 对齐且 pack=1 的网格选更小的 16 倍数整除宽度，更新 planes、jobs 和 tableRows。该例改为 64 行，保持原步长、整块、16 位和地址守卫，允许严格校验的第三根批轴。重新运行 verify.py 得 1,520 例，1,174,987,200 字节，峰值 192,512 B。对齐 batch5HD_3d 在 key 6 有 48 写核、256 次 5HD、0 次 Gather、65,536 B UB。尚未实测此分块的延迟。

S2D 的 22.4% 加速仅属 S2D。HalfGrid 的 repeat=span/16≤32，源重复步长为 width≤128，目的重复步长为 1；GM stride 没有直接写入这些字段。rows 与 width 均为 16 的倍数时，尾块仍为 16 的倍数。没有隐藏输入或错误 PC，不能断言有一条放宽条件必然触发 RE。
