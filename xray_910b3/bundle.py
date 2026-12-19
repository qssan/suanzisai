from pathlib import Path
import zipfile, shutil
D=Path(__file__).resolve().parent
Z=dict(zip(('2323_V736','2323_V767','2326_V57A','2326_V61A','2327_v57_01','2327_v58_01'),"""ConfusionTransposeD_2323_V736_V731_NLAST_GRAIN2048.zip
ConfusionTransposeD_2323_V767_RE_GUARDED_COMBO_CODEX_CLEAN38.zip
LayerNormV3_2326_V57A_TINY_W512_BRS_910B3_PASS.zip
LayerNormV3_2326_V61A_SAFE_4PATCH_CODEX_CLEAN38.zip
MultilabelMarginLoss_2327_v57_01_V47_SAFE_RECOVERY_CODEX_CLEAN38.zip
MultilabelMarginLoss_2327_v58_01_ARCH_REBUILD_CODEX_CLEAN38.zip""".splitlines()))
def source(k):
    p=D/'baselines'/Z[k]
    return p if p.exists() else D.parent/k[:4]/'历史压缩包'/Z[k]
def extract(k,p):
    with zipfile.ZipFile(source(k)) as z:
        for i in z.infolist():
            a=Path(i.filename).parts
            if 'code' not in a or i.is_dir(): continue
            assert '..' not in a
            f=p.joinpath(*a[a.index('code'):])
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(z.read(i))
            if f.suffix=='.sh': f.chmod(0o755)
    return p/'code'
