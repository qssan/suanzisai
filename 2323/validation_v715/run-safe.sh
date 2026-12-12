set -e
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export PATH=/usr/local/python3.12.13/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/python3.12.13/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/workspace/ctd_v78_hw
r=/workspace/ctd_v715_hw
b=/workspace/ctd_v714_hw/work/final
f=$r/work/fold_safe
s=$r/work/stripe_safe
m=$r/work/mix_safe
one() {
  while [ ! -f "$1-build.exit" ]; do sleep 2; done
  test "$(cat "$1-build.exit")" = 0
  python3 /workspace/ctd_v713_hw/hardware_all11_713.py "$r/work/$1" all11
  python3 $r/hardware_key5715.py strict "$r/work/$1" k5strict
}
one fold_safe
one mix_safe
one stripe_safe
k() { python3 $r/hardware_key5715.py timing "$@"; }
g() { python3 /workspace/ctd_v78_hw/hardware500.py "$@"; }
k $b safek5a
k $s k5a
k $f k5a
k $m k5a
k $m k5b
k $f k5b
k $s k5b
k $b safek5b
g $b safea
g $f a
g $s a
g $s b
g $f b
g $b safeb
for t in "$b safe" "$s " "$f "; do
  read -r root prefix <<< "$t"
  python3 /workspace/ctd_v713_hw/hardware_holdout713.py $root ${prefix}holdout
  python3 /workspace/ctd_v713_hw/hardware_coldfinal713.py $root ${prefix}cold
  python3 $r/hardware_key5715.py cold $root ${prefix}k5cold
done
python3 /workspace/ctd_v78_hw/hardware_stress79.py $s stress
python3 /workspace/ctd_v78_hw/hardware_bias78.py $s bias
python3 /workspace/ctd_v78_hw/hardware_re78.py $s edge
