set -e
tags="base top core t20 c21 fast simple small"
for s in a b; do
 for t in $tags; do
  if [ "$t" != base ] && [ "$t" != top ]; then
   until test -f $t/build.exit; do sleep 2; done
   if ! grep -qx 0 "$t/build.exit"; then echo "failed build $t"; continue; fi
  fi
  python3 "$w/hardware500.py" "$r/$t" "$s"
 done
 tags="small simple fast c21 t20 core top base"
done
echo done
