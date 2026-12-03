#!/bin/bash
# Wide-striped working copies of the flat K operators (the transferred inputs are left untouched).
# 8 parallel dd streams per file, then a full byte comparison; VERIFIED is written only if both match.
set -uo pipefail
SRC=/lustre/orion/geo165/proj-shared/cascadia_oed/files
D=/lustre/orion/geo165/proj-shared/cascadia_oed/work_striped
cd $D; rm -f VERIFIED
ok=1
for f in K_prior_4.h5 K_prior_4_lagrangian.h5; do
  sz=$(stat -c %s $SRC/$f); bs=$((64*1024*1024)); nblk=$(( (sz + bs - 1) / bs )); per=$(( (nblk + 7) / 8 ))
  echo "$(date +%T) copy $f ($sz bytes, $nblk blocks)"
  truncate -s $sz $f.part
  for i in 0 1 2 3 4 5 6 7; do
    nice dd if=$SRC/$f of=$f.part bs=$bs skip=$((i*per)) seek=$((i*per)) count=$per conv=notrunc status=none &
  done
  wait
  [ "$(stat -c %s $f.part)" = "$sz" ] || { echo "size mismatch $f"; ok=0; continue; }
  echo "$(date +%T) compare $f"
  if nice cmp $SRC/$f $f.part; then mv $f.part $f; echo "$(date +%T) $f identical"; else echo "$f DIFFERS"; ok=0; fi
done
[ $ok = 1 ] && date > VERIFIED && echo "ALL VERIFIED"
