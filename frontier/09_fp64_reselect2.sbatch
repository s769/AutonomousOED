#!/bin/bash
#SBATCH -J aoed09_fp64r2
#SBATCH -A geo165
#SBATCH -p batch
#SBATCH -N 2
#SBATCH -t 02:00:00
#SBATCH -o %x-%j.out
# Round 2, double-precision greedy re-selection of the remaining stored 175-sensor designs.  Submit from the repo root.
#
#   STAGE=k64     sbatch -N 4 --export=ALL,STAGE=k64[,BUILD="K:lag_nt420 M:lag_nt420"] frontier/09_fp64_reselect2.sbatch
#                 fp64 copies of the fp32-stored 2-D K / M files (frontier/tools/build_2d_fp64.py create, run,
#                 verify) into $R2/K64 and $R2/M64; restartable; a file is used by STAGE=select only once its
#                 .VERIFIED exists.  Default BUILD: all six (K and M of lag_nt420, eul_nt256, lag_nt256);
#                 BUILD=W:all builds the fp64 M_disp_* / M_hist_* of all four setups (lagrangian/build_m_weighted.py
#                 --dtype float64, one pass) and verifies each with build_2d_fp64.py verify --kind Mdisp|Mhist.
#   STAGE=select  sbatch -N <nodes> --export=ALL,CASES=<case>[,<case>...] frontier/09_fp64_reselect2.sbatch
#                 (default stage) the cases of the table below, one srun each, in the order given; CASES=groupA,
#                 groupB, groupOPT or all select by group.  One case per job lets several run in parallel.
#                 Restartable: select_velocity cases restart from their checkpoint (--restart_from), block-greedy
#                 cases skip finished branches; resubmit until the log says "<case>: complete".
#                 K_STORAGE=fp32 runs on the fp32-stored 2-D K / M instead (output in $R2/designs_k32; validation
#                 against round 1 only).
#   STAGE=probe   sbatch -N 8 -t 00:30:00 --export=ALL,PROBES="<case>:<mode>[:<rpn>] ..." frontier/09_fp64_reselect2.sbatch
#                 memory probes of 420 s cases on PROBE_NODES (2) nodes each, in parallel lanes: mode scratch = the
#                 first iterations from an empty design (killed after PROBE_SECONDS), mode restart = restart from the
#                 stored design's first PROBE_K (172) sensors and select up to 175.  Output $R2/probe/.
#   STAGE=eval    sbatch -N 2 --export=ALL,STAGE=eval[,EVAL_RPN=4] frontier/09_fp64_reselect2.sbatch
#                 fp64 objective of the stored and the fp64 order at every k (frontier/tools/fp64_eval_orders.py:
#                 select_velocity.GreedyState in fp64 on the fp64-stored inputs, one GPU per design) for every
#                 finished case whose order differs; restartable.
#   STAGE=pmcmds  bash frontier/09_fp64_reselect2.sbatch pmcmds      Perlmutter command lines (80 GB A100s) for the
#                 cases with NODES=PM in the table (they do not fit a 64 GB GCD), or CASES=...
#   STAGE=compare bash frontier/09_fp64_reselect2.sbatch compare     (login node) provenance.csv, compare2/,
#                 manifest.json and README.md (frontier/tools/fp64_reselect.py compare2).
#
# Case table: CASE ROUTE NODES GROUP [RPN].  Node counts from the memory probes of round 2 (README of $R2).  CASE is the stored design name (<obj>_<setup>[_vnr<alpha>]); the inputs
# follow from it (kfile/bfile/mfile below); ROUTE sv = select_velocity.py --precision double with the options of the
# stored selection (oed_run.py / frontier/06_disp_goal.sbatch), bg = fp64 block greedy (mixed_obs/run_study.py,
# flat fp64 operators, pressure-only doptimal/qoi/aqoi only).  NODES: 256 s cases 2; 420 s see the probe results
# in $R2/README.md (a case needing more than a GCD's memory cannot run here: Perlmutter commands in $R2/README.md).
# RPN: ranks (GCDs) per node, default 8; fewer ranks per node leave more host memory per rank (--kt_host keeps a
# (175 nt)^2 fp64 Kt in pinned host memory per rank, 43 GB at 420 s).  CASE_NODES / CASE_RPN override both.
# Output: $R2/designs/f64_<CASE>.txt (+ .timing.json, .case.json), logs $R2/logs/, $AOED_RESULTS/logs/.
set -uo pipefail
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then cd "$SLURM_SUBMIT_DIR"; fi
source frontier/env.sh
STAGE=${STAGE:-${1:-select}}
R2=$AOED_RESULTS/fp64_reselect2
F=$AOED_DATA_ROOT/files
O=$F/lagr_oed
K_STORAGE=${K_STORAGE:-fp64}
NN=${SLURM_NNODES:-1}
JOB=${SLURM_JOB_ID:-login}
mkdir -p "$R2/logs/timing" "$R2/designs" "$R2/designs_k32" "$R2/runs" "$R2/specs" "$R2/probe" "$AOED_RESULTS/logs"
exec > >(tee -a "$AOED_RESULTS/logs/09_fp64r2_${STAGE}_${JOB}.log") 2>&1
case $STAGE in select|probe|eval)
  aoed_is_done validate || { echo "run frontier/00_validate.sbatch first (no $AOED_RESULTS/.done/validate)"; exit 1; };;
esac
TOOLS=frontier/tools
PYL="env AOED_NO_MPI_PREIMPORT=1 python -u"

read -r -d '' CASE_TABLE <<'EOF'
# group A: paired pressure + velocity, all four objectives, both windows and pressures, alpha 1 and 0.0154
qoi_eul_nt256_VP                 sv 2 A
qoi_lag_nt256_VP                 sv 2 A
qoi_eul_nt256_VP_vnr0.0154       sv 2 A
qoi_lag_nt256_VP_vnr0.0154       sv 2 A
aqoi_eul_nt256_VP                sv 2 A
aqoi_lag_nt256_VP                sv 2 A
aqoi_eul_nt256_VP_vnr0.0154      sv 2 A
aqoi_lag_nt256_VP_vnr0.0154      sv 2 A
doptimal_eul_nt256_VP            sv 2 A
doptimal_lag_nt256_VP            sv 2 A
doptimal_eul_nt256_VP_vnr0.0154  sv 2 A
doptimal_lag_nt256_VP_vnr0.0154  sv 2 A
aoptimal_eul_nt256_VP            sv 2 A
aoptimal_lag_nt256_VP            sv 2 A
aoptimal_eul_nt256_VP_vnr0.0154  sv 2 A
aoptimal_lag_nt256_VP_vnr0.0154  sv 2 A
qoi_eul_nt420_VP                 sv 2 A
qoi_lag_nt420_VP                 sv 2 A
qoi_eul_nt420_VP_vnr0.0154       sv 2 A
qoi_lag_nt420_VP_vnr0.0154       sv 2 A
aqoi_eul_nt420_VP                sv 2 A
aqoi_lag_nt420_VP                sv 2 A
aqoi_eul_nt420_VP_vnr0.0154      sv 2 A
aqoi_lag_nt420_VP_vnr0.0154      sv 2 A
doptimal_eul_nt420_VP            sv 2 A
doptimal_lag_nt420_VP            sv 2 A
doptimal_eul_nt420_VP_vnr0.0154  sv 2 A
doptimal_lag_nt420_VP_vnr0.0154  sv 2 A
aoptimal_eul_nt420_VP            sv 4 A 4
aoptimal_lag_nt420_VP            sv 4 A 4
aoptimal_eul_nt420_VP_vnr0.0154  sv 4 A 4
aoptimal_lag_nt420_VP_vnr0.0154  sv 4 A 4
# group B: every other stored design without an fp64 re-selection (standard A and displacement objectives)
aoptimal_eul_nt256               sv 2 B
aoptimal_lag_nt256               sv 2 B
aoptimal_eul_nt420               sv 2 B
aoptimal_lag_nt420               sv 2 B
adisp_eul_nt256                  sv 2 B
adisp_lag_nt256                  sv 2 B
adisp_eul_nt420                  sv 2 B
adisp_lag_nt420                  sv 2 B
ahist_eul_nt256                  sv 2 B
ahist_lag_nt256                  sv 2 B
ahist_eul_nt420                  sv 2 B
ahist_lag_nt420                  sv 2 B
adisp_eul_nt256_VP               sv 2 B
adisp_lag_nt256_VP               sv 2 B
adisp_eul_nt256_VP_vnr0.0154     sv 2 B
adisp_lag_nt256_VP_vnr0.0154     sv 2 B
adisp_eul_nt420_VP               sv 4 B 4
adisp_lag_nt420_VP               sv 4 B 4
adisp_eul_nt420_VP_vnr0.0154     sv 4 B 4
adisp_lag_nt420_VP_vnr0.0154     sv 4 B 4
ahist_eul_nt256_VP               sv 2 B
ahist_lag_nt256_VP               sv 2 B
ahist_eul_nt256_VP_vnr0.0154     sv 2 B
ahist_lag_nt256_VP_vnr0.0154     sv 2 B
ahist_eul_nt420_VP               sv 4 B 4
ahist_lag_nt420_VP               sv 4 B 4
ahist_eul_nt420_VP_vnr0.0154     sv 4 B 4
ahist_lag_nt420_VP_vnr0.0154     sv 4 B 4
# optional: true-fp64 repeats of Perlmutter fp64 re-selections that ran on fp32-stored 2-D K (check3_precision),
# and the two other velocity noise ratios of vel_noise/ (outside the alpha in {1, 0.0154} convention)
doptimal_eul_nt256               bg 2 OPT
doptimal_lag_nt256               bg 2 OPT
doptimal_lag_nt420               bg 2 OPT
aqoi_lag_nt256                   bg 2 OPT
aqoi_eul_nt420_VP_vnr1.54        sv 2 OPT
aqoi_lag_nt420_VP_vnr1.54        sv 2 OPT
aqoi_eul_nt420_VP_vnr1.54e-4     sv 2 OPT
aqoi_lag_nt420_VP_vnr1.54e-4     sv 2 OPT
EOF

# ---- case -> inputs -----------------------------------------------------------------------------------------
c_obj() { echo "${1%%_*}"; }
c_tag() { local r=${1#*_}; echo "${r%%_VP*}"; }                       # eul_nt256
c_paired() { case $1 in *_VP*) echo 1;; *) echo 0;; esac; }
c_alpha() { case $1 in *_vnr*) echo "${1##*_vnr}";; *_VP*) echo 1;; *) echo -;; esac; }
verified() { [ -n "${PM_MODE:-}" ] || [ -f "$1.VERIFIED" ]; }   # PM_MODE: Perlmutter command lines (not checked)
kfile() {  # kfile TAG -> path and storage label
  local t=$1
  if [ "$t" = eul_nt420 ]; then echo "$F/K_prior_4_2d_rebuilt.h5 fp64"; return; fi
  if [ "$K_STORAGE" = fp64 ]; then
    verified "$R2/K64/K_${t}_2d.h5" && { echo "$R2/K64/K_${t}_2d.h5 fp64"; return; }
    echo "MISSING fp64"; return
  fi
  echo "$O/K_${t}_2d.h5 fp32-stored"
}
bfile() { [ "$1" = eul_nt420 ] && echo "$F/GFqs_prior_4_2d.h5" || echo "$O/B_$1.h5"; }   # all fp64
mfile() {  # mfile OBJ TAG -> path and storage label (fp64: $R2/M64, verified; K_STORAGE=fp32: the stored fp32 files)
  local o=$1 t=$2
  case $o in
    adisp|ahist)
      local w=${o#a}
      if [ "$K_STORAGE" = fp64 ]; then
        verified "$R2/M64/M_${w}_${t}_2d.h5" && echo "$R2/M64/M_${w}_${t}_2d.h5 fp64" || echo "MISSING fp64"
      else echo "$O/M_${w}_${t}_2d.h5 fp32-stored"; fi;;
    aoptimal)
      if [ "$t" = eul_nt420 ]; then echo "$O/M_eul_nt420_2d.h5 fp64"
      elif [ "$K_STORAGE" = fp64 ]; then
        verified "$R2/M64/M_${t}_2d.h5" && echo "$R2/M64/M_${t}_2d.h5 fp64" || echo "MISSING fp64"
      else echo "$O/M_${t}_2d.h5 fp32-stored"; fi;;
    *) echo "- -";;
  esac
}
stored_file() {  # the stored design of a case
  local n=$1 f
  for f in "$O/designs/$n.txt" "$AOED_RESULTS/disp_goal/designs/$n.txt" "$O/alpha0154/designs/${n%_vnr0.0154}.txt" \
           "$O/vel_noise/designs/$n.txt"; do
    case $f in */alpha0154/*) [ "${n%_vnr0.0154}" = "$n" ] && continue;; esac
    [ -s "$f" ] && { echo "$f"; return; }
  done
  echo MISSING
}
outdir() { [ "$K_STORAGE" = fp64 ] && echo "$R2/designs" || echo "$R2/designs_k32"; }
rows() { local n; n=$(grep -vc '^#' "$1" 2>/dev/null); echo "${n:-0}"; }
case_row() { grep -v '^#' <<< "$CASE_TABLE" | awk -v c="$1" '$1 == c'; }
expand_cases() {  # names, or groupA / groupB / groupOPT / all
  local x
  for x in ${1//,/ }; do
    case $x in
      all) grep -v '^#' <<< "$CASE_TABLE" | awk '$4 != "OPT" {print $1}';;
      group*) grep -v '^#' <<< "$CASE_TABLE" | awk -v g="${x#group}" '$4 == g {print $1}';;
      *) [ -n "$(case_row "$x")" ] && echo "$x" || echo "unknown case $x" >&2;;
    esac
  done
}

# sv_cmd CASE CHECKPOINT -> the select_velocity.py argument list (one per line), or an error line
sv_cmd() {
  local c=$1 ck=$2 o t p al k kst b m mst
  o=$(c_obj "$c"); t=$(c_tag "$c"); p=$(c_paired "$c"); al=$(c_alpha "$c")
  read -r k kst <<< "$(kfile "$t")"; read -r m mst <<< "$(mfile "$o" "$t")"; b=$(bfile "$t")
  [ "$k" = MISSING ] && { echo "ERROR no verified fp64 K for $t ($R2/K64)"; return 1; }
  [ "$m" = MISSING ] && { echo "ERROR no verified fp64 M for $t ($R2/M64)"; return 1; }
  printf '%s\n' select_velocity.py "$k" 175 --r_sq 10000.0 --precision double --objective "$o" \
    --checkpoint_file "$ck" --verbose
  if [ "$p" = 1 ]; then
    printf '%s\n' --velocity paired
    case $t in lag_*) echo --lagrangian;; esac
    [ "$al" != 1 ] && printf '%s\n' --vel_noise_ratio "$al"
  else
    printf '%s\n' --velocity none
  fi
  case $o in
    qoi) printf '%s\n' --h5_store_B "$b" --gamma_q "$F/Kq_prior_4.h5";;
    aqoi) printf '%s\n' --h5_store_B "$b";;
    aoptimal|adisp|ahist) printf '%s\n' --h5_store_M "$m"; [ "$p" = 1 ] && echo --kt_host;;
  esac
}

case_json() {  # case_json CASE ROUTE NODES FILE KSTORAGE MFILE MSTORAGE CMD...
  local c=$1 route=$2 nodes=$3 out=$4 kst=$5 m=$6 mst=$7; shift 7
  $PYL $TOOLS/fp64_reselect.py casejson --case "$c" --route "$route" --nodes "$nodes" --out "$out" \
    --k-storage "$kst" --m-file "$m" --m-storage "$mst" --stored "$(stored_file "$c")" --job "$JOB" \
    --col-panels "${AOED_SV_COL_PANELS:-0}" -- "$@"
}

srun_rpn() {  # srun_rpn NODES RPN PROGRAM ARGS...
  local nn=$1 rpn=$2; shift 2
  aoed_srun_n "$nn" $((nn * rpn)) "$@"
}
run_sv() {  # run_sv CASE NODES RPN
  local c=$1 nn=$2 rpn=${3:-8} d ck extra="" t k kst m mst
  d=$(outdir); ck=$d/f64_$c.txt
  if [ "$(rows "$ck")" -ge 175 ]; then aoed_log "$c: complete"; return 0; fi
  mapfile -t cmd < <(sv_cmd "$c" "$ck")
  case ${cmd[0]} in ERROR*) aoed_log "$c: ${cmd[0]}"; return 1;; esac
  t=$(c_tag "$c"); read -r k kst <<< "$(kfile "$t")"; read -r m mst <<< "$(mfile "$(c_obj "$c")" "$t")"
  case_json "$c" select_velocity "$nn" "${ck%.txt}.case.json" "$kst" "$m" "$mst" "${cmd[@]}"
  [ -s "$ck" ] && extra="--restart_from $ck"
  aoed_log "$c: select_velocity on $nn nodes x $rpn ranks ($(rows "$ck") rows so far) K $kst, M $mst $extra"
  if [ -n "${SV_TIMEOUT:-}" ]; then  # testing: stop the selection after SV_TIMEOUT seconds (restart test)
    timeout "$SV_TIMEOUT" bash -c "$(declare -f aoed_srun_n srun_rpn); srun_rpn $nn $rpn $AOED_PY $(printf '%q ' "${cmd[@]}") $extra" \
      >> "$R2/logs/sv_${c}${K_STORAGE/fp64/}.log" 2>&1
  else
    srun_rpn "$nn" "$rpn" $AOED_PY "${cmd[@]}" $extra >> "$R2/logs/sv_${c}${K_STORAGE/fp64/}.log" 2>&1
  fi
  local rc=$?
  [ -f "$ck.timing.json" ] && cp "$ck.timing.json" "$R2/logs/timing/${c}${K_STORAGE/fp64/}.$JOB.timing.json"
  aoed_log "  $c exit $rc, rows $(rows "$ck")"
  [ "$(rows "$ck")" -ge 175 ] && aoed_log "$c: complete"
}

run_bg() {  # run_bg CASE NODES   (pressure-only doptimal / qoi / aqoi; flat fp64 operators)
  local c=$1 nn=$2 o t spec out
  o=$(c_obj "$c"); t=$(c_tag "$c"); spec=$R2/specs/$c.json; out=$R2/runs/$c
  if [ "$(rows "$R2/designs/f64_$c.txt")" -ge 175 ]; then aoed_log "$c: complete"; return 0; fi
  if [ ! -s "$out/F64_${o}__g_${o}.json" ]; then
  $PYL $TOOLS/fp64_reselect.py spec --out "$R2/specs" --designs "$o:$t" --file "$spec"
  case_json "$c" block_greedy "$nn" "$R2/designs/f64_$c.case.json" fp64 - - \
    mixed_obs/run_study.py --setup "$t" --spec "$spec" --out "$out"
  aoed_log "$c: fp64 block greedy on $nn nodes"
  export AOED_CHOL_LOOP=${AOED_CHOL_LOOP:-1}  # batched fp64 Cholesky crash on ROCm (frontier/03_mixed.sbatch)
  aoed_srun "$nn" $AOED_PY mixed_obs/run_study.py --setup "$t" --spec "$spec" --out "$out" >> "$R2/logs/bg_$c.log" 2>&1
  aoed_log "  $c exit $?"
  fi
  [ -s "$out/F64_${o}__g_${o}.json" ] && $PYL $TOOLS/fp64_reselect.py bgdesign --case "$c" \
    --json "$out/F64_${o}__g_${o}.json" --out "$R2/designs/f64_$c.txt" && aoed_log "$c: complete"
}

if [ "$STAGE" = select ]; then
  [ -n "${CASES:-}" ] || { echo "set CASES (case names, groupA, groupB, groupOPT or all)"; exit 1; }
  for c in $(expand_cases "$CASES"); do
    read -r _ route nodes _ rpn <<< "$(case_row "$c")"
    nodes=${CASE_NODES:-$nodes}; rpn=${CASE_RPN:-${rpn:-8}}
    if [ "$nodes" -gt "$NN" ]; then aoed_log "$c needs $nodes nodes, the job has $NN: skipped"; continue; fi
    if [ "$route" = sv ]; then run_sv "$c" "$nodes" "$rpn"; else run_bg "$c" "$nodes"; fi
  done
fi

if [ "$STAGE" = k64 ]; then
  BUILD=${BUILD:-"K:lag_nt420 K:eul_nt256 K:lag_nt256 M:lag_nt420 M:eul_nt256 M:lag_nt256"}
  for b in $BUILD; do
    kind=${b%%:*}; tag=${b#*:}
    if [ "$kind" = W ]; then  # M_disp / M_hist, all four setups in one pass of build_m_weighted.py --dtype float64
      dir=$R2/M64; W="--kinds disp hist --pressures eul lag --windows 420 256 --dtype float64 --out-dir $dir"
      mkdir -p "$dir"
      $PYL lagrangian/build_m_weighted.py create $W --stripe 32 --src-offsets "$dir/M_eul_nt420_2d.h5.chunk_offsets.npy"
      sleep 30  # let the new files' size settle on every client
      aoed_log "build M_disp / M_hist (fp64) on $NN nodes"
      srun -u -N "$NN" -n $((8 * NN)) -c 7 --export=ALL $PYL lagrangian/build_m_weighted.py run $W --threads 6 \
        --work "$dir/work_weighted" --src-offsets "$dir/M_eul_nt420_2d.h5.chunk_offsets.npy" \
        >> "$R2/logs/build_M_weighted.log" 2>&1 </dev/null
      aoed_log "  run exit $?"
      if ! $PYL lagrangian/build_m_weighted.py verify $W --work "$dir/work_weighted" >> "$R2/logs/build_M_weighted.log" 2>&1; then
        aoed_log "  M_disp / M_hist: strips missing, resubmit (no verification yet)"; continue
      fi
      for kk in Mdisp Mhist; do for tt in eul_nt420 lag_nt420 eul_nt256 lag_nt256; do
        f=$dir/M_${kk#M}_${tt}_2d.h5
        [ -f "$f.VERIFIED" ] && continue
        srun -u -N "$NN" -n $((8 * NN)) -c 7 --export=ALL $PYL $TOOLS/build_2d_fp64.py verify --kind $kk --tag $tt \
          --out-dir "$dir" >> "$R2/logs/verify_${kk}_${tt}.log" 2>&1 </dev/null
        [ -f "$f.VERIFIED" ] && aoed_log "  $f VERIFIED" || aoed_log "  $f not verified yet"
      done; done
      continue
    fi
    dir=$R2/${kind}64; f=$dir/${kind}_${tag}_2d.h5
    if [ -f "$f.VERIFIED" ]; then aoed_log "$f verified"; continue; fi
    mkdir -p "$dir"; lfs setstripe -c 16 "$dir" 2>/dev/null || true
    $PYL $TOOLS/build_2d_fp64.py create --kind "$kind" --tag "$tag" --out-dir "$dir"
    aoed_log "build $f on $NN nodes"
    srun -u -N "$NN" -n $((8 * NN)) -c 7 --export=ALL $PYL $TOOLS/build_2d_fp64.py run --kind "$kind" --tag "$tag" \
      --out-dir "$dir" >> "$R2/logs/build_${kind}_${tag}.log" 2>&1 </dev/null
    aoed_log "  run exit $?; verify"
    srun -u -N "$NN" -n $((8 * NN)) -c 7 --export=ALL $PYL $TOOLS/build_2d_fp64.py verify --kind "$kind" --tag "$tag" \
      --out-dir "$dir" >> "$R2/logs/verify_${kind}_${tag}.log" 2>&1 </dev/null
    [ -f "$f.VERIFIED" ] && aoed_log "  $f VERIFIED" || aoed_log "  $f not verified yet (see $f.verify.json / log)"
  done
fi

if [ "$STAGE" = probe ]; then
  PROBE_NODES=${PROBE_NODES:-2}; PROBE_K=${PROBE_K:-172}; PROBE_SECONDS=${PROBE_SECONDS:-420}
  PROBE_SECONDS_RESTART=${PROBE_SECONDS_RESTART:-900}
  probe_one() {  # probe_one CASE MODE [RPN]
    local c=$1 mode=$2 rpn=${3:-8} ck d=$R2/probe extra="" st
    ck=$d/${c}_$mode.r$rpn.txt; rm -f "$ck" "$ck.timing.json"
    mapfile -t cmd < <(sv_cmd "$c" "$ck")
    case ${cmd[0]} in ERROR*) aoed_log "probe $c $mode: ${cmd[0]}"; return 1;; esac
    if [ "$mode" = restart ]; then
      st=$(stored_file "$c"); grep -v '^#' "$st" | head -n "$PROBE_K" > "$d/${c}_prefix$PROBE_K.txt"
      extra="--restart_from $d/${c}_prefix$PROBE_K.txt"
    fi
    aoed_log "probe $c $mode on $PROBE_NODES nodes x $rpn ranks $extra"
    local lim=$PROBE_SECONDS; [ "$mode" = restart ] && lim=$PROBE_SECONDS_RESTART
    local lg=$d/${c}_$mode.r$rpn.$JOB.log
    timeout "$lim" bash -c "$(declare -f aoed_srun_n srun_rpn); srun_rpn $PROBE_NODES $rpn $AOED_PY $(printf '%q ' "${cmd[@]}") $extra" \
      > "$lg" 2>&1
    aoed_log "  probe $c $mode r$rpn exit $? peak $(grep -o 'GPU Peak: [0-9.]*GB' "$lg" | tail -1)"
  }
  export SLURM_EXACT=1
  pids=()
  lanes=$((NN / PROBE_NODES)); i=0
  declare -a LANE
  for pm in ${PROBES:?set PROBES=\"case:mode ...\"}; do LANE[$((i % lanes))]+="$pm "; i=$((i + 1)); done
  for l in $(seq 0 $((lanes - 1))); do
    ( for pm in ${LANE[$l]:-}; do IFS=: read -r pc pmode prpn <<< "$pm"; probe_one "$pc" "$pmode" "${prpn:-8}"; done ) &
    pids+=($!)
  done
  wait "${pids[@]}"
  sacct -j "$JOB" --format=JobID%20,Elapsed,MaxRSS,MaxRSSNode,State -P > "$R2/probe/sacct.$JOB.txt" 2>/dev/null
fi

if [ "$STAGE" = eval ]; then
  $PYL $TOOLS/fp64_reselect.py evaljobs --r2 "$R2" --out "$R2/eval/jobs.json" ${EVAL_ALL:+--all}
  # EVAL_RPN: evaluations per node; 420 s paired standard A / adisp / ahist pin a 43 GB Kt in host memory per task
  # (kt_host, as the selection): use EVAL_RPN=4 when they are among the jobs
  srun_rpn "$NN" "${EVAL_RPN:-8}" $AOED_PY $TOOLS/fp64_eval_orders.py --jobs "$R2/eval/jobs.json" --out-dir "$R2/eval" \
    >> "$R2/logs/eval_$JOB.log" 2>&1
  aoed_log "eval exit $?"
fi

pm_cmds() {  # bash frontier/09_fp64_reselect2.sbatch pmcmds   (CASES=..., default: rows with NODES=PM)
  # command lines for Perlmutter (80 GB A100s, -C 'gpu&hbm80g'), paths under its files/ tree; the fp64 K / M copies
  # are built there with the same tool (aoed_paths defaults are the Perlmutter paths)
  PMF=/pscratch/sd/s/skw/CDS_SHARED/mw-mesh-420s/files
  F=$PMF; O=$PMF/lagr_oed; R2=${PM_R2:-$PMF/lagr_oed/fp64_reselect2}; PM_MODE=1; K_STORAGE=fp64
  sel=${CASES:-$(grep -v '^#' <<< "$CASE_TABLE" | awk '$3 == "PM" {print $1}' | tr '\n' ,)}
  echo "# Perlmutter, from the AutonomousOED checkout (this branch), environment as in"
  echo "# lagr_oed/verification/check3_precision/jobs/env.sh; R2=$R2"
  echo "# 1. fp64 2-D files (CPU or GPU nodes; restartable; then verify, which writes <file>.VERIFIED):"
  for b in K:lag_nt420 K:eul_nt256 K:lag_nt256 M:lag_nt420 M:eul_nt256 M:lag_nt256; do
    k=${b%%:*}; t=${b#*:}
    echo "python frontier/tools/build_2d_fp64.py create --kind $k --tag $t --out-dir $R2/${k}64"
    echo "srun -N 4 --ntasks-per-node=16 -c 8 python frontier/tools/build_2d_fp64.py run --kind $k --tag $t --out-dir $R2/${k}64"
    echo "srun -N 4 --ntasks-per-node=16 -c 8 python frontier/tools/build_2d_fp64.py verify --kind $k --tag $t --out-dir $R2/${k}64"
  done
  echo "# 2. selections (sbatch -C 'gpu&hbm80g' -N 4 --ntasks-per-node=4 -c 32 --gpus-per-task=1 --gpu-bind=none;"
  echo "#    resubmit with --restart_from <checkpoint> until it holds 175 rows)"
  for c in ${sel//,/ }; do
    mapfile -t cmd < <(sv_cmd "$c" "$R2/designs/f64_$c.txt")
    echo "srun -u -N 4 --ntasks-per-node=4 -c 32 --gpus-per-task=1 --gpu-bind=none demo/select_wrapper.sh $(printf '%q ' "${cmd[@]}")"' $( [ -s CK ] && echo --restart_from CK )' | sed "s#CK#$R2/designs/f64_$c.txt#g"
  done
}
if [ "$STAGE" = pmcmds ]; then ( pm_cmds ); fi

if [ "$STAGE" = compare ]; then
  $PYL $TOOLS/design_provenance.py --out "$R2/provenance.csv"
  if grep -v '^#' <<< "$CASE_TABLE" | awk '$3 == "PM"' | grep -q .; then
    ( pm_cmds ) > "$R2/perlmutter_commands.sh"; aoed_log "wrote $R2/perlmutter_commands.sh"
  fi
  $PYL $TOOLS/fp64_reselect.py compare2 --r2 "$R2" --case-table <(grep -v '^#' <<< "$CASE_TABLE")
fi
aoed_log "STAGE $STAGE finished"
