#!/bin/bash
# Trains the policies again. Nothing in policies/ is overwritten, new runs go to runs/.
source "$(dirname "$0")/scripts/common.sh"
need_setup

choice=$1
if [ -z "$choice" ]; then
  cat <<'MENU'
What do you want to train?
  quick    a few updates of everything, to see that it works   (1 minute)
  grid     the 5 x 5 grid policy that flew                     (5 to 15 minutes)
  run6     level 1, run 6, from scratch                        (about 1 hour)
  run7     level 1, run 7, with the warm start                 (about 1 hour)
  level2   level 2, run 4                                      (about 1 hour)
  level3   level 3, the 6 runs that lead to run 14             (about 10 hours)
MENU
  read -r -p "Type one: " choice
fi

set -e
trap 'echo "Stopped by an error."; finish 1' ERR
stamp=$(date +%Y-%m-%d_%H%M%S)
R=runs/train_$stamp
case "$choice" in
  quick)
    "$PY" -m marlas.train_arena --out "$R/grid" --updates 20
    "$PY" -m level1.train --out "$R/run6" --target --seed 6 --updates 10 --eval-every 10
    "$PY" -m level1.train --out "$R/run7" --target --seed 7 --bc 2 --updates 10 --eval-every 10
    "$PY" -m level2.train --out "$R/level2" --updates 2 --bc 1 --drones 256
    "$PY" -m level2.train --sim level3 --out "$R/level3" --updates 2 --bc 1 --drones 256
    echo "The scores are bad after so few updates. This only shows that the training runs."
    ;;
  grid)
    "$PY" -m marlas.train_arena --out "$R"
    "$PY" -m marlas.evaluate_arena --policy "$R/policy.pt"
    ;;
  run6|run7)
    warm=""; [ "$choice" = run7 ] && warm="--bc 150"
    "$PY" -m level1.train --out "$R" --target --updates 4000 --seed "${choice#run}" $warm
    "$PY" -m level1.export "$R"
    "$PY" -m level1.evaluate --run "$R" --out "${R}_eval"
    ;;
  level2)
    "$PY" -m level2.train --out "$R" --bc 40 --updates 600 --seed 4 --threads 5
    "$PY" -m level2.export "$R"
    "$PY" -m level2.evaluate --runs "$R" --out "${R}_eval"
    ;;
  level3)
    # each run continues from the one before, see docs/02_training_pipeline.md
    common=(--sim level3 --steps 256 --gamma 0.995)
    "$PY" -m level2.train "${common[@]}" --out "$R/run1" --bc 100 --updates 600 --seed 1 --threads 5
    "$PY" -m level2.train "${common[@]}" --out "$R/run3" --init "$R/run1/policy.pt" --updates 300 --seed 3
    "$PY" -m level2.train "${common[@]}" --out "$R/run5" --init "$R/run3/policy.pt" --updates 300 --seed 5
    "$PY" -m level2.train "${common[@]}" --out "$R/run8" --init "$R/run5/policy.pt" --updates 500 --seed 8 --lr 1e-4
    "$PY" -m level2.train "${common[@]}" --out "$R/run9" --init "$R/run8/policy.pt" --updates 400 --seed 9 --lr 1e-4 --ref-amax 1 4
    "$PY" -m level2.train "${common[@]}" --out "$R/run14" --init "$R/run9/policy.pt" --updates 500 --seed 14 --lr 1e-4 \
        --ref-amax 1 4 --reset-std -2 --rand act_delay=0,2 obs_delay=0,3
    "$PY" -m level3.export "$R/run14"
    "$PY" -m level3.evaluate --runs "$R/run14" --out "${R}_eval"
    ;;
  *) echo "I don't know '$choice'."; finish 1 ;;
esac
echo
echo "Done. Everything is in $R"
finish
