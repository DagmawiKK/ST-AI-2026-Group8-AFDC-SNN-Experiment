#!/usr/bin/env bash
# The whole benchmark on one server: download the official data, build it, train three networks per dataset, run every
# method on them, report.
#
#   bash run_server.sh pilot              first: a short test of everything, on networks outside the study
#   bash run_server.sh pilot nmnist       the same test for some datasets only
#   bash run_server.sh data               only download and build the data
#   bash run_server.sh train              only train the networks and show their accuracy
#   bash run_server.sh                    the study: whatever is missing on N-MNIST, SHD, Fashion-MNIST and DVS128
#   bash run_server.sh dvs128             the study on this dataset only
#   bash run_server.sh rivals             the study without AFDC and its variants; the full command adds them later
#   SEEDS=30 bash run_server.sh dvs128    another number of searches per method; finished ones are kept
#   NETWORKS="2 3" bash run_server.sh dvs128    only these networks, so that several machines can share the work
#   WORKERS=2 bash run_server.sh          searches at once; without it, what the processor and the GPU allow
#   PYTHON=python3 bash run_server.sh     use an existing Python instead of making .venv
#
# Stop it at any time (pkill -f run_server.sh; pkill -f run_benchmark.py). The same command continues: downloads resume,
# and the trained networks and finished searches are kept.
set -euo pipefail
cd "$(dirname "$0")"

RUN=study
METHODS=
STOP_AFTER=
case ${1:-} in
pilot) RUN=pilot; shift ;;
data|train) STOP_AFTER=$1; shift ;;
rivals) METHODS=--rivals; shift ;;
esac
DATASETS=("$@")
[ $# -gt 0 ] || DATASETS=(nmnist shd fmnist dvs128)
SEEDS=${SEEDS:-0}      # 0: as planned
WORKERS=${WORKERS:-0}  # 0: automatic
NETWORKS=${NETWORKS:-1 2 3}
RAW=data/raw
BUILT=data/processed
OUTPUT=results/$RUN
FIGURES=figures/$RUN

for name in "${DATASETS[@]}"; do
    case $name in nmnist|shd|dvs128|fmnist) ;; *) echo "Unknown dataset: $name (nmnist, shd, dvs128, fmnist)"; exit 1 ;; esac
done

say() { printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"; }

# ---- 1. Environment -------------------------------------------------------------------------------------------------
if [ -z "${PYTHON:-}" ]; then
    [ -x .venv/bin/python ] || python3 -m venv .venv
    PYTHON=.venv/bin/python
    say "Installing the requirements"
    "$PYTHON" -m pip install --quiet -r requirements.txt
fi
"$PYTHON" -c "import torch; print('Device:', torch.cuda.get_device_name() if torch.cuda.is_available() else 'processor only. DVS128 and Fashion-MNIST will be very slow')"

# ---- 2. Download ----------------------------------------------------------------------------------------------------
matches() {  # file, md5 or sha256, expected sum
    [ -f "$1" ] && "$PYTHON" - "$@" <<'PY'
import hashlib, sys
digest = hashlib.new(sys.argv[2])
with open(sys.argv[1], "rb") as f:
    while block := f.read(1 << 22):
        digest.update(block)
sys.exit(digest.hexdigest() != sys.argv[3])
PY
}

fetch() {  # url, file, [md5 or sha256, expected sum]
    local url=$1 file=$2
    [ -f "$file" ] && return
    mkdir -p "$(dirname "$file")"
    for _ in 1 2 3 4 5 6 7 8; do
        say "Downloading $(basename "$file")"
        if curl -fL --retry 5 --retry-delay 5 --connect-timeout 30 -C - -o "$file.part" "$url"; then
            if [ $# -lt 4 ] || matches "$file.part" "$3" "$4"; then
                mv "$file.part" "$file"
                return
            fi
            echo "Wrong checksum, starting this file again"
            rm -f "$file.part"
        fi
        sleep 10
    done
    echo "Could not download $url"
    echo "If this repeats, delete $file.part and start again."
    exit 1
}

nmnist_is_complete() {  # checksums published by Mendeley Data
    matches $RAW/nmnist/Train.zip sha256 1a54ee392a5e5082a0bef52911cd9211f63b950a4905ccd8890553804d3335f9 &&
        matches $RAW/nmnist/Test.zip sha256 6ecfd5d85dbb49a631961d8dc3101871c5be53e645004ee34064f6557d169f09
}

download() {
    case $1 in
    nmnist)
        if ! nmnist_is_complete; then
            fetch https://data.mendeley.com/public-api/zip/468j46mzdv/download/1 $RAW/nmnist/bundle.zip
            "$PYTHON" - $RAW/nmnist <<'PY'
import shutil, sys, zipfile
from pathlib import Path
folder = Path(sys.argv[1])
with zipfile.ZipFile(folder / "bundle.zip") as bundle:
    for name in bundle.namelist():
        if Path(name).name in ("Train.zip", "Test.zip"):
            with bundle.open(name) as source, open(folder / Path(name).name, "wb") as target:
                shutil.copyfileobj(source, target)
PY
            rm -f $RAW/nmnist/bundle.zip
            if ! nmnist_is_complete; then
                echo "N-MNIST does not match its published checksums. Start again."
                exit 1
            fi
        fi ;;
    shd)
        fetch https://zenkelab.org/datasets/shd_train.h5.gz $RAW/shd/shd_train.h5.gz md5 d47c9825dee33347913e8ce0f2be08b0
        fetch https://zenkelab.org/datasets/shd_test.h5.gz $RAW/shd/shd_test.h5.gz md5 3062a80ec0c5719404d5b02e166543b1 ;;
    dvs128)  # IBM's own recordings, 2.9 GB
        fetch "https://ibm.ent.box.com/index.php?rm=box_download_shared_file&shared_name=3hiq58ww1pbbjrinh367ykfdf60xsfm8&file_id=f_211521748942" \
            $RAW/dvs128/DvsGesture.tar.gz md5 8a5c71fb11e24e5ca5b11866ca6c00a1 ;;
    fmnist)
        local site=http://fashion-mnist.s3-website.eu-central-1.amazonaws.com folder=data/fmnist/FashionMNIST/raw
        fetch $site/train-images-idx3-ubyte.gz $folder/train-images-idx3-ubyte.gz md5 8d4fb7e6c68d591d4c3dfef9ec88bf0d
        fetch $site/train-labels-idx1-ubyte.gz $folder/train-labels-idx1-ubyte.gz md5 25c81989df183df01b3e8a0aad5dffbe
        fetch $site/t10k-images-idx3-ubyte.gz $folder/t10k-images-idx3-ubyte.gz md5 bef4ecab320f06d8554ea6380940ec79
        fetch $site/t10k-labels-idx1-ubyte.gz $folder/t10k-labels-idx1-ubyte.gz md5 bb300cfdad3c16e7a12a480ee83cd310 ;;
    esac
}

# ---- 3. Build the fixed splits --------------------------------------------------------------------------------------
build() {  # dataset, [time bins, only for DVS128]
    local done_file=$BUILT/.$1${2:+_$2}.built
    [ -f "$done_file" ] && return
    say "Building $1${2:+ with $2 time bins}"
    case $1 in
    shd) gunzip -kf $RAW/shd/*.h5.gz ;;
    dvs128) tar -xzf $RAW/dvs128/DvsGesture.tar.gz -C $RAW/dvs128 ;;
    fmnist) gunzip -kf data/fmnist/FashionMNIST/raw/*.gz ;;
    esac
    if [ "$1" != fmnist ]; then
        "$PYTHON" -u src/data.py "$1" --raw "$RAW/$1" --output $BUILT ${2:+--bins "$2"}
    fi
    if [ "$1" = dvs128 ]; then rm -rf $RAW/dvs128/DvsGesture; fi  # unpacked copy only; the archive stays
    touch "$done_file"
}

benchmark() {  # dataset, extra options
    local folder=$BUILT
    if [ "$1" = fmnist ]; then folder=data/fmnist; fi
    "$PYTHON" -u src/run_benchmark.py "$@" --data-dir $folder --output $OUTPUT --seeds "$SEEDS" --workers "$WORKERS" \
        --networks $NETWORKS
}

report() {
    say "Tables and figures"
    "$PYTHON" src/study_report.py --results-dir $OUTPUT --fig-dir $FIGURES | tee $OUTPUT/report.md
}

if [ $RUN = pilot ]; then
    say "Unit tests"
    "$PYTHON" -m unittest discover -s tests > pilot_tests.log 2>&1 || { tail -40 pilot_tests.log; exit 1; }
    tail -3 pilot_tests.log
fi

for name in "${DATASETS[@]}"; do download "$name"; done
for name in "${DATASETS[@]}"; do
    build "$name"
    [ "$name" != dvs128 ] || build dvs128 16  # for networks 2 and 3
done
[ "$STOP_AFTER" != data ] || exit 0

if [ $RUN = pilot ]; then  # Fashion-MNIST is only downloaded and unpacked: it stays unseen until the study
    for name in "${DATASETS[@]}"; do
        [ "$name" = fmnist ] || { say "Pilot: $name"; benchmark "$name" --pilot; }
    done
    if compgen -G "$OUTPUT/*_results.json" > /dev/null; then report; fi
    say "PILOT PASSED. Everything ran from download to figures. Start the study with: bash run_server.sh"
    exit
fi

# SHD searches made by the earlier version of "rivals" belong to the study; the results file comes last, as a sign that
# the copy is complete
if [ -f results/rivals/shd_results.json ] && [ ! -f $OUTPUT/shd_results.json ]; then
    mkdir -p $OUTPUT/networks $OUTPUT/traces
    cp results/rivals/networks/shd_*.pt $OUTPUT/networks/
    cp -r results/rivals/traces/shd $OUTPUT/traces/
    cp results/rivals/shd_results.json $OUTPUT/
fi

for name in "${DATASETS[@]}"; do say "Training the networks: $name"; benchmark "$name" --train; done
[ "$STOP_AFTER" != train ] || exit 0
for name in "${DATASETS[@]}"; do say "Running the searches: $name"; benchmark "$name" $METHODS; done
report
say "Finished. Results: $OUTPUT/, figures: $FIGURES/"
