#!/bin/sh
# Track the hand in each clip on the DoC GPU cluster, then bring the results back.
# If the connection drops, run the same command again.
set -eu
umask 077
cd "$(dirname "$0")/.."
host=${CLUSTER_HOST:-gpucluster2}
partition=${CLUSTER_PARTITION:-t4}

remote() {
    ssh -S "$tmp/ssh" "$host" "$@"
}
copy() {
    rsync -a -e "ssh -S $tmp/ssh" "$@"
}
fail() {
    echo "$1" >&2
    exit "${2:-1}"
}
same_video() {
    video=$1 saved_run=$2
    digest=$(shasum -a 256 "$video")
    [ "$(cut -d ' ' -f 1 "$saved_run/source.sha256")" = "${digest%% *}" ]
}

[ $# -gt 0 ] || fail "Usage: gpu/track_on_cluster.sh local/inputs/clip.mov ..." 2
for clip in "$@"; do
    shift
    file=${clip##*/}
    case $file in
        [!A-Za-z0-9]* | *[!A-Za-z0-9._-]* | *.*.*) valid=false ;;
        *.[mM][oO][vV] | *.[mM][pP]4) valid=true ;;
        *) valid=false ;;
    esac
    if [ "$valid" = false ] || [ ! -f "$clip" ]; then
        fail "Expected a video named like clip.mov, got $clip" 2
    fi
    run=local/runs/${file%.*}
    if [ ! -e "$run" ]; then
        set -- "$@" "$clip"
    elif same_video "$clip" "$run"; then
        echo "Already saved $run"
    else
        fail "$run holds results for a different video. Remove it first." 2
    fi
done
[ $# -gt 0 ] || exit 0

# Share one connection between all the steps below.
tmp=$(mktemp -d /tmp/fyp.XXXXXX)
trap 'ssh -S "$tmp/ssh" -O exit "$host" 2>/dev/null || :; rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
ssh -M -S "$tmp/ssh" -o ServerAliveInterval=60 -fN "$host"

root=$(remote ws_find fyp) || fail "Set up the cluster first. It needs a workspace named fyp with uv in local/bin."
remote "umask 077 && mkdir -p $root/local/inputs $root/local/runs"
copy --delete --exclude .venv --exclude __pycache__ --exclude .DS_Store hand_tracking shared gpu "$host:$root/"
copy "$@" "$host:$root/local/inputs/"

files=
for clip in "$@"; do
    files="$files ${clip##*/}"
done
echo "Waiting for a GPU. Check the queue with: ssh $host squeue --me"
log=local/runs/cluster.log
# Create the log here first. The shared drive can otherwise cache it as missing.
remote "cd $root && : > $log && sbatch --wait --partition=$partition gpu/hand_tracking_job.sh$files || {
    tail -n 30 $log >&2
    exit 1
}"

mkdir -p local/runs "$tmp/runs"
for clip in "$@"; do
    file=${clip##*/}
    name=${file%.*}
    copy "$host:$root/local/runs/$name" "$tmp/runs/"
    same_video "$clip" "$tmp/runs/$name" || fail "The results for $name do not match $clip"
done
mv "$tmp/runs/"* local/runs/
echo "Saved the results in local/runs/"
# Leave no recordings on the cluster, including any from runs that failed earlier.
# Every run of a video holds its checksum. The runs of hit_finding don't, so they stay.
remote "cd $root/local && rm -r inputs && for run in runs/*/; do
    [ ! -e \"\$run/source.sha256\" ] || rm -r \"\$run\" || exit 1
done" || fail "Some recordings may still be on the cluster. Delete them from $root/local"
