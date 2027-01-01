set -eu
set -f
py=$1;src=$2;dest=$3;sel=$4
for i in 1 2 3 4;do
   sh run.sh "$py" "$src" "$dest/$i" $(awk -v x="$i" '(NR-1)%4==x-1' "$sel") &
done
wait
"$py" summarize.py "$dest"
"$py" verify.py "$dest"
