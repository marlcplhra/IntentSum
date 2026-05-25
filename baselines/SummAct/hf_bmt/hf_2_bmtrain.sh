IN_PATH="your-path-to-hf-model"
OUT_PATH="your-wanted-path-to-bm-model"

OPTS=""
OPTS+="--in_path ${IN_PATH} "
OPTS+="--out_path ${OUT_PATH}"

CMD="python3 hf_2_bmtrain.py ${OPTS}"

echo "-------final CMD is------"
echo "${CMD}"
echo "-------final CMD end------"
eval ${CMD}