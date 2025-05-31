#/bin/bash

python make_missing_hgu1.py scan SERI_Train SERI_Test --save_csv SERI_missing_hangul.csv --save_json SERI_missing_hangul.json

tmp1=$(mktemp XXXXX.csv) && \
    tmp2=$(mktemp XXXXX.csv) && \
    tmp3=$(mktemp XXXXX.csv) && \
{
    grep -o -f SERI_missing_hangul.csv ./misc_corpus/question_pair_train.csv | LANG=C sort | LANG=C uniq > $tmp1
    grep -o -f SERI_missing_hangul.csv ./misc_corpus/question_pair_test.csv | LANG=C sort | LANG=C uniq > $tmp2
    grep -o -f SERI_missing_hangul.csv ./misc_corpus/apeach.csv | LANG=C sort | LANG=C uniq > $tmp3
    cat $tmp1 $tmp2 $tmp3 | LANG=C sort | LANG=C uniq > SERI_missing_hangul_subset.csv
    rm $tmp1 $tmp2 $tmp3
}

cat SERI_missing_hangul_subset.csv | paste -s - -d$','| sed -e 's/,//g' | xargs -i python make_missing_hgu1.py gen --chars {} \
       --fonts NanumGothic.ttf NanumBrush.ttf \
       --num 900 --out_dir ./missing_hangul \
       --img_size 64 --train_ratio 0.9
