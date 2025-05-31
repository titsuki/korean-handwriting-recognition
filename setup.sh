#/bin/bash

# Setup SERI
wget -nc https://github.com/callee2006/HangulDB/raw/refs/heads/master/SERI_Train.z01
wget -nc https://github.com/callee2006/HangulDB/raw/refs/heads/master/SERI_Train.z02
wget -nc https://github.com/callee2006/HangulDB/raw/refs/heads/master/SERI_Train.z03
wget -nc https://github.com/callee2006/HangulDB/raw/refs/heads/master/SERI_Train.z04
wget -nc https://github.com/callee2006/HangulDB/raw/refs/heads/master/SERI_Train.z05
wget -nc https://github.com/callee2006/HangulDB/raw/refs/heads/master/SERI_Train.zip
wget -nc https://github.com/callee2006/HangulDB/raw/refs/heads/master/SERI_Test.zip

7z e SERI_Train.zip -oSERI_Train
rm -r SERI_Train/SERI_Train

7z e SERI_Test.zip -oSERI_Test
rm -r SERI_Test/SERI_Test

# Setup corpus
mkdir -p misc_corpus
rm misc_corpus/*
wget -nc https://raw.githubusercontent.com/jason9693/APEACH/refs/heads/master/APEACH/test.csv -O misc_corpus/apeach.csv
wget -nc https://raw.githubusercontent.com/songys/Question_pair/refs/heads/master/kor_pair_train.csv -O misc_corpus/question_pair_train.csv
wget -nc https://raw.githubusercontent.com/songys/Question_pair/refs/heads/master/kor_Pair_test.csv -O misc_corpus/question_pair_test.csv
