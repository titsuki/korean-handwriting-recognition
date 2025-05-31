# Korean Handwriting Recognition

## Model Highlights
+ MobileNetV3-based:
  + Uses MobileNetV3-small as the backbone for Hangul handwriting recognition.
+ Multi-task Learning:
  + The network predicts the three components of Hangul (Choseong, Jungseong, Jongseong) simultaneously with separate output heads, using cross-entropy loss for each.
+ Contrastive Learning:
  + Includes a shared embedding layer and applies triplet loss for better feature separation between different characters.
+ High Accuracy:
  + The model reached more than 98% mean accuracy on the validation set (Choseong: 97.5%, Jungseong: 97.8%, Jongseong: 98.7%) after 30 epochs, demonstrating highly accurate recognition of handwritten Korean characters.

## Installation

```
$ sudo apt install fonts-nanum # Install Korean Nanum fonts (Ubuntu/Debian)
$ sudo apt install p7zip-full  # Install 7zip for file extraction (Ubuntu/Debian)

# If you want to use GPU (CUDA 12.6), install with:
$ pip install torch==2.6.0+cu126 torchvision==0.21.0+cu126 --extra-index-url https://download.pytorch.org/whl/cu126
# Otherwise, the requirements.txt will install CPU version by default.
$ pip install -r requirements.txt

$ bash setup.sh                # Set up project dependencies
$ bash make_missing_hgu1.sh    # Generate missing hgu1 files if needed
```
## Usage

### Debug hgu1 files

+ hgu1_viewer.py exports hangul character and images from the directory where hgu1 files exist:
```
$ python3 hgu1_viewer.py ./SERI_Test --out seri_test_export
$ python3 hgu1_viewer.py ./missing_hangul/test --out missing_hangul_test_export
```

### Train a handwriting recognition model

```
$ python3 mobilenet_contrastive_choseong_jung_jong.py
```

### Run a prediction endpoint

```
$ uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

## LICENSE

+ This repository is licensed under Apache License 2.0

### Third-party corpuses

+ [HangulDB (SERI)](https://github.com/callee2006/HangulDB) by callee2006: License not specified.
+ [APEACH corpus](https://github.com/jason9693/APEACH) by jason9693: CC BY-SA 4.0
+ [QUESTION PAIR corpus](https://github.com/songys/Question_pair) by songys: MIT License.

### Third-party fonts

+ [Nanum](https://launchpad.net/ubuntu/jammy/+source/fonts-nanum): Open Font License.
  + Nanum is also available at [naver/nanumfont](https://github.com/naver/nanumfont)
