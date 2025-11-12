
# speaker-embedding-eigen-decomposition-code

This project is built on top of [NaturalSpeech3 FACodec](https://github.com/lifeiteng/naturalspeech3_facodec).  
We sincerely thank the original authors for open-sourcing their work.  
Pre-trained weights can be downloaded from [HuggingFace – amphion/naturalspeech3_facodec](https://huggingface.co/amphion/naturalspeech3_facodec).

---

## Installation

```bash
# Install core dependencies
pip3 install torch==2.1.2 torchaudio==2.1.2

# Install package (production)
pip3 install .

# Or install in editable mode for development
pip3 install -e .
```


## Run Inference
```bash
python run.py 
```

## Run Evaluation
```bash
# EER and WER
python eval.py
```

