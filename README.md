# Language Modeling for Phonotactic Distance

Final project for MIT 24.981: Topics in Computational Phonology

## Project Description

In class, we discussed the experiment by Greenberg & Jenkins (1964) on phonotactic acceptability judgements of nonce monosyllables. The "least-English" syllables from that experiment—_zbüγ_, _mzœç_, _mböɫ_, etc.—struck me as resembling Tibetan (more precisely, Old Tibetan, the language whose pronunciation corresponds to Modern Tibetan orthography, which had syllables like _zbugs_, _bzod_, or _ᵐbol_). So for this project, I asked: **Are the least English words actually the most Tibetan? More generally, how could we define and quantitatively measure phonotactic distance between languages?**

After reviewing related works (see the `related-work` folder), I realized that no study on phonotactic distance used language modeling (not even those from 2026 by Joo & Hsu and Mavridis et al.). But in class we trained a language model to predict the next phone of an English word, and it seems natural that the mean probability over words from another language under the English model can serve as a measure of that language's phonotactic distance to English. A language model used for this purpose has to operate over features rather than "atomic" phones, since there are too many unknown phones in other languages.

**So for the first experiment, I trained a feature model on the English CMU dictionary** (`train_continuous.py`) **and used it to score dictionaries of other languages** (`eval_continuous.py`). I also had a chance to fix the underperformance of the feature model that I noticed in Assignment 3: the reason was that, even though the input was in features, the output was still in atomic phones. When I replaced the output with a distribution over features, bits-per-token Pearson _r_ improved from -0.550 to −0.627. Under this new "features in, features out" model, I obtained the following language distance scores (mean squared error between predicted and ground-truth features):

| language                                  | feature error |
| ----------------------------------------- | ------------: |
| English                                   |         0.326 |
| Mandarin                                  |         0.411 |
| Tibetan (modern pronunciation)            |         0.411 |
| Spanish                                   |         0.414 |
| French                                    |         0.416 |
| Dutch                                     |         0.420 |
| German                                    |         0.442 |
| Japanese                                  |         0.448 |
| Tibetan (orthography / old pronunciation) |         0.453 |

English is closest to itself, and Old Tibetan is really the farthest. Some features, such as aspiration and nasal vowels, were not represented because they are not phonemic in English and thus never occured in the English training data; this may have affected the Mandarin and French scores.

**For the second experiment, I extended the idea to oral speech using an audio model** (`hubert-base-ls960`). HuBERT only represents input audio; a separate model is needed to segment HuBERT's representation into discrete phone units. In the code, `extract_units.py` computes HuBERT representations for input recordings from the FLEURS corpus, `train_units.py` trains a small transformer to segment the representations, and `score_units.py` scores multilingual recordings by mean next-unit probability.

The results are qualitatively similar (note that FLEURS has no Tibetan):

| language | bits/unit |
| -------- | --------: |
| English  |     3.203 |
| German   |     3.319 |
| Spanish  |     3.381 |
| Dutch    |     3.494 |
| Mandarin |     3.503 |
| Japanese |     3.507 |
| French   |     3.527 |

As before, English is closest to itself, Spanish is close to English, Dutch has intermediate distance, and Japanese is far. The Mandarin and French recordings now account for aspiration and nasal vowels through the audio representation, which made them farther.

## Running the Code

1. Clone the repo:

```bash
git clone https://github.com/dariakryvosheieva/phonotactic-distance.git
cd phonotactic-distance
```

2. Set up a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. Run Experiment 1

```bash
python train_continuous.py   # CPU, 3000 steps
python eval_continuous.py
```

4. Run Experiment 2

```bash
sbatch run_units.sh   # needs GPU
```
