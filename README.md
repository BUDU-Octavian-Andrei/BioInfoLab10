### Bioinformatics course
- **Professor**: [Paul A. Gagniuc](https://github.com/Gagniuc)
- **Faculty**: [Faculty of Engineering in Foreign Languages ​​(FILS)](https://fils.upb.ro/en/home-english-2/)
- **University**: [UPB](https://upb.ro/)
- Student: BUDU Octavian-Andrei
# Log likelihood matrix

Builds a Markov transition matrix from each of two DNA sequences (a "+" model from `s0` and a "−" model from `s1`), then combines them into a log likelihood matrix, `LLM = log2(p / b)`. Positive values mark transitions more typical of `s0`, negative values transitions more typical of `s1`.

Based on Paul A. Gagniuc, *Algorithms in Bioinformatics: Theory and Implementation* (Wiley, 2021).

## Usage

Requires Python 3. No other dependencies.

Run with the book's example sequences:

```bash
python3 log_likelihood_matrix.py
```

Use your own sequences:

```bash
python3 log_likelihood_matrix.py --s0 ACGTATCGATTCGATATCATACACGTAT --s1 ACGTAATCCTATCTTACTATTCTACTCAGTCCC
```

Score sequences against the matrix (positive = closer to `s0`, negative = closer to `s1`):

```bash
python3 log_likelihood_matrix.py --score ACGATCGA TTCCTTAC
```

Round probabilities to 2 decimals to reproduce the book's figure exactly:

```bash
python3 log_likelihood_matrix.py --round 2
```

From Python:

```python
from log_likelihood_matrix import build_llm, score

r = build_llm("ACGTATCGATTCGATATCATACACGTAT", "ACGTAATCCTATCTTACTATTCTACTCAGTCCC")
print(r["llm"])
print(score("ACGATCGA", r["llm"], r["states"]))
```
