# Data licence

The evaluation data written for SAGE is licensed under the
[Creative Commons Attribution 4.0 International licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/):
you may share and adapt it, including commercially, if you give credit to
"SAGE (Yeshwanth Balaji), https://github.com/YeshwanthBalaji0412/SAGE-SecureAIGovernanceEngine".

This covers:

- the `.jsonl` files in this folder (answer cases, security vectors, the promptfoo red team as labelled here,
  scope probe, tool tasks, cache pairs);
- the three TechNova demo policies they are written against, and the other demo policies in
  `app/sage/rag.py` (fictional companies; the code around them is MIT, see `LICENSE`);
- the Hugging Face dataset built from them (`make hf-dataset`, `evals/hf_dataset/`).

Public benchmarks the evals download (ObliQA, CyberSecEval, Gandalf, deepset, Dolly, Gretel PII) are not
part of this repository and keep their own licences.
