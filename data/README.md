# CRAFT evaluation data

The files contain the complete public development splits used by the [evaluation quick start](../README.md#prepare-evaluation-inputs). The input generator randomly samples 1,000 questions for a new evaluation.

| Development set | Questions | Dataset license |
| --- | ---: | --- |
| [HotpotQA Distractor](evaluation/hotpotqa/dev.jsonl) | 7,405 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [MuSiQue-Ans](evaluation/musique/dev.jsonl) | 2,417 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [2WikiMultiHopQA](evaluation/2wiki/dev.jsonl) | 12,576 | [Apache 2.0](LICENSE-2WikiMultiHopQA.txt) |

Each UTF-8 JSONL file includes questions, reference answers, context documents, and supporting facts. The original dataset ID is stored in `metadata.original_id`.

## Attribution

- HotpotQA by Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William W. Cohen, Ruslan Salakhutdinov, and Christopher D. Manning. [Author site](https://hotpotqa.github.io/) · [Source snapshot](https://huggingface.co/datasets/namlh2004/hotpotqa/blob/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json)
- MuSiQue by Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal. MuSiQue-Ans is the answerable edition. [Author site](https://github.com/StonyBrookNLP/musique#data) · [Source snapshot](https://huggingface.co/datasets/dgslibisey/MuSiQue/blob/763b65f844118a148e92bb88e7de5cb191b4c5dc/musique_ans_v1.0_dev.jsonl)
- 2WikiMultiHopQA by Xanh Ho, Anh-Khoa Duong Nguyen, Saku Sugawara, and Akiko Aizawa. [Author site](https://github.com/Alab-NII/2wikimultihop) · [Source snapshot](https://huggingface.co/datasets/xanhho/2WikiMultihopQA/blob/612bc5039a457880d9e7d84c3b0a4cf154b70e4f/dev.parquet)

Wikipedia passages retain their original licensing terms. Each context title identifies its article on [English Wikipedia](https://en.wikipedia.org/), where the article history lists its contributors. [Wikimedia licensing terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content)
