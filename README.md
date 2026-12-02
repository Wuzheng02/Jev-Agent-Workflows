<h1 align="center">Is Jev a General-Purpose Decision Model for Agent Workflows?</h1>

<p align="center"><em>A Cross-Domain Evaluation of Jev’s Suitability for System 1 Decision Nodes</em></p>

<p align="center">
  Zheng Wu · Yijie Lu · Zehao Deng · Chenhao Xue · Shijie Zheng · Yibo Luo<br>
  Jiamin Qiu · Siru Ouyang · Chengwei Qin · Hao Fei · Gongshen Liu · Zhuosheng Zhang
</p>

<p align="center">
  <a href="https://huggingface.co/datasets/wuuuuuz/Jev-Agent-Workflows"><img alt="Dataset on Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-FFD21E"></a>
  <a href="#quick-start"><img alt="Run the evaluation" src="https://img.shields.io/badge/Run-Evaluation-206A62"></a>
  <a href="#citation"><img alt="Cite this work" src="https://img.shields.io/badge/Cite-BibTeX-465D91"></a>
</p>

When can an agent hand its next decision to Jev? We evaluate six decisions with the same division of labor. Reasoning and tools prepare the evidence. Jev receives that evidence and a typed question, such as which skill to call or whether to search.

![Agent workflow showing context preparation, a typed decision, execution, and feedback into the next decision.](assets/workflow.jpg)

**One finding.** Jev picks the right skill from 88 candidates with **85.17% accuracy** in **0.91 s** on average. Choosing among six robot actions proves harder (**55.4% accuracy**) because the first action must fit the rest of the plan.

## Quick start

Use Python 3.11 or later. The launcher downloads the selected domain from a pinned Hugging Face revision and reuses the cached file on subsequent runs.

```bash
git clone https://github.com/Wuzheng02/Jev-Agent-Workflows.git
cd Jev-Agent-Workflows
python -m pip install -r requirements.txt
python evaluate.py gui --validate-only
```

The check reads all 288 GUI questions and prints `{"valid": true, "total": 288}`. With `TYPESAFE_API_KEY` set in your environment, run five model calls or score the full GUI set.

```bash
python evaluate.py gui --limit 5 --log gui-five.jsonl
python evaluate.py gui --log gui-full.jsonl
```

Read `top1_accuracy_all_questions` in the final summary for the paper’s GUI metric. Missing or malformed predictions count as incorrect.

## Run another domain

| Decision | Full run | API key |
| --- | --- | --- |
| Skill selection | `python evaluate.py skills --live` | `TYPESAFE_API_KEY` |
| Search or answer | `python evaluate.py search` | `TYPESAFE_API_KEY` |
| Dialogue response and feedback | `python evaluate.py dialogue` | `AI_GATEWAY_API_KEY` |
| Molecular property prediction | `python evaluate.py science --domain chemistry` | `TYPESAFE_API_KEY` |
| First action in a plan | `python evaluate.py embodied` | `OPENROUTER_API_KEY` |

<details>
<summary>Scientific screening settings and dialogue labels</summary>

The paper evaluates chemistry with three molecular representations and physicochemical properties with SMILES. Each command prints F1 for the selected subset.

```bash
python evaluate.py science --domain chemistry --state-variant smiles
python evaluate.py science --domain chemistry --state-variant descriptors
python evaluate.py science --domain chemistry --state-variant smiles_desc
python evaluate.py science --domain physics --state-variant smiles
```

The released dialogue JSON contains 4,114 turns. The runner reports assistant-response and user-feedback accuracy separately over valid predictions with an available reference label. Reproducing the paper’s 614-turn human-reference score requires the corresponding subset, whose membership is absent from this release.

</details>

Each runner accepts `--help`. Live runs use the model IDs in the released inputs by default. Scores and latency can vary when a provider updates a model alias or serving endpoint. [Browse the six evaluation files](https://huggingface.co/datasets/wuuuuuz/Jev-Agent-Workflows/tree/main)

## Citation

<details>
<summary>BibTeX</summary>

```bibtex
@misc{wu2026jevworkflows,
  title  = {Is {Jev} a General-Purpose Decision Model for Agent Workflows?},
  author = {Wu, Zheng and Lu, Yijie and Deng, Zehao and Xue, Chenhao and
            Zheng, Shijie and Luo, Yibo and Qiu, Jiamin and Ouyang, Siru and
            Qin, Chengwei and Fei, Hao and Liu, Gongshen and Zhang, Zhuosheng},
  year   = {2026},
  url    = {https://github.com/Wuzheng02/Jev-Agent-Workflows}
}
```

</details>
