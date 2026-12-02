# Is Jev a General-Purpose Decision Model for Agent Workflows?

*A Cross-Domain Evaluation of Jev’s Suitability for System 1 Decision Nodes*

Zheng Wu, Yijie Lu, Zehao Deng, Chenhao Xue, Shijie Zheng, Yibo Luo, Jiamin Qiu, Siru Ouyang, Chengwei Qin, Hao Fei, Gongshen Liu, Zhuosheng Zhang

[Results](#results) · [Evaluation code](#evaluation-code) · [Quick start](#quick-start) · [Citation](#citation)

When can an agent hand its next decision to a fast, structured model? We compare TypeSafe AI’s Jev with Flash language models across six domains, without task-specific fine-tuning. Jev selects the right skill from a catalog of 88 with **85.17% accuracy in 0.91 s** on average. Choosing among just six robot actions proves harder (**55.4%** accuracy) because the first action must fit a longer plan.

## Where Jev fits

We distinguish two kinds of nodes in an agent workflow. A **context transformation node** uses reasoning or tools to prepare the evidence and candidate options. A **decision-resolution node** uses that context to make a typed choice, such as which skill to invoke or whether to search. Jev supplies the decision at this second node.

```mermaid
flowchart LR
    A["Prepare context"] --> B{"Resolve decision · Jev"}
    B -->|Act| C["Execute and verify"]
    C -->|New observation| A
    B -->|Request more evidence| A
    B -->|Finish| D["Stop"]
```

## Results

Each row measures one decision within a workflow. The models receive matched task inputs wherever their interfaces permit. Latencies are client-observed and include provider overhead.

| Decision | Evaluation set | Jev decision quality | Jev latency |
| --- | --- | --- | --- |
| Select a skill from 88 candidates | 3,290 tasks | 85.17% accuracy | 0.91 s mean |
| Select a GUI control from a spatial instruction | 288 text-only questions derived from ScreenSpot-v2 | 36.8% top-1 accuracy | 0.42 s |
| Classify an assistant response and infer user feedback | 614 human-labeled turns from a corpus of 4,252 | 72.64% response accuracy, 46.42% feedback accuracy | 0.94 s mean on 19 timed turns |
| Decide whether to search or answer directly | 6,200 cases | 71.03% accuracy, 88.2% search recall, 65.4% specificity | 0.98 s mean total |
| Predict a molecular property | 1,800 unique examples across 3,800 input conditions | 56.8% chemical F1 with SMILES and descriptors, 67.6% physicochemical F1 | 0.40 s median on physicochemical tasks |
| Select the first action in a symbolic plan | 1,000 planning problems | 55.4% accuracy | 1.14 s mean |

Jev leads the evaluated models on assistant-response classification. User feedback is harder to infer from the same dialogue context, and GLM-5.3-FlashX leads that task at 58.92%. On symbolic planning, GLM also achieves the highest accuracy (72.9%), taking 3.87 s on average. Accuracy is computed over evaluable outputs unless otherwise specified. For GUI selection, all 288 questions count, including missing or malformed predictions.

### Two decisions in sequence on v

For each of 500 questions, the pipeline first ranks 16 candidate conversation sessions, then judges whether the retrieved memory supports an answer. The candidate pool includes the annotated evidence sessions where available. The evaluation measures retrieval and abstention across both stages.

| Model | Recall@1 ↑ | MRR ↑ | Abstention AUROC ↑ | Median latency ↓ | P90 latency ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jev | 46.4% | 79.9% | 0.739 | **857 ms** | **1,820 ms** |
| MiMo-V2.6-Flash | **50.5%** | 78.3% | **0.769** | 8,054 ms | 33,533 ms |
| Qwen3.8-Flash | 49.1% | **81.4%** | 0.761 | 2,328 ms | 2,959 ms |

## Evaluation code

The repository contains six Jev runners. To run a benchmark, supply its prepared JSON file separately. The filenames below are the paths each runner expects by default, relative to the repository root.

| Domain | Runner | Expected input |
| --- | --- | --- |
| Skill routing | [skill_domain.py](code/skill_domain.py) | `code/skill_domain.json` |
| GUI target selection | [GUI.py](code/GUI.py) | `code/GUI.json` |
| Personalized dialogue | [personality_domain.py](code/personality_domain.py) | `datasets/Personality.json` |
| Search routing | [search_domain.py](code/search_domain.py) | `code/search_domain.json` |
| Scientific screening | [ai4sci.py](code/ai4sci.py) | `code/ai4sci_bench.json` |
| Robot action selection | [Embodied.py](code/Embodied.py) | `code/Embodied.json` |

## Quick start

Use Python 3.10+ for the examples below. The GUI runner uses the Python standard library. To try its input validator on one illustrative case, run the following in a shell. This check works offline after cloning and requires no API key.

```bash
git clone https://github.com/Wuzheng02/Jev-Agent-Workflows.git
cd Jev-Agent-Workflows
python3 code/GUI.py --validate-only --data /dev/stdin <<'JSON'
[
  {
    "input": {
      "model": "jev-1.13.0",
      "state": "Settings is centered at (20, 40). Search is centered at (80, 40).",
      "questions": {
        "target": {
          "type": "choice",
          "instructions": "Select the leftmost control.",
          "criteria": {"option_001": "Settings", "option_002": "Search"}
        }
      }
    },
    "ground truth": "option_001"
  }
]
JSON
```

The validator prints `{"valid": true, "total": 1}`. To run inference on five benchmark cases, place the prepared GUI file at `code/GUI.json`, set `TYPESAFE_API_KEY` in your environment, and run the command below. It sends model requests and writes per-case results and a summary to a JSONL log.

```bash
python3 code/GUI.py --limit 5 --log gui-five.jsonl
```

For the paper’s GUI metric on the full benchmark, divide the log’s `correct` count by 288. The runner’s `accuracy` field uses `scored` as its denominator, which can differ when requests fail.

## Citation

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
