import os
import json
import hashlib
import time
import asyncio
import argparse
from pathlib import Path

from typesafe_sdk import AsyncTypeSafeClient

def load_json(file: str | Path):
    file = Path(file)
    with file.open("r", encoding="utf-8") as fp:
        return json.load(fp)

def save_json(file: str | Path, data):
    file = Path(file)
    Path(file).parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2, ensure_ascii=False)
        fp.write("\n")

LABELS = ("response_type", "feedback_type")


def summarize(data, outputs):
    summary = {"turns": len(data), "total_time": sum(row["time"] for row in outputs.values())}
    for label in LABELS:
        labeled = scored = correct = valid_predictions = outside_choices = 0
        for index, row in enumerate(data):
            gold = row["ground_truth"][label]
            choices = row["input"]["questions"][label]["criteria"]
            prediction = outputs[str(index)].get(label)
            valid = prediction in choices
            valid_predictions += valid
            if gold is None:
                continue
            labeled += 1
            if gold not in choices:
                outside_choices += 1
            elif valid:
                scored += 1
                correct += prediction == gold
        summary[label] = {
            "labeled": labeled, "missing_reference": len(data) - labeled,
            "reference_outside_choices": outside_choices, "scored": scored,
            "correct": correct, "accuracy": correct / scored if scored else None,
            "valid_predictions": valid_predictions,
            "raw_exact_match": correct / valid_predictions if valid_predictions else None,
        }
    return summary


async def run(data: dict, id: int, client: AsyncTypeSafeClient):
    start_time = time.perf_counter()
    output: dict = {}
    try:
        result = await client.system_one(**data["input"])
        output = {
            "response_type": str(result.answers["response_type"].choice),
            "feedback_type": str(result.answers["feedback_type"].choice),
        }
    except Exception as exc:
        print(f"Task {id} failed: {exc}.")
        output = {
            "error_type": type(exc).__name__,
            "error_msg": str(exc),
        }
    output["time"] = time.perf_counter() - start_time
    return str(id), output

def parse_argument():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--api-key-name", type=str, default="AI_GATEWAY_API_KEY")
    arg_parser.add_argument("--base-url", type=str, default="https://ai-gateway.vercel.sh/typesafe")
    arg_parser.add_argument("--concurrency", type=int, default=8)
    arg_parser.add_argument("--data-file", type=str,
                            default=str(Path(__file__).resolve().parents[1] / "datasets" / "Personality_614.json"))
    arg_parser.add_argument("--output-file", type=str)
    arg_parser.add_argument("--limit", type=int, help="evaluate only the first N turns")
    arg_parser.add_argument("--validate-only", action="store_true")
    args = arg_parser.parse_args()
    if args.output_file is None:
        args.output_file = ("dialogue-614/jev-outputs.json"
                            if Path(args.data_file).name == "Personality_614.json"
                            else "jev-outputs.json")
    if args.limit is not None and args.limit < 1:
        arg_parser.error("--limit must be positive")
    if args.concurrency < 1:
        arg_parser.error("--concurrency must be greater than 0.")
    return args

async def main():
    args = parse_argument()
    datas = load_json(args.data_file)
    if args.limit:
        datas = datas[:args.limit]
    for row in datas:
        for label in LABELS:
            gold = row["ground_truth"][label]
            choices = row["input"]["questions"][label]["criteria"]
            # Some source feedback annotations use codes outside the model's choices.
            source_feedback = label == "feedback_type" and gold in ("B1", "B4", "B5", "B6")
            if gold is not None and gold not in choices and not source_feedback:
                raise ValueError(f"Unknown reference for {label}: {gold!r}")
    if args.validate_only:
        print(json.dumps({"valid": True, "turns": len(datas)}))
        return
    if not os.environ.get(args.api_key_name):
        raise SystemExit(f"Set {args.api_key_name} before running dialogue inference.")
    outputs = load_json(args.output_file) if Path(args.output_file).exists() else {}
    semaphore = asyncio.Semaphore(args.concurrency)

    async with AsyncTypeSafeClient(
        api_key=os.environ[args.api_key_name],
        base_url=args.base_url,
    ) as client:
        async def run_one(data: dict, id: int):
            # An index alone can refer to a different turn when the input file changes.
            request = json.dumps(data["input"], sort_keys=True, ensure_ascii=False)
            fingerprint = hashlib.sha256(request.encode()).hexdigest()
            output = outputs.get(str(id))
            if (isinstance(output, dict)
                and output.get("input_sha256") == fingerprint
                and {"response_type", "feedback_type", "time"} <= output.keys()
                and output.get("error_type") is None
                and output.get("error_msg") is None
            ):
                return str(id), output
            async with semaphore:
                key, prediction = await run(data, id, client)
                prediction["input_sha256"] = fingerprint
                return key, prediction

        tasks = [run_one(data, id) for id, data in enumerate(datas)]
        jev_output = dict(await asyncio.gather(*tasks))

    summary = summarize(datas, jev_output)
    print(json.dumps(summary, indent=2))
    summary_file = Path(args.output_file).parent / "summary.json"
    outputs.update(jev_output)
    save_json(args.output_file, outputs)
    save_json(summary_file, summary)
    print(f"Saved Jev outputs to {args.output_file} and summary to {summary_file}.")


if __name__ == "__main__":
    asyncio.run(main())
