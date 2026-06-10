import os

import json

CACHE_FILE = os.path.join(
    os.path.dirname(__file__), "../../data/cloud_cache/gooaq_deepseek_benchmark.jsonl"
)

LIMIT_RECORDS = 700

PRICE_INPUT_1M = 2.0

PRICE_OUTPUT_1M = 3.0


def analyze_cache(file_path, limit, price_in, price_out):

    print(f"=== Cloud Cache Analysis ===")

    print(f"Target File : {file_path}")

    print(f"Read Limit  : {limit if limit else 'All'}")

    print(f"Pricing     : Input ${price_in}/1M, Output ${price_out}/1M\n")

    if not os.path.exists(file_path):

        print(f"[Error] File not found: {file_path}")

        return

    total_count = 0

    total_correct = 0

    total_latency = 0.0

    total_input_tokens = 0

    total_output_tokens = 0

    with open(file_path, "r", encoding="utf-8") as f:

        for line in f:

            if limit is not None and total_count >= limit:

                break

            try:

                record = json.loads(line)

                is_correct = record.get("judge_correct", False)

                latency = record.get("latency", 0.0)

                in_tokens = record.get("input_tokens", 0)

                out_tokens = record.get("output_tokens", 0)

                total_count += 1

                if is_correct:

                    total_correct += 1

                total_latency += latency

                total_input_tokens += in_tokens

                total_output_tokens += out_tokens

            except json.JSONDecodeError:

                print(f"[Warning] Skipped an invalid JSON line.")

                continue

    if total_count == 0:

        print("[Warning] No valid records found in the file.")

        return

    accuracy = total_correct / total_count

    avg_latency = total_latency / total_count

    cost_input = (total_input_tokens / 1_000_000) * price_in

    cost_output = (total_output_tokens / 1_000_000) * price_out

    total_cost = cost_input + cost_output

    print(f"{'-'*40}")

    print(f"📊 分析报告 (Analyzed {total_count} records)")

    print(f"{'-'*40}")

    print(f"🎯 准确率 (Accuracy) : {accuracy:.2%} ({total_correct}/{total_count})")

    print(f"⏱️ 平均延迟 (Latency): {avg_latency:.3f} 秒/条")

    print(f"📥 总输入 Tokens     : {total_input_tokens:,}")

    print(f"📤 总输出 Tokens     : {total_output_tokens:,}")

    print(f"💰 总成本 (Cost)     : ${total_cost:.4f}")

    print(f"    - Input Cost     : ${cost_input:.4f}")

    print(f"    - Output Cost    : ${cost_output:.4f}")

    print(f"{'-'*40}\n")


if __name__ == "__main__":

    analyze_cache(
        file_path=CACHE_FILE,
        limit=LIMIT_RECORDS,
        price_in=PRICE_INPUT_1M,
        price_out=PRICE_OUTPUT_1M,
    )
