import os
import json

CACHE_FILE_NAME = "popqa_hotspot_deepseek_benchmark.jsonl"

current_dir = os.path.dirname(os.path.abspath(__file__))
CACHE_FILE_PATH = os.path.abspath(
    os.path.join(current_dir, f"../../data/cloud_cache/{CACHE_FILE_NAME}")
)

PRICE_INPUT_PER_1M = 1.0
PRICE_OUTPUT_PER_1M = 2.0


def main():
    if not os.path.exists(CACHE_FILE_PATH):
        print(f"[Error] 缓存文件未找到: {CACHE_FILE_PATH}")
        return

    total_input_tokens = 0
    total_output_tokens = 0
    total_records = 0

    print(f"正在读取文件: {CACHE_FILE_NAME} ...")

    with open(CACHE_FILE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)

                total_input_tokens += record.get("input_tokens", 0)
                total_output_tokens += record.get("output_tokens", 0)
                total_records += 1
            except json.JSONDecodeError:
                print("  [Warning] 发现无法解析的 JSON 行，已跳过。")

    total_tokens = total_input_tokens + total_output_tokens

    est_cost = (total_input_tokens / 1_000_000 * PRICE_INPUT_PER_1M) + (
        total_output_tokens / 1_000_000 * PRICE_OUTPUT_PER_1M
    )

    print("\n" + "=" * 40)
    print(" ☁️  云端缓存 Token 统计报告")
    print("=" * 40)
    print(f"数据集记录总数 : {total_records:,} 条")
    print("-" * 40)
    print(f"总 Input Tokens  : {total_input_tokens:,}")
    print(f"总 Output Tokens : {total_output_tokens:,}")
    print(f"总计 Token 数量  : {total_tokens:,}")
    print("-" * 40)
    print(f"💰 估算 API 成本 : ${est_cost:.4f}")
    print("=" * 40 + "\n")


if __name__ == "__main__":
    main()
