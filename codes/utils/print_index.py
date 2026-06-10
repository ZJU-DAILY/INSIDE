import os

import sys

current_dir = os.path.dirname(os.path.abspath(__file__))

core_dir = os.path.abspath(os.path.join(current_dir, "../core"))

sys.path.append(core_dir)

from index import OnlineClusterIndex

TARGET_INDEX_FILE = "0.97index_streamingqa_100000_kbci.pkl"

INDEX_PATH = os.path.join(current_dir, f"../../saved_indices/{TARGET_INDEX_FILE}")

OUTPUT_FILE = os.path.join(
    current_dir, f"../../log/inspect_{TARGET_INDEX_FILE.replace('.pkl', '.txt')}"
)


def main():

    print(f"=== Index Inspector ===")

    print(f"Target Index: {INDEX_PATH}")

    if not os.path.exists(INDEX_PATH):

        print(f"[Error] Index file not found at {INDEX_PATH}")

        return

    print("Loading index from disk (this might take a moment for large files)...")

    index = OnlineClusterIndex.load_from_disk(INDEX_PATH, auto_rebuild=False)

    if index is None:

        print("[Error] Failed to load index.")

        return

    print(
        f"Successfully loaded. Total Clusters: {len(index.clusters)}, Total Exemplars: {index.total_exemplars}"
    )

    print(f"Generating report to {OUTPUT_FILE}...")

    sorted_clusters = sorted(index.clusters, key=lambda c: len(c.members), reverse=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

        f.write(f"=== Index Structure Report ===\n")

        f.write(f"Source File: {TARGET_INDEX_FILE}\n")

        f.write(f"Total Clusters: {len(sorted_clusters)}\n")

        f.write(f"Total Exemplars: {index.total_exemplars}\n")

        f.write("=" * 60 + "\n\n")

        for i, cluster in enumerate(sorted_clusters):

            size = len(cluster.members)

            if size > 0:

                avg_i = sum(m.internalization_score for m in cluster.members) / size

            else:

                avg_i = 0.0

            f.write(
                f"🟢 Cluster #{i+1} | ID: {cluster.cluster_id} | Size: {size} | Avg Internalization: {avg_i:.4f}\n"
            )

            f.write("-" * 60 + "\n")

            for j, member in enumerate(cluster.members):

                content = index.cache.get(member.id)

                if content:

                    q_part = content.split("\n")[0]

                    if q_part.startswith("Question: "):

                        q_part = q_part.replace("Question: ", "", 1).strip()

                else:

                    q_part = "[Content Lost]"

                f.write(
                    f"  {j+1:<3}. [{member.id[:6]}] (I={member.internalization_score:.4f}) {q_part}\n"
                )

            f.write("\n")

    print(f"Done! Inspection report saved to:\n{OUTPUT_FILE}")


if __name__ == "__main__":

    main()
