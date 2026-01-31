from memory_manager import MemoryManager
import time
import json
from query_understanding import *
import os

def main():
    """Process test .jsonl conversation files and run the query understanding pipeline.

    The function iterates over files in the `test` folder, feeds each message to
    `MemoryManager`, and invokes the `QueryUnderstandingPipeline` to analyze
    each message for ambiguity and clarification needs.
    """
    test_folder = "test"
    for file in os.listdir(test_folder):
        if not file.endswith(".jsonl"):
            continue

        print(f"Processing file: {file}")
        file_name = file[:-6]  # Remove .jsonl extension
        file_path = os.path.join(test_folder, file)
        manager = MemoryManager(session_id=file[:-6], filename=file_name)

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                msg = json.loads(line)
                # Flow 1: Add message to memory manager
                manager.add_message(
                    role=msg["role"],
                    content=msg["content"]
                )
                time.sleep(0.3)
                
                # Flow 2: Query Understanding
                query_understanding = QueryUnderstandingPipeline(
                    memory_manager=manager,
                    original_query=msg["content"],
                    filename=file_name
                )

                result = query_understanding.understand_query()
            print(f"Completed processing file: {file}")
                # print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()