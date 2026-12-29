import argparse
import os

from utils import get_batch, get_client, retrieve_results


def save_batch_outputs(batch_data, client, batch_id: str, output_dir: str = "./tmp") -> None:
    os.makedirs(output_dir, exist_ok=True)

    # errors
    error_file_id = batch_data.error_file_id
    if error_file_id is not None:
        file_response = client.files.content(error_file_id)

        write_path = os.path.join(output_dir, f"errors_{batch_id}.jsonl")
        with open(write_path, "w") as f:
            f.write(file_response.text)

    # Results
    output_file_id = batch_data.output_file_id
    if output_file_id is not None:
        results = retrieve_results(batch_data, client)

        write_path = os.path.join(output_dir, f"retrievals_{batch_id}.jsonl")
        with open(write_path, "w") as f:
            f.write(results)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create OpenAI batch for summarization."
    )

    parser.add_argument(
        "batch_id",
        type=str,
        help="ID of batch to retrieve.",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    client = get_client()

    batch_id = args.batch_id

    batch_data = get_batch(batch_id, client)
    save_batch_outputs(batch_data, client, batch_id)


if __name__ == "__main__":
    main()
