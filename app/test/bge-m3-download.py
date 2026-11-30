from argparse import ArgumentParser

from modelscope import snapshot_download

parser = ArgumentParser(description="Download a BGE model with ModelScope.")
parser.add_argument("output_dir", help="Local model directory")
parser.add_argument("--model", default="BAAI/bge-reranker-base", help="ModelScope model ID")
args = parser.parse_args()

print(snapshot_download(args.model, local_dir=args.output_dir))
