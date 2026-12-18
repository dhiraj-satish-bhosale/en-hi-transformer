"""Export only the inference weights and the exact tokenizers used in training."""
import argparse
from pathlib import Path
from dataset import load_data
from utils import read_state, atomic_save


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", default="weights/iitb-en-hi.pt")
    args = parser.parse_args()
    meta, toks = load_data()
    state = read_state(args.checkpoint, meta)
    print(state["config"])
    payload = {key: state[key] for key in ("model", "config", "fingerprint")}
    payload["step"] = state["progress"]["step"]
    print("Update", payload["step"])
    payload["tokenizers"] = [tok.to_str() for tok in toks]
    atomic_save(args.output, payload)
