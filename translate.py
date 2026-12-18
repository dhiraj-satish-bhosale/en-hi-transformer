import argparse
from utils import device_for_run, generate, open_model, DEFAULT_MODEL


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=DEFAULT_MODEL)
    parser.add_argument("--text", required=True)
    parser.add_argument("--beam-size", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    device = device_for_run()
    model, toks = open_model(args.checkpoint, device)
    src = toks[0].encode(" ".join(args.text.split())).ids
    print(generate(model, [src], toks, device, args.beam_size)[0])
