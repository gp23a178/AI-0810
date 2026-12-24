"""Serve the Unity model's displayed tile counts to the local WSL terminal."""
import json
import os
from pathlib import Path
import socket
import sys


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    sys.path.insert(0, str(Path.home() / "WSL" / "AI-0810"))
    from pifw_tehai_yosoku import DEFAULT_MODEL, HandPredictor, displayed_tile_counts

    predictor = HandPredictor(DEFAULT_MODEL)
    with socket.socket(fileno=0) as channel:
        while packet := channel.recv(65536):
            try:
                hands = [None] * 4
                for observation in json.loads(packet):
                    result = predictor.predict(observation)
                    for opponent in result["opponents"]:
                        seat = opponent["seat"]
                        if (seat == 0 and observation["observer"] == 1
                                or seat != 0 and observation["observer"] == 0):
                            hands[seat] = displayed_tile_counts(
                                opponent["assigned_counts"], opponent["expected_counts"])
                response = bytes(count for hand in hands for count in hand)
            except (ValueError, KeyError, TypeError) as error:
                print(f"手牌予測: {error}", file=sys.stderr, flush=True)
                response = b"?"
            channel.sendall(response)


if __name__ == "__main__":
    main()
