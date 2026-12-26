"""Write a tiny, offline example for checking the training and export commands."""
import json
from pathlib import Path

INTENTS = {
    "open": (["Open the door", "Unlock door"], ["open up", "let me in", "unlock my door", "door open please"]),
    "close": (["Close the door", "Shut door"], ["close it", "shut the door", "close my door", "shut it please"]),
    "lamp": (["Turn on the lamp", "Lamp on"], ["lamp on please", "lights on", "light it up", "turn the lamp on"]),
    "dark": (["Turn off the lamp", "Lamp off"], ["lamp off please", "lights off", "go dark", "turn the lamp off"]),
    "fan": (["Start the fan", "Fan on"], ["more air", "start fan", "turn my fan on", "switch the fan on"]),
    "stop": (["Stop the fan", "Fan off"], ["stop fan", "less air", "switch the fan off", "turn my fan off"]),
    "warm": (["Raise temperature", "Heat up"], ["heat this room", "too cold", "make it warmer", "heating up"]),
    "cool": (["Lower temperature", "Cool down"], ["cool this room", "too hot", "make it cooler", "heating down"]),
}
REQUESTS = ["open the door for me", "close the door now", "switch my light on", "switch my light off",
            "please start the fan", "please stop the fan", "warm up the room", "cool down the room"]


def main():
    folder = Path("build/example")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "train.jsonl").open("w", encoding="utf-8") as train:
        for key, (labels, texts) in INTENTS.items():
            print(json.dumps({"key": key, "labels": labels, "utterances": texts}), file=train)
    labels = [v[0][0] for v in INTENTS.values()]
    with (folder / "val.jsonl").open("w", encoding="utf-8") as val:
        for i, text in enumerate(REQUESTS):
            other = [labels[(i + j) % len(labels)] for j in (1, 2, 3)]
            target = i % 3
            options = other.copy()
            options[target] = labels[i]
            print(json.dumps({"text": text, "options": options, "target": target}), file=val)
            print(json.dumps({"text": text, "options": other, "target": None}), file=val)


if __name__ == "__main__":
    main()
