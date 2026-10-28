from pathlib import Path

import torch


def _describe_value(value):
	if isinstance(value, torch.Tensor):
		return f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device})"
	if isinstance(value, dict):
		return f"dict(len={len(value)})"
	if isinstance(value, (list, tuple)):
		return f"{type(value).__name__}(len={len(value)})"
	return f"{type(value).__name__}: {value}"


def main():
	ckpt_path = Path(__file__).with_name("checkpoint_best.pt")
	print(f"Checkpoint path: {ckpt_path}")

	if not ckpt_path.exists():
		print("File non trovato: checkpoint_best.pt")
		return

	checkpoint = torch.load(ckpt_path, map_location="cpu")
	print(checkpoint.keys(), checkpoint.get("step"), checkpoint.get("best_val"))
	print(f"Tipo oggetto checkpoint: {type(checkpoint).__name__}")

	if isinstance(checkpoint, dict):
		print(f"Chiavi principali ({len(checkpoint)}):")
		for k, v in checkpoint.items():
			print(f"- {k}: {_describe_value(v)}")

		if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
			sd = checkpoint["state_dict"]
			print(f"\nstate_dict: {len(sd)} parametri")
			for i, (name, tensor) in enumerate(sd.items()):
				if i >= 20:
					print("... (altri parametri omessi)")
					break
				print(f"  {name}: {_describe_value(tensor)}")
	else:
		print("Contenuto checkpoint:")
		print(_describe_value(checkpoint))


if __name__ == "__main__":
	main()