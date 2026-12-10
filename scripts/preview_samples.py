"""Save one enlarged, nearest-neighbor sample from each DermaMNIST class."""

from pathlib import Path

import torch
from medmnist import INFO, DermaMNIST
from torchvision.transforms import InterpolationMode, Resize
from torchvision.utils import make_grid, save_image


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1]
    dataset = DermaMNIST(
        split="train", root=str(project_dir / "data"), download=False
    )
    labels = dataset.labels.reshape(-1)
    class_names = INFO["dermamnist"]["label"]
    resize_for_display = Resize((112, 112), interpolation=InterpolationMode.NEAREST)

    examples = []
    print("Grid order (left to right, then next row):")
    for class_id, class_name in class_names.items():
        index = next(
            index
            for index, label in enumerate(labels)
            if int(label) == int(class_id)
        )
        image = torch.from_numpy(dataset.imgs[index]).permute(2, 0, 1).float() / 255
        examples.append(resize_for_display(image))
        print(f"  {class_id}: {class_name}")

    grid = make_grid(torch.stack(examples), nrow=4, padding=12)
    output_path = project_dir / "outputs" / "dermamnist-samples.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, output_path)
    print(f"\nSaved sample grid to: {output_path}")
    print("Images were enlarged with nearest-neighbor scaling; no detail was added.")


if __name__ == "__main__":
    main()
