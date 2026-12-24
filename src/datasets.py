from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from PIL import Image

class MVTecDataset(Dataset):

    def __init__(self, root, category="metal_nut", split="train", image_size=256):
        super().__init__()
        self.root = Path(root)
        self.category = category
        self.split = split
        self.image_size=  image_size

        self.category_path = self.root / category
        self.split_path = self.category_path / split

        self.samples = []
        #iterate and combine all images and ground truths
        if self.split not in ("test", "train"):
            raise ValueError("split must be \"test\" or \"train\"")
        if not self.split_path.is_dir():
            raise FileNotFoundError(self.split_path)
        for defect_dir in sorted(self.split_path.iterdir()):
            if not defect_dir.is_dir():
                continue
            defect_type = defect_dir.name

            if split == 'train' and defect_type != "good":
                continue
            label = 0 if defect_type=='good' else 1

            for image_path in sorted(defect_dir.glob("*.png")):
                if label == 0:
                    mask_path = None
                else:
                    mask_path = self.category_path / "ground_truth" / defect_type / f"{image_path.stem}_mask.png"
                    if not mask_path.is_file():
                        raise FileNotFoundError(mask_path)

                self.samples.append({
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "label": label,
                    "defect_type": defect_type
                })

            if not self.samples:
                raise RuntimeError("No images found")

        self.image_transform = transforms.Compose([transforms.Resize((image_size,image_size),
                                                                     interpolation=InterpolationMode.BILINEAR), 
                                                        transforms.ToTensor()])

        self.mask_transform = transforms.Compose([transforms.Resize((image_size,image_size),
                                                                    interpolation=InterpolationMode.NEAREST),
                                                        transforms.ToTensor])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        #transform image
        with Image.open(sample["image_path"]) as img:
            image = img.convert('RGB')
        image = self.image_transform(image)
        #transform mask
        if sample["mask_path"] is None:
            mask = torch.zeros((1, self.image_size, self.image_size),dtype=torch.float32)
        else:
            with Image.open(sample["mask_path"]) as img:
                mask = img.convert('L')
            mask =  self.mask_transform(mask)
            mask = (mask > 0.5).float()
        return {"image":image,
                "mask":mask,
                "label":sample["label"],
                "defect_type":sample["defect_type"],
                "image_path":str(sample["image_path"])}
                    