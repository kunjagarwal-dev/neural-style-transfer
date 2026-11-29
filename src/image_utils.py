from PIL import Image, ImageOps
from torchvision import transforms


def pil_to_tensor(image, max_size, device):
    image = image.convert("RGB")
    image = ImageOps.contain(image, (max_size, max_size), method=Image.Resampling.LANCZOS)
    tensor = transforms.ToTensor()(image).unsqueeze(0)   # [1, 3, H, W], 0..1
    return tensor.to(device)


def load_image(path, max_size, device):
    with Image.open(path) as image:
        return pil_to_tensor(image, max_size, device)


def tensor_to_pil(tensor):
    tensor = tensor.detach().cpu().clamp(0, 1).squeeze(0)
    return transforms.ToPILImage()(tensor)


def save_image(tensor, path):
    tensor_to_pil(tensor).save(path)