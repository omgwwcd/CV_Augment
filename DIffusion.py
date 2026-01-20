import os
import shutil
import tarfile
import torch
import random
import urllib.request
from google.colab import drive
from diffusers import StableDiffusionPipeline
from PIL import Image
from tqdm.auto import tqdm


drive.mount('/content/drive')
# 结果保存路径
DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/AI_Homework_Results/Augmented_Images"
os.makedirs(DRIVE_OUTPUT_DIR, exist_ok=True)

LOCAL_DATA_DIR = "/content/local_dataset"
os.makedirs(LOCAL_DATA_DIR, exist_ok=True)

IMAGES_PER_CLASS = 50
TARGET_SIZE = (64, 64) # 图片大小

#挂载数据集
dataset_url = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz"
tar_path = "/content/images.tar.gz"

if not os.path.exists(os.path.join(LOCAL_DATA_DIR, "images")):
    print("\n 正在下载数据集 (约 800MB)...")
    try:
        urllib.request.urlretrieve(dataset_url, tar_path)
        print("下载完成，正在解压...")
        with tarfile.open(tar_path, 'r:gz') as tar:
            tar.extractall(path=LOCAL_DATA_DIR)
        print(" 数据集准备就绪！")
        os.remove(tar_path) # 删除压缩包释放空间
    except Exception as e:
        print(f" 下载出错: {e}")
else:
    print("\n [本地] 数据集已存在，跳过下载。")


# 视角
views = [
    "a close-up photo of", "a wide angle shot of", "a side view of",
    "a low angle shot of", "a front view of", "a full body shot of"
]
# 背景
backgrounds = [
    "on green grass", "in a cozy living room", "on a sandy beach",
    "in a snowy park", "on a wooden floor", "on a street pavement",
    "in a forest path", "with a blurry background", "under bright sunlight"
]
# 光照
lightings = [
    "natural lighting", "cinematic lighting", "soft studio lighting",
    "golden hour sunlight", "bright daylight", "dramatic shadows"
]
# 质量修饰词
styles = ["highly detailed", "4k", "8k", "realistic texture", "sharp focus", "photorealistic"]

def build_dynamic_prompt(class_name):
    """构建随机组合的 Prompt"""
    view = random.choice(views)
    bg = random.choice(backgrounds)
    light = random.choice(lightings)
    style = ", ".join(styles)
    return f"{view} a {class_name} {bg}, {light}, {style}"


print("\n正在加载 SD v1.5 模型...")
device = "cuda"
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    use_safetensors=True
).to(device)
pipe.enable_attention_slicing()
print("模型加载完毕！")

# 解析所有品种名称
image_folder = os.path.join(LOCAL_DATA_DIR, "images")
all_files = os.listdir(image_folder)
class_names = sorted(list(set(["_".join(f.split("_")[:-1]) for f in all_files if f.endswith(".jpg")])))

print(f"每个品种生成 {IMAGES_PER_CLASS} 张，尺寸 {TARGET_SIZE}，存入 Google Drive。")

for class_name in tqdm(class_names, desc="总体进度"):
    prompt_name = class_name.replace("_", " ").lower()

    # 在 Drive 创建该类别的文件夹
    class_save_dir = os.path.join(DRIVE_OUTPUT_DIR, class_name)
    os.makedirs(class_save_dir, exist_ok=True)
    existing_imgs = len([f for f in os.listdir(class_save_dir) if f.endswith('.png')])
    if existing_imgs >= IMAGES_PER_CLASS:
        continue
    for i in range(existing_imgs, IMAGES_PER_CLASS):
        prompt = build_dynamic_prompt(prompt_name)
        with torch.autocast("cuda"):
            image = pipe(
                prompt,
                negative_prompt="cartoon, anime, painting, blurry, deformed, bad anatomy, extra limbs, text, watermark, out of frame, cropped, low quality, worst quality",
                num_inference_steps=30,
                guidance_scale=8.0
            ).images[0]
        image = image.resize(TARGET_SIZE, Image.Resampling.LANCZOS)

        save_path = os.path.join(class_save_dir, f"gen_{i:03d}.png")
        image.save(save_path)

        if i == 0:
            print(f"  [当前Prompt] {prompt}")

print("\n完成。")