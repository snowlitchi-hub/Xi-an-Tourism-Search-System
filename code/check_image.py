import os
path = r'e:\信息检索系统\实践\最后一次\cooking\backgroundphoto\ChatGPTImage.png'
stat = os.stat(path)
print(f'File size: {stat.st_size} bytes ({stat.st_size/1024:.1f} KB)')
try:
    from PIL import Image
    img = Image.open(path)
    print(f'Dimensions: {img.size[0]}x{img.size[1]}')
    print(f'Mode: {img.mode}')
    img_small = img.resize((50, 50))
    pixels = list(img_small.getdata())
    if img_small.mode == 'RGBA':
        pixels = [(r,g,b) for r,g,b,a in pixels if a > 128]
    avg_r = sum(p[0] for p in pixels) // len(pixels)
    avg_g = sum(p[1] for p in pixels) // len(pixels)
    avg_b = sum(p[2] for p in pixels) // len(pixels)
    print(f'Avg color: RGB({avg_r},{avg_g},{avg_b}) #{avg_r:02x}{avg_g:02x}{avg_b:02x}')
    brightness = (avg_r * 299 + avg_g * 587 + avg_b * 114) / 1000
    is_dark = brightness < 128
    print(f'Brightness: {brightness:.0f}/255')
    print(f'Overall: {"dark" if is_dark else "light"} image')
except ImportError:
    print('PIL not available')
except Exception as e:
    print(f'Error: {e}')
