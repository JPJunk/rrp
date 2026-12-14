import numpy as np
import imageio.v2 as imageio
from PIL import Image
from pathlib import Path

def create_mp4_from_pngs(
    png_dir="output/video_frames",
    pattern="frame_*.png",
    output_mp4="animation.mp4",
    fps=15
):
    folder = Path(png_dir)
    # Sorting works chronologically because step numbers are zero-padded (:05d)
    png_files = sorted(folder.glob(pattern))
    
    if not png_files:
        print(f"No files matching '{pattern}' found in {folder}. Please check the directory and pattern.")
        raise FileNotFoundError(f"No files matching '{pattern}' found in {folder}")

    print(f"Found {len(png_files)} frames. Compiling MP4 at {fps} FPS...")

    frames_dir = Path("output/fractal_video")
    frames_dir.mkdir(parents=True, exist_ok=True)    

    # macro_block_size=1 prevents imageio from auto-resizing; we pad cleanly instead
    with imageio.get_writer(output_mp4, fps=fps, codec="libx264", quality=8, macro_block_size=1) as writer:
        target_size = None

        for idx, file_path in enumerate(png_files):
            with Image.open(file_path) as img:
                img = img.convert("RGB")
                
                # Lock dimensions to the first frame (rounded up to nearest even number for libx264)
                if target_size is None:
                    w, h = img.size
                    w += w % 2
                    h += h % 2
                    target_size = (w, h)

                # Pad with pure black if bbox_inches="tight" caused slight dimension shifts across steps
                if img.size != target_size:
                    canvas = Image.new("RGB", target_size, (0, 0, 0))
                    paste_x = (target_size[0] - img.width) // 2
                    paste_y = (target_size[1] - img.height) // 2
                    canvas.paste(img, (paste_x, paste_y))
                    img = canvas

                writer.append_data(np.array(img))

            if (idx + 1) % 50 == 0 or (idx + 1) == len(png_files):
                print(f"Encoded {idx + 1}/{len(png_files)} frames")

    print(f"Video saved successfully to: {output_mp4}")

if __name__ == "__main__":
    create_mp4_from_pngs(
        png_dir="output/video_frames",
        output_mp4="output/fractal_video/animation.mp4",
        fps=10
    )
