"""Utility functions for creating GIFs from image sequences."""

import datetime
import glob
import os
import re
import subprocess
import warnings


def create_gif_from_images(
    images_dir: str,
    output_dir: str,
    output_filename: str | None = None,
    prefix: str | None = None,
    fps: int = 30,
    loop: int = 0,
    resize: tuple[int, int] | None = None,
    reverse: bool = False,
    ping_pong: bool = False,
    verbose: bool = False,
) -> str:
    """
    Create a high-quality GIF from a directory of images using FFmpeg.

    Args:
        images_dir (str): Directory containing images to stack.
        output_dir (str): Directory to save the output GIF.
        prefix (Optional[str]): Prefix for the filename, if provided, only consider images with this prefix.
        fps (int): Frames per second for the GIF. Default: 30.
        loop (int): Number of loops for the GIF. 0 means infinite loop. Default: 0.
        resize (Optional[Tuple[int, int]]): Resize images to (width, height). None keeps original size.
        reverse (bool): Whether to reverse the frame order. Default: False.
        ping_pong (bool): Whether to create a ping-pong effect (forward then reverse). Default: False.
        verbose (bool): Whether to print detailed progress information. Default: False.

    Returns:
        str: Absolute path to the generated GIF file.

    Raises:
        ValueError: If images directory doesn't exist or no images found.
        RuntimeError: If FFmpeg processing fails.
    """
    if not os.path.exists(images_dir):
        raise ValueError(f"Images directory does not exist: {images_dir}")

    os.makedirs(output_dir, exist_ok=True)

    # Define supported image extensions
    image_extensions = ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff", "*.tif"]

    # Find all image files
    image_files = []
    for ext in image_extensions:
        pattern = os.path.join(images_dir, ext)
        image_files.extend(glob.glob(pattern))
        # Also check uppercase extensions
        pattern = os.path.join(images_dir, ext.upper())
        image_files.extend(glob.glob(pattern))

    # Filter by prefix if provided
    if prefix is not None:
        image_files = [
            f for f in image_files if os.path.basename(f).startswith(prefix)
        ]

    if not image_files:
        raise ValueError(
            f"No image files found in {images_dir}"
            + (f" with prefix '{prefix}'" if prefix else "")
        )

    # Natural sort for proper sequence ordering (handles numbers correctly)
    def natural_sort_key(filename):
        """Sort key function that handles numeric sequences naturally."""
        basename = os.path.basename(filename)
        # Split into text and number parts
        parts = re.split(r"(\d+)", basename)
        # Convert numeric parts to integers for proper sorting
        for i in range(len(parts)):
            if parts[i].isdigit():
                parts[i] = int(parts[i])
        return parts

    image_files.sort(key=natural_sort_key)

    if verbose:
        print(f"Found {len(image_files)} images to process")

    # Apply frame order modifications
    if reverse:
        image_files = image_files[::-1]
        if verbose:
            print("Applied reverse frame order")

    if ping_pong:
        # Add reversed sequence without duplicating first and last frames
        image_files = image_files + image_files[-2:0:-1]
        if verbose:
            print(f"Applied ping-pong effect, total frames: {len(image_files)}")

    # Generate output filename
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_filename:
        gif_filename = output_filename
        if not gif_filename.endswith(".gif"):
            gif_filename += ".gif"
    else:
        gif_filename = (
            f"{prefix}_{timestamp}.gif" if prefix else f"animation_{timestamp}.gif"
        )
    gif_path = os.path.join(output_dir, gif_filename)

    # High quality settings for FFmpeg (fixed to high quality)
    palette_opts = "stats_mode=diff"
    gif_opts = "dither=bayer:bayer_scale=5:diff_mode=rectangle"

    if verbose:
        if resize is not None:
            width, height = resize
            print(
                f"GIF processing: FPS will be set to {fps}, resizing to {width}x{height}"
            )
        else:
            print(f"GIF processing: FPS will be set to {fps}")

    # Create temporary files
    temp_list_file = os.path.join(output_dir, f"temp_filelist_{timestamp}.txt")
    palette_path = os.path.join(output_dir, f"temp_palette_{timestamp}.png")

    try:
        # Create file list with frame duration to avoid timestamp issues
        frame_duration = 1.0 / fps
        with open(temp_list_file, "w") as f:
            for img_file in image_files:
                f.write(f"file '{os.path.abspath(img_file)}'\n")
                f.write(f"duration {frame_duration}\n")
            # Add the last image again without duration for proper concat behavior
            if image_files:
                f.write(f"file '{os.path.abspath(image_files[-1])}'\n")

        # Step 1: Generate optimal palette
        palette_vf_parts = []
        if resize is not None:
            width, height = resize
            palette_vf_parts.append(f"scale={width}:{height}:flags=lanczos")
        palette_vf_parts.append(f"palettegen={palette_opts}")
        actual_palette_vf_string = ",".join(palette_vf_parts)

        palette_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            temp_list_file,
            "-vf",
            actual_palette_vf_string,
            "-frames:v",
            "1",
            palette_path,
        ]

        # Step 2: Generate GIF using the palette
        # Build filter chain for the main GIF generation
        main_filter_parts = []
        main_filter_parts.append(f"fps={fps}")
        if resize is not None:
            width, height = resize
            main_filter_parts.append(f"scale={width}:{height}:flags=lanczos")

        # Create filter complex string
        video_filter = ",".join(main_filter_parts)
        gif_filter = f"[0:v]{video_filter}[v];[v][1:v]paletteuse={gif_opts}"

        gif_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            temp_list_file,
            "-i",
            palette_path,
            "-filter_complex",
            gif_filter,
        ]

        # Add loop parameter
        if loop != 0:
            gif_cmd.extend(["-loop", str(loop)])

        gif_cmd.append(gif_path)

        # Execute palette generation
        if verbose:
            print("Generating palette...")
        try:
            result = subprocess.run(
                palette_cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=300,  # 5 minute timeout
            )
            if verbose:
                print("Palette generation completed")
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"FFmpeg palette generation failed: {e.stderr}")
        except subprocess.TimeoutExpired:
            raise RuntimeError("FFmpeg palette generation timed out after 5 minutes")

        # Execute GIF generation
        if verbose:
            print("Generating GIF...")
        try:
            result = subprocess.run(
                gif_cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=600,  # 10 minute timeout
            )
            if verbose:
                print("GIF generation completed")
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"FFmpeg GIF generation failed: {e.stderr}")
        except subprocess.TimeoutExpired:
            raise RuntimeError("FFmpeg GIF generation timed out after 10 minutes")

        # Clean up temporary files
        try:
            os.remove(temp_list_file)
            os.remove(palette_path)
        except OSError:
            pass  # Ignore cleanup errors

    except Exception as e:
        # Clean up temporary files on error
        for temp_file in [temp_list_file, palette_path]:
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
            except OSError:
                pass
        raise e

    if not os.path.exists(gif_path):
        raise RuntimeError("GIF generation failed - output file not created")

    if verbose:
        file_size = os.path.getsize(gif_path) / (1024 * 1024)  # Size in MB
        print(f"GIF created successfully: {gif_path}")
        print(f"File size: {file_size:.2f} MB")

    return os.path.abspath(gif_path)
