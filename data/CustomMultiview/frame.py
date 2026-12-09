"""Decode videos to numbered JPEG streams in the source pixel space."""

import os
import sys

sys.path.insert(0, os.getcwd())

import argparse
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import cv2
import imageio_ffmpeg

from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["extract_frames", "iter_videos", "probe_video"]


VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
    ".flv",
    ".mpeg",
    ".mpg",
    ".m4v",
}


def iter_videos(input_path: Path) -> Iterator[Path]:
    """Enumerate videos for a single sequence's extraction entry point.

    Parameters
    ----------
    input_path : Path
        Video file or directory containing videos with distinct stems.

    Yields
    ------
    Path
        Source video paths in sorted order when traversing a directory.
    """
    if input_path.is_file():
        if input_path.suffix.lower() in VIDEO_EXTENSIONS:
            yield input_path
        return

    for video_path in sorted(input_path.rglob("*")):
        if video_path.is_file() and video_path.suffix.lower() in VIDEO_EXTENSIONS:
            yield video_path


def probe_video(video_path: Path) -> dict[str, object]:
    """Read stream headers for extraction provenance, without counting decoded frames.

    Parameters
    ----------
    video_path : Path
        Source video.

    Returns
    -------
    dict[str, object]
        Header FPS, frame count, and ``(height, width)``. The frame count is
        metadata, not evidence that the complete stream can be decoded.
    """
    capture = cv2.VideoCapture(str(video_path))
    result: dict[str, object] = {
        "fps": capture.get(cv2.CAP_PROP_FPS),
        "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        "image_size_hw": [
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        ],
    }
    capture.release()
    return result


def extract_frames(video_path: Path, output_root: Path, output_fps: float) -> int:
    """Resample video timestamps into a fresh JPEG stream.

    Parameters
    ----------
    video_path : Path
        Source video; playback timing comes from the video timestamps.
    output_root : Path
        Sequence directory. A new child named after the video stem is created.
        Existing child directories are preserved and cause ``FileExistsError``.
    output_fps : float
        Sampling grid frequency in frames per second.

    Returns
    -------
    int
        Number of written JPEGs, numbered from zero.

    Notes
    -----
    FFmpeg's FPS filter drops or repeats frames without changing image geometry.
    JPEG encoding uses quality 2. Failed extraction leaves its partial directory
    for inspection; it never overwrites an existing stream.
    """
    if output_fps <= 0:
        raise ValueError("抽帧帧率必须大于 0")

    output_dir = output_root / video_path.stem
    output_dir.mkdir(parents=True)

    ffmpeg_bin = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()

    fps_expr = f"{output_fps:.12f}".rstrip("0").rstrip(".")
    output_pattern = output_dir / "%06d.jpg"

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps_expr}",
        "-start_number",
        "0",
        "-q:v",
        "2",
        str(output_pattern),
    ]

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"ffmpeg 抽帧失败: {video_path}") from exc

    frame_count = len(list(output_dir.glob("*.jpg")))
    print(
        f"完成 {video_path}: 抽帧帧率 {output_fps} fps，图像帧数 {frame_count} -> {output_dir}",
        flush=True,
    )
    return frame_count


def main():
    parser = argparse.ArgumentParser(
        description="将文件夹中的每个视频按每秒指定帧数抽帧"
    )
    parser.add_argument(
        "-i",
        "--input",
        required=False,
        default=str(
            PROJECT_PATH_MANAGER.data_root / "ZDQ/multiview_CUG/data609/subject_3"
        ),
        help="视频文件夹或单个视频文件路径",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=False,
        default=str(
            PROJECT_PATH_MANAGER.data_root
            / "CustomData_build/mobile_phone_3_views/groups/data609/sequences/subject_3"
        ),
        help="抽帧图片输出根目录",
    )
    parser.add_argument(
        "--fps",
        type=float,
        required=False,
        default=30,
        help="每秒抽取多少帧图片，例如 1、5、10",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    videos = list(iter_videos(input_path))
    if not videos:
        raise FileNotFoundError(f"未找到可处理的视频文件: {input_path}")

    total_frames = 0
    for video_path in videos:
        total_frames += extract_frames(video_path, output_root, output_fps=args.fps)

    print(f"\n全部完成，共处理 {len(videos)} 个视频，抽帧图片总数 {total_frames}")


if __name__ == "__main__":
    main()
