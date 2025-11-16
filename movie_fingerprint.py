import cv2
import numpy as np
import os

# ================= 配置区（按需修改） =================

# 输入视频路径
VIDEO_PATH = "movie.mkv"

# 指纹图输出路径
OUTPUT_FINGERPRINT_PATH = "output/fingerprint.png"

# 每个镜头代表帧（静帧）输出文件夹
KEYFRAME_DIR = "output/keyframes"

# 所有静帧合并后的大图
KEYFRAME_MONTAGE_PATH = "output/keyframes_montage.png"

# 镜头切分相关参数
DIFF_THRESHOLD = 30.0          # 帧差阈值，越大镜头越少
MIN_FRAMES_BETWEEN_SHOTS = 10  # 两次镜头切换之间至少间隔多少帧

# True：用当前镜头的中间帧作为代表帧；
# False：用镜头的第一帧作为代表帧
USE_MIDDLE_FRAME = True

# 指纹图高度（会将原图等比例缩小到这个高度，便于查看）
TARGET_HEIGHT = 900

# 静帧合并大图的单张高度 & 每行张数
MONTAGE_FRAME_HEIGHT = 300      # 每张静帧在大图中的高度
MONTAGE_TILES_PER_ROW = 10      # 每行摆多少张静帧

# ====================================================


def build_keyframe_montage(
    key_frames,
    montage_path: str,
    target_height: int = 200,
    tiles_per_row: int = 10,
):
    """把所有静帧按时间顺序拼成一张大图（类似缩略图墙）"""
    if not key_frames:
        print("没有静帧，跳过静帧合并图生成")
        return

    # 先把每张静帧缩放到统一高度，宽度按比例变化
    resized_frames = []
    for frame in key_frames:
        h, w, _ = frame.shape
        scale = target_height / h
        new_w = max(1, int(w * scale))
        resized = cv2.resize(frame, (new_w, target_height), interpolation=cv2.INTER_AREA)
        resized_frames.append(resized)

    n = len(resized_frames)
    rows = []
    row_widths = []

    # 按 tiles_per_row 分行
    for i in range(0, n, tiles_per_row):
        row_imgs = resized_frames[i:i + tiles_per_row]
        rows.append(row_imgs)
        row_widths.append(sum(img.shape[1] for img in row_imgs))

    montage_width = max(row_widths)
    montage_height = target_height * len(rows)

    # 背景黑色
    montage = np.zeros((montage_height, montage_width, 3), dtype=np.uint8)

    y = 0
    for row_imgs in rows:
        x = 0
        for img in row_imgs:
            h, w, _ = img.shape
            montage[y:y + h, x:x + w] = img
            x += w
        y += target_height

    out_dir = os.path.dirname(montage_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cv2.imwrite(montage_path, montage)
    print(f"静帧合并大图已保存到: {montage_path}")
    print(f"静帧合并图尺寸: {montage.shape[1]} × {montage.shape[0]}")


def detect_shots_and_build_fingerprint(
    video_path: str,
    output_path: str,
    diff_threshold: float,
    min_frames_between_shots: int,
    use_middle_frame: bool,
    keyframe_dir: str | None = None,
    target_height: int | None = None,
    keyframe_montage_path: str | None = None,
    montage_frame_height: int = 200,
    montage_tiles_per_row: int = 10,
):
    """
    从视频中做简易镜头切分：
    - 导出每个镜头的代表静帧
    - 从代表静帧中抽取像素列拼成指纹图
    - 把所有静帧拼成一张大图
    """

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("无法读取视频的第一帧")

    height, width, _ = frame.shape
    column_x = width // 2  # 取画面中心的一列像素
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 保存每个镜头代表帧的像素列 & 全部静帧
    columns = []
    key_frames = []

    last_shot_frame_idx = 0
    buffer_frames = [frame.copy()]  # 当前镜头的所有帧
    frame_idx = 1
    shot_index = 0  # 镜头编号

    # 如果需要保存静帧，先确保目录存在
    if keyframe_dir is not None:
        os.makedirs(keyframe_dir, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            # 视频结束，把最后一个镜头的代表帧也存一下
            if buffer_frames:
                key_frame = (
                    buffer_frames[len(buffer_frames) // 2]
                    if use_middle_frame
                    else buffer_frames[0]
                )

                # 保存静帧 jpg
                if keyframe_dir is not None:
                    keyframe_path = os.path.join(
                        keyframe_dir, f"shot_{shot_index:04d}.jpg"
                    )
                    cv2.imwrite(keyframe_path, key_frame)

                # 存入静帧列表，用于后面拼合大图
                key_frames.append(key_frame)

                # 从代表帧取出一列像素
                col = key_frame[:, column_x:column_x + 1, :]
                columns.append(col)
                shot_index += 1
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray, prev_gray)
        diff_mean = float(diff.mean())

        # 镜头切换检测：帧差大于阈值，且距离上次切换间隔足够
        if (
            diff_mean > diff_threshold
            and (frame_idx - last_shot_frame_idx) >= min_frames_between_shots
        ):
            # 取前一个镜头的代表帧
            if buffer_frames:
                key_frame = (
                    buffer_frames[len(buffer_frames) // 2]
                    if use_middle_frame
                    else buffer_frames[0]
                )

                # 保存静帧 jpg
                if keyframe_dir is not None:
                    keyframe_path = os.path.join(
                        keyframe_dir, f"shot_{shot_index:04d}.jpg"
                    )
                    cv2.imwrite(keyframe_path, key_frame)

                # 存入静帧列表
                key_frames.append(key_frame)

                # 从代表帧取出一列像素
                col = key_frame[:, column_x:column_x + 1, :]
                columns.append(col)
                shot_index += 1

            # 开始新镜头
            buffer_frames = [frame.copy()]
            last_shot_frame_idx = frame_idx
        else:
            buffer_frames.append(frame.copy())

        prev_gray = gray
        frame_idx += 1

    cap.release()

    if not columns:
        raise RuntimeError("没有检测到任何镜头或视频过短，无法生成指纹图")

    # 把所有列拼成一张图（H × N × 3）
    fingerprint = np.concatenate(columns, axis=1)

    # 可选：把高度缩小一点，便于查看
    if target_height is not None and fingerprint.shape[0] > target_height:
        scale = target_height / fingerprint.shape[0]
        new_width = int(fingerprint.shape[1] * scale)
        fingerprint = cv2.resize(
            fingerprint, (new_width, target_height), interpolation=cv2.INTER_AREA
        )

    # 确保输出目录存在
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cv2.imwrite(output_path, fingerprint)
    print(f"指纹图已保存到: {output_path}")
    print(f"总帧数: {total_frames}, 镜头数(静帧数): {shot_index}")
    print(f"指纹图尺寸: {fingerprint.shape[1]} × {fingerprint.shape[0]}")

    # 生成静帧合并大图
    if keyframe_montage_path is not None:
        build_keyframe_montage(
            key_frames,
            montage_path=keyframe_montage_path,
            target_height=montage_frame_height,
            tiles_per_row=montage_tiles_per_row,
        )


def main():
    detect_shots_and_build_fingerprint(
        video_path=VIDEO_PATH,
        output_path=OUTPUT_FINGERPRINT_PATH,
        diff_threshold=DIFF_THRESHOLD,
        min_frames_between_shots=MIN_FRAMES_BETWEEN_SHOTS,
        use_middle_frame=USE_MIDDLE_FRAME,
        keyframe_dir=KEYFRAME_DIR,
        target_height=TARGET_HEIGHT,
        keyframe_montage_path=KEYFRAME_MONTAGE_PATH,
        montage_frame_height=MONTAGE_FRAME_HEIGHT,
        montage_tiles_per_row=MONTAGE_TILES_PER_ROW,
    )


if __name__ == "__main__":
    main()